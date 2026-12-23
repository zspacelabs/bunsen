//! [`VoxCpmLocalDit`]: a patch's flow velocity, and its seam for a solve.

use alloc::vec::Vec;

use burn::{
    Tensor,
    config::Config,
    nn::{
        Linear,
        LinearConfig,
    },
    prelude::Device,
    tensor::DType,
};

use crate::{
    blocks::{
        activation::BunsenActivationConfig,
        mlp::{
            BunsenMlp,
            BunsenMlpConfig,
        },
        transformers::{
            attention::csa::AttentionMask,
            decoders::stack::{
                DecoderStack,
                DecoderStackMeta,
                UniformStackConfig,
            },
            embedding::RotarySet,
        },
    },
    burner::{
        module::{
            CanonicalKeys,
            ModuleInit,
            Rekey,
        },
        tensor::Widening,
    },
    errors::BunsenResult,
    kits::language::generation::attention_lm::AttentionLmContractConfig,
    ops::{
        embedding::{
            SinusoidDivisor,
            SinusoidOrder,
            TimestepEmbeddingConfig,
        },
        flow::{
            EulerFlowPlan,
            EulerFlowStep,
            FlowVelocity,
            FlowVelocityField,
        },
    },
};

/// Common meta for [`VoxCpmLocalDit`] and its config.
pub trait VoxCpmLocalDitMeta {
    /// The latent width it reads and writes, `F`.
    fn feat_dim(&self) -> usize;

    /// The stack's width, `H`: the width of `mu` and the time condition.
    fn d_model(&self) -> usize;

    /// The stack's layers.
    fn n_layers(&self) -> usize;
}

/// Config for [`VoxCpmLocalDit`].
#[derive(Config, Debug)]
pub struct VoxCpmLocalDitConfig {
    /// The stack's geometry. Only the stack is built from it
    /// ([`stack`](Self::stack)); its `n_vocab` and head are unused.
    pub lm: AttentionLmContractConfig,

    /// The latent width it reads and writes, `F`.
    pub feat_dim: usize,
}

impl VoxCpmLocalDitConfig {
    /// The stack: [`lm`](Self::lm)'s
    /// [`dense_stack`](AttentionLmContractConfig::dense_stack), every layer's
    /// attention [`Bidirectional`](AttentionMask::Bidirectional), and the
    /// rotary embedding turned in f32 ([`Widening::F32`]).
    pub fn stack(&self) -> UniformStackConfig {
        let mut stack = self.lm.dense_stack();
        stack.layer.attn.attention_mut().mask = AttentionMask::Bidirectional;
        stack.rotary.widening = Widening::F32;
        stack
    }

    /// A time MLP: `H` to `H` to `H`, `SiLU` between, with biases.
    fn time_mlp(&self) -> BunsenMlpConfig {
        let d = self.d_model();
        BunsenMlpConfig::new(d, d, d).with_act(BunsenActivationConfig::Silu)
    }
}

impl VoxCpmLocalDitMeta for VoxCpmLocalDitConfig {
    fn feat_dim(&self) -> usize {
        self.feat_dim
    }

    fn d_model(&self) -> usize {
        self.lm.d_model
    }

    fn n_layers(&self) -> usize {
        self.lm.n_layers
    }
}

impl ModuleInit<VoxCpmLocalDit> for VoxCpmLocalDitConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<VoxCpmLocalDit> {
        let (f, d) = (self.feat_dim, self.d_model());
        Ok(VoxCpmLocalDit {
            in_proj: LinearConfig::new(f, d).init(device),
            cond_proj: LinearConfig::new(f, d).init(device),
            out_proj: LinearConfig::new(d, f).init(device),
            time_mlp: self.time_mlp().try_init(device)?,
            delta_time_mlp: self.time_mlp().try_init(device)?,
            stack: self.stack().try_init(device)?,
        })
    }
}

/// `VoxCPM`'s local diffusion transformer (`LocDiT`): the flow velocity of a
/// patch of latents, given its condition.
///
/// The stack reads one bidirectional sequence (positions from 0):
///
/// - `mu`, `M` rows of the stack's width: the language models' state;
/// - one time row, the step's time condition ([`time_rows`](Self::time_rows));
/// - the condition patch, `C` latents through [`cond_proj`](Self::cond_proj):
///   the previous patch;
/// - the state, `P` latents through [`in_proj`](Self::in_proj);
///
/// and the velocity is [`out_proj`](Self::out_proj) of the stack's output
/// at the state's rows.
///
/// A solve guides it by classifier-free guidance: the unconditional rows
/// zero `mu` and keep the condition patch, and both run as one batch
/// ([`field`](Self::field)).
///
/// ## Discussion
///
/// The time condition is `time_mlp(e(t)) + delta_time_mlp(e(0))`, `e` the
/// sinusoidal embedding [`time_sinusoid`](Self::time_sinusoid): `VoxCPM`'s
/// estimator takes a second time, the step's interval, which its
/// `UnifiedCFM` sets to 0 outside its mean-flow mode, and which caramel.py
/// always embeds at 0.
#[derive(burn::module::Module, Debug)]
pub struct VoxCpmLocalDit {
    /// The state's projection, `[F, H]`, with a bias.
    pub in_proj: Linear,

    /// The condition patch's projection, `[F, H]`, with a bias.
    pub cond_proj: Linear,

    /// The velocity's projection, `[H, F]`, with a bias.
    pub out_proj: Linear,

    /// The time's MLP.
    pub time_mlp: BunsenMlp,

    /// The interval's MLP.
    pub delta_time_mlp: BunsenMlp,

    /// The bidirectional layers, and the stack's final norm.
    pub stack: DecoderStack,
}

impl VoxCpmLocalDitMeta for VoxCpmLocalDit {
    fn feat_dim(&self) -> usize {
        self.in_proj.weight.dims()[0]
    }

    fn d_model(&self) -> usize {
        self.in_proj.weight.dims()[1]
    }

    fn n_layers(&self) -> usize {
        self.stack.n_layers()
    }
}

impl VoxCpmLocalDit {
    /// The sinusoidal embedding of a time, before the time MLPs: sines first,
    /// over `H / 2 - 1`, at 1000 times the time (`VoxCPM`'s
    /// `SinusoidalPosEmb`).
    pub fn time_sinusoid(&self) -> TimestepEmbeddingConfig {
        TimestepEmbeddingConfig::new(self.d_model())
            .with_order(SinusoidOrder::SinFirst)
            .with_divisor(SinusoidDivisor::HalfMinusOne)
            .with_input_scale(1000.0)
    }

    /// The time condition at each of `times`: `time_mlp(e(t)) +
    /// delta_time_mlp(e(0))`, the sinusoids computed in f32 and cast to the
    /// model's dtype.
    ///
    /// # Returns
    /// `[times.len(), H]`.
    pub fn time_rows(
        &self,
        times: &[f32],
    ) -> Tensor<2> {
        let device = self.in_proj.weight.val().device();
        let dtype: DType = self.in_proj.weight.val().dtype();
        let sinusoid = self.time_sinusoid();
        let embed = |ts: &[f32]| {
            let rows: Vec<Tensor<2>> = ts
                .iter()
                .map(|&t| sinusoid.embed(t, &device).unsqueeze_dim(0))
                .collect();
            Tensor::cat(rows, 0).cast(dtype)
        };
        let delta = self.delta_time_mlp.forward(embed(&[0.0]));
        self.time_mlp.forward(embed(times)) + delta
    }

    /// The time condition of each step of `plan`, at the step's start: row
    /// `i` is step `i`'s ([`EulerFlowStep::index`]).
    ///
    /// # Returns
    /// `[plan.step_count(), H]`.
    pub fn time_table(
        &self,
        plan: &EulerFlowPlan,
    ) -> Tensor<2> {
        let starts: Vec<f32> = plan.times()[..plan.step_count()]
            .iter()
            .map(|&t| t as f32)
            .collect();
        self.time_rows(&starts)
    }

    /// The stack's rotary tables over a velocity's sequence: `mu_rows` rows
    /// of `mu`, the time row, `cond_rows` rows of the condition patch and
    /// `state_rows` of the state, from position 0: what
    /// [`velocity_with`](Self::velocity_with) applies.
    ///
    /// The tables are built for exactly that length: a scaled rotary (as
    /// `LongRoPE`'s) chooses its scale by the length, so a longer table
    /// clipped to it is not the same table.
    pub fn rotary(
        &self,
        mu_rows: usize,
        cond_rows: usize,
        state_rows: usize,
        device: &Device,
    ) -> RotarySet {
        self.stack
            .rotary(mu_rows + 1 + cond_rows + state_rows, device)
    }

    /// The velocity of the state `x`, the stack's rotary tables built for
    /// the call.
    ///
    /// # Arguments
    /// - `x` - `[N, P, F]`: the state.
    /// - `mu` - `[N, M, H]`: the conditioning rows.
    /// - `time` - `[1, H]`: the time condition, every row's
    ///   ([`time_rows`](Self::time_rows)).
    /// - `cond` - `[N, C, H]`: the condition patch through
    ///   [`cond_proj`](Self::cond_proj).
    ///
    /// # Returns
    /// `[N, P, F]`.
    pub fn velocity(
        &self,
        x: Tensor<3>,
        mu: Tensor<3>,
        time: Tensor<2>,
        cond: Tensor<3>,
    ) -> Tensor<3> {
        let (seq, rows) = self.velocity_sequence(x, mu, time, cond);
        self.velocity_out(self.stack.encoder_forward(seq, None), rows)
    }

    /// [`velocity`](Self::velocity) under prebuilt rotary tables: those of
    /// [`rotary`](Self::rotary) at the call's `M`, `C` and `P`, which a solve
    /// at one shape builds once for every step. Equal to
    /// [`velocity`](Self::velocity), bit for bit.
    ///
    /// # Panics
    /// If `rotary` does not cover positions `0..M + 1 + C + P` exactly.
    pub fn velocity_with(
        &self,
        x: Tensor<3>,
        mu: Tensor<3>,
        time: Tensor<2>,
        cond: Tensor<3>,
        rotary: &RotarySet,
    ) -> Tensor<3> {
        let (seq, rows) = self.velocity_sequence(x, mu, time, cond);
        assert_eq!(
            rotary.positions(),
            0..rows.iter().sum::<usize>() + 1,
            "VoxCpmLocalDit::velocity_with: the rotary tables cover the sequence"
        );
        self.velocity_out(self.stack.forward_hidden(seq, rotary, None), rows)
    }

    /// The stack's input sequence, `[N, M + 1 + C + P, H]`, and its `[M, C,
    /// P]`.
    fn velocity_sequence(
        &self,
        x: Tensor<3>,
        mu: Tensor<3>,
        time: Tensor<2>,
        cond: Tensor<3>,
    ) -> (Tensor<3>, [usize; 3]) {
        let d = self.d_model();
        let [n, p] = crate::contracts::unpack_shape_contract!(
            ["N", "P", "F"],
            &x.dims(),
            &["N", "P"],
            &[("F", self.feat_dim())]
        );
        let [m] = crate::contracts::unpack_shape_contract!(
            ["N", "M", "H"],
            &mu.dims(),
            &["M"],
            &[("N", n), ("H", d)]
        );
        let [c] = crate::contracts::unpack_shape_contract!(
            ["N", "C", "H"],
            &cond.dims(),
            &["C"],
            &[("N", n), ("H", d)]
        );
        crate::contracts::assert_shape_contract!(
            ["one", "H"],
            &time.dims(),
            &[("one", 1), ("H", d)]
        );
        let time = time.unsqueeze_dim::<3>(0).expand([n, 1, d]);
        let seq = Tensor::cat(vec![mu, time, cond, self.in_proj.forward(x)], 1);
        (seq, [m, c, p])
    }

    /// The velocity, `[N, P, F]`: [`out_proj`](Self::out_proj) of the
    /// stack's output at the state's rows.
    fn velocity_out(
        &self,
        out: Tensor<3>,
        [m, c, p]: [usize; 3],
    ) -> Tensor<3> {
        self.out_proj.forward(out.narrow(1, m + 1 + c, p))
    }

    /// One patch's velocity field for a guided solve
    /// ([`EulerFlowPlan::solve`]): the conditional rows read `mu`, the
    /// unconditional ones zeros, both the condition patch, as one batch of
    /// `2 B` ([`FlowVelocity::from_halves`]); an unguided step runs the
    /// conditional rows alone.
    ///
    /// # Arguments
    /// - `mu` - `[B, M, H]`: the conditioning rows.
    /// - `cond` - `[B, C, F]`: the condition patch.
    /// - `time_table` - `[S, H]`: the plan's time conditions
    ///   ([`time_table`](Self::time_table)), indexed by step.
    ///
    /// Each velocity builds the stack's rotary tables
    /// ([`velocity`](Self::velocity)) unless the field is given prebuilt
    /// ones ([`with_rotary`](VoxCpmLocalDitField::with_rotary)).
    pub fn field(
        &self,
        mu: Tensor<3>,
        cond: Tensor<3>,
        time_table: Tensor<2>,
    ) -> VoxCpmLocalDitField<'_> {
        let [batch] = crate::contracts::unpack_shape_contract!(
            ["B", "M", "H"],
            &mu.dims(),
            &["B"],
            &[("H", self.d_model())]
        );
        crate::contracts::assert_shape_contract!(
            ["B", "C", "F"],
            &cond.dims(),
            &[("B", batch), ("F", self.feat_dim())]
        );
        let cond = self.cond_proj.forward(cond);
        VoxCpmLocalDitField {
            dit: self,
            mu: Tensor::cat(vec![mu.clone(), mu.zeros_like()], 0),
            cond: Tensor::cat(vec![cond.clone(), cond], 0),
            time_table,
            batch,
            rotary: None,
        }
    }
}

impl CanonicalKeys for VoxCpmLocalDit {
    fn canonical_rekey(&self) -> Rekey {
        Rekey::keep_rest().mount_canonical("stack.", &self.stack)
    }
}

/// One patch's [`VoxCpmLocalDit`] velocity, as a solve's
/// [`FlowVelocityField`] ([`VoxCpmLocalDit::field`]).
pub struct VoxCpmLocalDitField<'a> {
    dit: &'a VoxCpmLocalDit,

    /// `[2 B, M, H]`: `mu`, then zeros.
    mu: Tensor<3>,

    /// `[2 B, C, H]`: the projected condition patch, twice.
    cond: Tensor<3>,

    /// `[S, H]`.
    time_table: Tensor<2>,

    /// `B`.
    batch: usize,

    /// The stack's rotary tables, prebuilt; `None`, each velocity builds its
    /// own.
    rotary: Option<&'a RotarySet>,
}

impl<'a> VoxCpmLocalDitField<'a> {
    /// The field under prebuilt rotary tables: each velocity is
    /// [`velocity_with`](VoxCpmLocalDit::velocity_with) them, bit for bit
    /// the velocity that builds its own, without building them.
    ///
    /// # Arguments
    /// - `rotary` - [`VoxCpmLocalDit::rotary`] at the field's `M` and `C`, and
    ///   the state's `P`.
    pub fn with_rotary(
        self,
        rotary: &'a RotarySet,
    ) -> Self {
        Self {
            rotary: Some(rotary),
            ..self
        }
    }

    /// The velocity of `x` under `mu` and `cond`, at `time`: prebuilt rotary
    /// tables or not.
    fn velocity_of(
        &self,
        x: Tensor<3>,
        mu: Tensor<3>,
        time: Tensor<2>,
        cond: Tensor<3>,
    ) -> Tensor<3> {
        match self.rotary {
            Some(rotary) => self.dit.velocity_with(x, mu, time, cond, rotary),
            None => self.dit.velocity(x, mu, time, cond),
        }
    }
}

impl FlowVelocityField<3> for VoxCpmLocalDitField<'_> {
    /// The velocity at `x`, `[B, P, F]`, and the step's time condition (its
    /// [`index`](EulerFlowStep::index)'s row of the time table).
    fn velocity(
        &mut self,
        x: Tensor<3>,
        step: &EulerFlowStep,
    ) -> FlowVelocity<3> {
        let time = self.time_table.clone().narrow(0, step.index, 1);
        if step.guided {
            FlowVelocity::from_halves(self.velocity_of(
                Tensor::cat(vec![x.clone(), x], 0),
                self.mu.clone(),
                time,
                self.cond.clone(),
            ))
        } else {
            let b = self.batch;
            FlowVelocity::unguided(self.velocity_of(
                x,
                self.mu.clone().narrow(0, 0, b),
                time,
                self.cond.clone().narrow(0, 0, b),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::Distribution;
    use serial_test::serial;

    use super::*;
    use crate::{
        ops::flow::{
            EulerFlowConfig,
            FlowGuidance,
        },
        support::testing::{
            REORDER,
            assert_meta,
            assert_tensors_close,
            guarded_performance_device,
            seeded_tensor,
        },
    };

    fn config() -> VoxCpmLocalDitConfig {
        VoxCpmLocalDitConfig::new(
            AttentionLmContractConfig::new(0, 16, 2, 4, 2, 8, 24).with_rms_eps(1e-5),
            6,
        )
    }

    /// The stack is the contract's, every layer bidirectional and the rotary
    /// turned in f32; the config and the module answer the meta alike.
    #[test]
    #[serial]
    fn test_geometry() {
        let (device, _memory) = guarded_performance_device();
        let config = config();
        let stack = config.stack();
        assert_eq!(
            stack.layer.attn.attention().mask,
            AttentionMask::Bidirectional
        );
        assert_eq!(stack.rotary.widening, Widening::F32);
        let model = config.init(&device);
        assert_meta!([config, model] => { feat_dim: 6, d_model: 16, n_layers: 2 });
        assert_eq!(model.out_proj.weight.dims(), [16, 6]);
    }

    /// The time rows are the time MLP of each time's sinusoid plus the delta
    /// MLP's of 0; a plan's table is its step starts'.
    #[test]
    #[serial]
    fn test_time_rows() {
        let (device, _memory) = guarded_performance_device();
        let model = config().init(&device);
        let rows = model.time_rows(&[1.0, 0.25]);
        assert_eq!(rows.dims(), [2, 16]);
        let sinusoid = model.time_sinusoid();
        let expected = model
            .time_mlp
            .forward(sinusoid.embed(0.25, &device).unsqueeze_dim::<2>(0))
            + model
                .delta_time_mlp
                .forward(sinusoid.embed(0.0, &device).unsqueeze_dim::<2>(0));
        assert_tensors_close(&rows.narrow(0, 1, 1), &expected, REORDER);

        let plan = EulerFlowConfig::new(4).plan();
        let table = model.time_table(&plan);
        assert_eq!(table.dims(), [4, 16]);
        assert_tensors_close(&table, &model.time_rows(&[1.0, 0.75, 0.5, 0.25]), REORDER);
    }

    /// The field runs the conditional and unconditional rows as one batch:
    /// each half is the velocity of its rows alone, the unconditional rows'
    /// `mu` zero; unguided, the conditional rows alone.
    #[test]
    #[serial]
    fn test_field_halves() {
        let (device, _memory) = guarded_performance_device();
        let model = config().init(&device);
        let normal = Distribution::Normal(0.0, 1.0);
        let mu = seeded_tensor(1, [2, 2, 16], normal, &device);
        let cond = seeded_tensor(2, [2, 3, 6], normal, &device);
        let x = seeded_tensor(3, [2, 4, 6], normal, &device);
        let plan = EulerFlowConfig::new(3)
            .with_guidance(FlowGuidance::Cfg)
            .plan();
        let table = model.time_table(&plan);
        let step = plan.steps().nth(1).unwrap();
        let time = table.clone().narrow(0, 1, 1);
        let projected = model.cond_proj.forward(cond.clone());

        let mut field = model.field(mu.clone(), cond.clone(), table.clone());
        let v = field.velocity(x.clone(), &step);
        let conditional = model.velocity(x.clone(), mu.clone(), time.clone(), projected.clone());
        let unconditional = model.velocity(x.clone(), mu.zeros_like(), time, projected);
        assert_tensors_close(&v.conditional, &conditional, REORDER);
        assert_tensors_close(&v.unconditional.unwrap(), &unconditional, REORDER);

        let unguided = EulerFlowStep {
            guided: false,
            ..step
        };
        let v = field.velocity(x, &unguided);
        assert!(v.unconditional.is_none());
        assert_tensors_close(&v.conditional, &conditional, REORDER);
    }

    /// Prebuilt rotary tables change nothing, bit for bit: a velocity under
    /// them is the velocity that builds its own, and a field under them
    /// solves the same patch, guided and unguided steps alike.
    #[test]
    #[serial]
    fn test_prebuilt_rotary() {
        let (device, _memory) = guarded_performance_device();
        let model = config().init(&device);
        let normal = Distribution::Normal(0.0, 1.0);
        let mu = seeded_tensor(1, [2, 2, 16], normal, &device);
        let cond = seeded_tensor(2, [2, 3, 6], normal, &device);
        let x = seeded_tensor(3, [2, 4, 6], normal, &device);
        let rotary = model.rotary(2, 3, 4, &device);
        assert_eq!(rotary.positions(), 0..10);

        let plan = EulerFlowConfig::new(4)
            .with_guidance(FlowGuidance::CFG_ZERO_STAR)
            .plan();
        let table = model.time_table(&plan);
        let time = table.clone().narrow(0, 1, 1);
        let projected = model.cond_proj.forward(cond.clone());
        model
            .velocity_with(
                x.clone(),
                mu.clone(),
                time.clone(),
                projected.clone(),
                &rotary,
            )
            .into_data()
            .assert_eq(
                &model
                    .velocity(x.clone(), mu.clone(), time, projected)
                    .into_data(),
                true,
            );

        let mut general = model.field(mu.clone(), cond.clone(), table.clone());
        let mut prebuilt = model.field(mu, cond, table).with_rotary(&rotary);
        let unguided = plan.steps().map(|step| EulerFlowStep {
            guided: false,
            ..step
        });
        for step in plan.steps().chain(unguided) {
            let (a, b) = (
                prebuilt.velocity(x.clone(), &step),
                general.velocity(x.clone(), &step),
            );
            a.conditional
                .into_data()
                .assert_eq(&b.conditional.into_data(), true);
            assert_eq!(a.unconditional.is_some(), step.guided);
            if let (Some(a), Some(b)) = (a.unconditional, b.unconditional) {
                a.into_data().assert_eq(&b.into_data(), true);
            }
        }
        plan.solve(x.clone(), &mut prebuilt)
            .into_data()
            .assert_eq(&plan.solve(x, &mut general).into_data(), true);
    }

    /// A velocity under rotary tables of another length is refused.
    #[test]
    #[serial]
    #[should_panic(expected = "the rotary tables cover the sequence")]
    fn test_prebuilt_rotary_of_another_length() {
        let (device, _memory) = guarded_performance_device();
        let model = config().init(&device);
        let normal = Distribution::Normal(0.0, 1.0);
        let x = seeded_tensor(3, [1, 4, 6], normal, &device);
        let mu = seeded_tensor(1, [1, 2, 16], normal, &device);
        let cond = seeded_tensor(2, [1, 3, 16], normal, &device);
        let time = seeded_tensor(4, [1, 16], normal, &device);
        model.velocity_with(x, mu, time, cond, &model.rotary(2, 3, 5, &device));
    }
}
