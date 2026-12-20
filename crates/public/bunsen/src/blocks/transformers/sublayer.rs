//! # The residual sublayer
//!
//! A transformer layer is residual sublayers in turn: each a branch (the
//! attention, the MLP, a convolution) whose output is added back to the
//! stream, with normalizations around it. [`ResidualSublayer`] owns them: its
//! branch module and its four norm slots, so a block holds one per sublayer,
//! and its record nests each under the sublayer's name (`mlp.pre`,
//! `mlp.branch`, `mlp.post`).
//!
//! In the field's terms, the *residual* is the branch's contribution,
//! `tanh(g) · γ ⊙ post(f(pre(x)))` (`γ` a per-channel layer scale and `g` a
//! scalar gate, when the sublayer has them), and the *residual update* is the
//! stream after it,
//! `out(x + residual)`, with `x` the stream after the `input` norm.
//!
//! A branch may return more than its residual (an attention's weights): its
//! output is a [`BranchOutput`], which says where the residual is and what
//! the update gives back, the stream alone or the stream with the rest.
//!
//! A block runs a sublayer by a closure that calls its branch with whatever
//! else the branch takes (a mask, a cache, a condition):
//! [`ResidualSublayer::residual_update_with`], or
//! [`ResidualSublayer::residual`] for the residual alone.

use burn::{
    Tensor,
    config::Config,
    module::{
        Module,
        Param,
    },
    nn::attention::MhaOutput,
    tensor::Device,
};

use crate::{
    blocks::{
        images::drop::drop_path::{
            DropPath,
            DropPathConfig,
        },
        norm::{
            BunsenNormalization,
            BunsenNormalizationConfig,
        },
    },
    burner::module::ModuleInit,
    contracts::unpack_shape_contract,
    errors::{
        BunsenResult,
        WithOkOrPanic,
    },
};

/// Config for a [`ResidualSublayer`]'s norms: each slot's norm, sized to the
/// sublayer's width at init, or `None` for an empty slot.
///
/// ## Discussion
///
/// The [`layer_scale`](Self::layer_scale) is `CaiT`'s `LayerScale`; the
/// [`tanh_gate`](Self::tanh_gate) is Flamingo's gated residual, Mllama's
/// cross-attention layers' and its vision encoder's global layers'. timm
/// names the layer scale `LayerScale` and the [`drop_path`](Self::drop_path)
/// `DropPath`.
#[derive(Config, Debug)]
pub struct ResidualSublayerConfig {
    /// On the stream, before the fork.
    #[config(default = "None")]
    pub input: Option<BunsenNormalizationConfig>,

    /// On the branch's input (a pre-norm block's).
    #[config(default = "None")]
    pub pre: Option<BunsenNormalizationConfig>,

    /// On the branch's output (the sandwich).
    #[config(default = "None")]
    pub post: Option<BunsenNormalizationConfig>,

    /// After the add (a post-norm block's).
    #[config(default = "None")]
    pub out: Option<BunsenNormalizationConfig>,

    /// Whether the residual is scaled per channel by a learned `γ`, after
    /// `post`; initialized to ones. `false`, no scale.
    #[config(default = false)]
    pub layer_scale: bool,

    /// Whether the residual is scaled by `tanh(g)`, `g` a learned scalar,
    /// after the layer scale, and where `g` starts: `Some(g0)`, a gate
    /// initialized to `g0`. `None`, no gate.
    #[config(default = "None")]
    pub tanh_gate: Option<f64>,

    /// The probability of dropping the residual for a whole sample in
    /// training (stochastic depth), after the layer
    /// scale; 0, none.
    #[config(default = 0.0)]
    pub drop_path: f64,
}

/// Where a residual sublayer normalizes: before its branch, or after its
/// sum ([`ResidualSublayerConfig::placed`]).
///
/// ## Discussion
///
/// - [`Pre`](Self::Pre) is Whisper's and Qwen3-ASR's.
/// - [`Post`](Self::Post) is the original Transformer's, and Sortformer v2's;
///   `NeMo`'s `TransformerEncoder` without `pre_ln`.
/// - [`ResPost`](Self::ResPost) is Swin V2's res-post-norm.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum NormPlacement {
    /// Before the sublayer, inside its residual: `x + f(norm(x))`.
    Pre,

    /// After the residual sum: `norm(x + f(x))`.
    Post,

    /// After the branch, inside the residual: `x + norm(f(x))`, the
    /// res-post-norm.
    ResPost,
}

impl ResidualSublayerConfig {
    /// A sublayer normalized by `norm` where `placement` says: a
    /// [`pre_norm`](Self::pre_norm) or a [`post_norm`](Self::post_norm).
    pub fn placed(
        placement: NormPlacement,
        norm: Option<BunsenNormalizationConfig>,
    ) -> Self {
        match placement {
            NormPlacement::Pre => Self::pre_norm(norm),
            NormPlacement::Post => Self::post_norm(norm),
            NormPlacement::ResPost => Self::new().with_post(norm),
        }
    }

    /// A pre-norm sublayer's: `pre` alone.
    pub fn pre_norm(pre: Option<BunsenNormalizationConfig>) -> Self {
        Self::new().with_pre(pre)
    }

    /// A post-norm sublayer's: `out` alone.
    pub fn post_norm(out: Option<BunsenNormalizationConfig>) -> Self {
        Self::new().with_out(out)
    }

    /// The sublayer around `branch`, its norms `width` wide, on `device`.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), as a norm's or
    /// the drop path's `try_init`: a norm that can't be `width` wide, a drop
    /// probability outside `[0, 1]`.
    pub fn try_init<M: Module>(
        &self,
        branch: M,
        width: usize,
        device: &Device,
    ) -> BunsenResult<ResidualSublayer<M>> {
        let norm = |c: &Option<BunsenNormalizationConfig>| {
            c.as_ref()
                .map(|c| c.clone().with_num_features(width).try_init(device))
                .transpose()
        };
        Ok(ResidualSublayer {
            input: norm(&self.input)?,
            pre: norm(&self.pre)?,
            branch,
            post: norm(&self.post)?,
            out: norm(&self.out)?,
            scale: self
                .layer_scale
                .then(|| Param::from_tensor(Tensor::ones([width], device))),
            gate: self
                .tanh_gate
                .map(|g0| Param::from_tensor(Tensor::full([1], g0, device))),
            drop_path: (self.drop_path > 0.0)
                .then(|| {
                    DropPathConfig::new()
                        .with_drop_prob(self.drop_path)
                        .try_init(device)
                })
                .transpose()?,
        })
    }

    /// [`try_init`](Self::try_init), panicking with its error's report.
    ///
    /// # Panics
    ///
    /// When `try_init` fails.
    pub fn init<M: Module>(
        &self,
        branch: M,
        width: usize,
        device: &Device,
    ) -> ResidualSublayer<M> {
        self.try_init(branch, width, device).ok_or_panic()
    }
}

/// A residual sublayer: a branch module and the normalizations around it, in
/// four slots:
///
/// 1. `input`, on the stream before the fork: both the skip and the branch see
///    `input(x)`;
/// 2. `pre`, on the branch's input (a pre-norm block's);
/// 3. `post`, on the branch's output (the sandwich's post-norms);
/// 4. `out`, after the add (a post-norm block's).
///
/// An empty slot is the identity, and holds no parameters. A layer scale,
/// when the sublayer has one, scales the residual per channel after `post`;
/// a gate, when it has one, scales it by `tanh(g)` after that.
///
/// Built by [`ResidualSublayerConfig::init`] around its branch.
///
/// ## Discussion
///
/// Gemma 2's and 3's sandwich post-norms are the `post` slot.
#[derive(Module, Debug)]
pub struct ResidualSublayer<M: Module> {
    /// On the stream, before the fork.
    pub input: Option<BunsenNormalization>,

    /// On the branch's input.
    pub pre: Option<BunsenNormalization>,

    /// The branch: the attention, the MLP, a convolution.
    pub branch: M,

    /// On the branch's output.
    pub post: Option<BunsenNormalization>,

    /// After the add.
    pub out: Option<BunsenNormalization>,

    /// The residual's per-channel layer scale `γ`, `[width]`, if any.
    pub scale: Option<Param<Tensor<1>>>,

    /// The residual's gate `g`, `[1]`, if any: the residual is scaled by
    /// `tanh(g)`. The checkpoint's scalar, not its `tanh`.
    pub gate: Option<Param<Tensor<1>>>,

    /// The residual's stochastic depth, if any: a no-op in eval.
    pub drop_path: Option<DropPath>,
}

impl<M: Module> ResidualSublayer<M> {
    /// `x` through `norm`, or as it is in an empty slot.
    fn apply<const D: usize>(
        norm: &Option<BunsenNormalization>,
        x: Tensor<D>,
    ) -> Tensor<D> {
        match norm {
            Some(norm) => norm.forward(x),
            None => x,
        }
    }

    /// The branch's input: `pre(x)`, `x` the stream after `input`.
    pub fn branch_input<const D: usize>(
        &self,
        x: Tensor<D>,
    ) -> Tensor<D> {
        Self::apply(&self.pre, x)
    }

    /// `r` through `post`, then the layer scale, the gate and the drop path,
    /// if any.
    fn finish<const D: usize>(
        &self,
        r: Tensor<D>,
    ) -> Tensor<D> {
        let r = Self::apply(&self.post, r);
        let r = match &self.scale {
            Some(scale) => {
                let [width] = unpack_shape_contract!(["width"], &scale.dims());
                #[cfg(any(debug_assertions, test))]
                crate::contracts::assert_shape_contract_periodically!(
                    [..., "width"],
                    &r.dims(),
                    &[("width", width)]
                );
                let mut shape = [1; D];
                shape[D - 1] = width;
                r * scale.val().reshape(shape)
            }
            None => r,
        };
        let r = match &self.gate {
            Some(gate) => {
                #[cfg(any(debug_assertions, test))]
                crate::contracts::assert_shape_contract_periodically!(
                    ["one"],
                    &gate.dims(),
                    &[("one", 1)]
                );
                r * gate.val().tanh().reshape([1; D])
            }
            None => r,
        };
        match &self.drop_path {
            Some(drop) => drop.forward(r),
            None => r,
        }
    }

    /// The residual: `tanh(g) · γ ⊙ post(f(branch, pre(x)))`, `x` the stream
    /// after `input`; `f` runs the branch with whatever else it takes.
    pub fn residual<const D: usize>(
        &self,
        x: Tensor<D>,
        f: impl FnOnce(&M, Tensor<D>) -> Tensor<D>,
    ) -> Tensor<D> {
        #[cfg(any(debug_assertions, test))]
        let shape = x.dims();
        let r = f(&self.branch, self.branch_input(x));
        #[cfg(any(debug_assertions, test))]
        Self::assert_residual_fits(&shape, &r);
        self.finish(r)
    }

    /// A branch's residual has its stream's shape exactly: an add would
    /// broadcast a residual of the wrong length (`[B, 1, D]` over `[B, T,
    /// D]`) without an error. A rank-generic shape has no contract pattern,
    /// so the shapes are compared whole.
    #[cfg(any(debug_assertions, test))]
    fn assert_residual_fits<const D: usize>(
        stream: &[usize; D],
        residual: &Tensor<D>,
    ) {
        assert_eq!(
            &residual.dims(),
            stream,
            "a sublayer's residual is not its stream's shape"
        );
    }

    /// The residual update: `out(x + tanh(g) · γ ⊙ post(r))`, with `x` first
    /// through `input`, and `r` the residual in `f(branch, pre(x))`'s output;
    /// the output's [`Updated`](BranchOutput::Updated) form, the new stream in the
    /// residual's place.
    pub fn residual_update_with<const D: usize, O: BranchOutput<D>>(
        &self,
        x: Tensor<D>,
        f: impl FnOnce(&M, Tensor<D>) -> O,
    ) -> O::Updated {
        let x = Self::apply(&self.input, x);
        f(&self.branch, self.branch_input(x.clone())).into_updated(|residual| {
            #[cfg(any(debug_assertions, test))]
            Self::assert_residual_fits(&x.dims(), &residual);
            Self::apply(&self.out, x + self.finish(residual))
        })
    }
}

/// What a [`ResidualSublayer`]'s branch returns: its residual, and anything
/// that comes with it.
///
/// A residual update takes the residual out, and gives back
/// [`Updated`](Self::Updated): the new stream alone for a plain tensor, or
/// the new stream with the rest of the output (a tuple, a struct).
pub trait BranchOutput<const D: usize> {
    /// What the residual update returns.
    type Updated;

    /// This output, its residual `r` replaced by `update(r)`, the new stream.
    fn into_updated(
        self,
        update: impl FnOnce(Tensor<D>) -> Tensor<D>,
    ) -> Self::Updated;
}

/// The residual alone: the update returns the stream.
impl<const D: usize> BranchOutput<D> for Tensor<D> {
    type Updated = Tensor<D>;

    fn into_updated(
        self,
        update: impl FnOnce(Tensor<D>) -> Tensor<D>,
    ) -> Tensor<D> {
        update(self)
    }
}

/// An attention's output: the update returns the stream (in the context's
/// place) and the attention weights, `(stream, weights)`.
impl BranchOutput<3> for MhaOutput {
    type Updated = (Tensor<3>, Tensor<4>);

    fn into_updated(
        self,
        update: impl FnOnce(Tensor<3>) -> Tensor<3>,
    ) -> (Tensor<3>, Tensor<4>) {
        (update(self.context), self.weights)
    }
}

#[cfg(test)]
mod tests {
    use burn::{
        module::Param,
        nn::{
            Linear,
            LinearConfig,
            RmsNormConfig,
        },
        tensor::Tolerance,
    };
    use googletest::prelude::*;
    use serial_test::serial;

    use super::*;
    use crate::support::testing::{
        IDENTICAL,
        cpu_device,
        matching::TensorMatcher,
        seeded_tensor,
    };

    fn rms() -> Option<BunsenNormalizationConfig> {
        Some(BunsenNormalizationConfig::Rms(RmsNormConfig::new(0)))
    }

    /// A drop path is a training regularizer: in eval the residual update is
    /// the one without it.
    #[test]
    #[serial]
    fn test_drop_path_is_a_no_op_in_eval() {
        let device = cpu_device();
        let branch = LinearConfig::new(3, 3).init(&device);
        let plain = ResidualSublayerConfig::pre_norm(rms()).init(branch.clone(), 3, &device);
        let dropped = ResidualSublayerConfig::pre_norm(rms())
            .with_drop_path(0.5)
            .init(branch, 3, &device);
        assert_that!(dropped.drop_path, some(anything()));
        assert_that!(plain.drop_path, none());
        let x = Tensor::<2>::from_floats([[1.0, -2.0, 0.5], [0.25, 3.0, -1.0]], &device);
        TensorMatcher::close_to(
            &plain.residual_update_with(x.clone(), |b, z| b.forward(z)),
            IDENTICAL,
        )
        .assert(&dropped.residual_update_with(x, |b, z| b.forward(z)));
    }

    /// A sublayer over a `Linear`, every slot's norm with a gain of its own.
    fn sublayer(config: ResidualSublayerConfig) -> ResidualSublayer<Linear> {
        let device = cpu_device();
        let mut s = config.init(LinearConfig::new(3, 3).init(&device), 3, &device);
        for (g, norm) in [
            (1.5, &mut s.input),
            (0.5, &mut s.pre),
            (2.0, &mut s.post),
            (3.0, &mut s.out),
        ] {
            if let Some(BunsenNormalization::Rms(r)) = norm {
                r.gamma = Param::from_tensor(Tensor::from_floats([g, g, g], &device));
            }
        }
        s
    }

    fn x() -> Tensor<2> {
        Tensor::from_floats([[1.0, -2.0, 4.0], [0.5, 0.25, -1.0]], &cpu_device())
    }

    fn n(
        norm: &Option<BunsenNormalization>,
        x: Tensor<2>,
    ) -> Tensor<2> {
        norm.as_ref().unwrap().forward(x)
    }

    /// Each slot alone, and all four, are their hand-written forms; an empty
    /// slot holds no parameters.
    #[test]
    #[serial]
    fn test_slots() {
        let tol = Tolerance::default();
        let x = x();
        let f = |l: &Linear, z: Tensor<2>| l.forward(z);

        let s = sublayer(ResidualSublayerConfig::new());
        TensorMatcher::close_to(&(x.clone() + s.branch.forward(x.clone())), tol)
            .assert(&s.residual_update_with(x.clone(), f));
        #[cfg(feature = "store")]
        {
            use burn::store::ModuleSnapshot;
            let names: Vec<String> = s
                .collect(None, None, false)
                .into_iter()
                .map(|t| t.name)
                .collect();
            assert_that!(names, elements_are![eq("branch.weight"), eq("branch.bias")]);
        }

        let s = sublayer(ResidualSublayerConfig::pre_norm(rms()).with_post(rms()));
        TensorMatcher::close_to(
            &(x.clone() + n(&s.post, s.branch.forward(n(&s.pre, x.clone())))),
            tol,
        )
        .assert(&s.residual_update_with(x.clone(), f));

        let s = sublayer(ResidualSublayerConfig::post_norm(rms()));
        TensorMatcher::close_to(&n(&s.out, x.clone() + s.branch.forward(x.clone())), tol)
            .assert(&s.residual_update_with(x.clone(), f));

        let s = sublayer(
            ResidualSublayerConfig::new()
                .with_input(rms())
                .with_pre(rms())
                .with_post(rms())
                .with_out(rms()),
        );
        let xi = n(&s.input, x.clone());
        TensorMatcher::close_to(
            &n(
                &s.out,
                xi.clone() + n(&s.post, s.branch.forward(n(&s.pre, xi.clone()))),
            ),
            tol,
        )
        .assert(&s.residual_update_with(x.clone(), f));
    }

    /// A layer scale multiplies the residual per channel, after `post`, in
    /// the residual and in the update; it starts at ones, and is recorded as
    /// `scale`.
    #[test]
    #[serial]
    fn test_layer_scale() {
        let tol = Tolerance::default();
        let x = x();
        let f = |l: &Linear, z: Tensor<2>| l.forward(z);
        let mut s = sublayer(
            ResidualSublayerConfig::new()
                .with_post(rms())
                .with_layer_scale(true),
        );
        let width = x.dims()[1];
        let scale = s.scale.as_ref().expect("a layer scale");
        assert_eq!(
            scale.val().into_data(),
            Tensor::<1>::ones([width], &x.device()).into_data()
        );
        let gamma: Tensor<1> =
            seeded_tensor(4, [width], burn::tensor::Distribution::Default, &x.device());
        s.scale = Some(Param::from_tensor(gamma.clone()));
        let residual = n(&s.post, s.branch.forward(x.clone())) * gamma.unsqueeze::<2>();
        TensorMatcher::close_to(&residual, tol).assert(&s.residual(x.clone(), f));
        TensorMatcher::close_to(&(x.clone() + residual), tol)
            .assert(&s.residual_update_with(x.clone(), f));
        #[cfg(feature = "store")]
        {
            use burn::store::ModuleSnapshot;
            let names: Vec<String> = s
                .collect(None, None, false)
                .into_iter()
                .map(|t| t.name)
                .collect();
            assert_that!(names, contains(eq("scale")));
        }
        assert_that!(sublayer(ResidualSublayerConfig::new()).scale, none());
    }

    /// A gate scales the residual by `tanh(g)`, after the layer scale, in
    /// the residual and in the update; it starts at the configured `g0`, holds
    /// `g` itself (not its `tanh`), and is recorded as `gate`.
    #[test]
    #[serial]
    fn test_tanh_gate() {
        let tol = Tolerance::default();
        let x = x();
        let f = |l: &Linear, z: Tensor<2>| l.forward(z);
        let mut s = sublayer(
            ResidualSublayerConfig::new()
                .with_post(rms())
                .with_layer_scale(true)
                .with_tanh_gate(Some(0.75)),
        );
        let gate = s.gate.as_ref().expect("a gate");
        assert_that!(gate.dims(), elements_are![eq(1)]);
        gate.val().into_data().assert_eq(
            &Tensor::<1>::from_floats([0.75], &x.device()).into_data(),
            false,
        );
        let width = x.dims()[1];
        let gamma: Tensor<1> =
            seeded_tensor(4, [width], burn::tensor::Distribution::Default, &x.device());
        s.scale = Some(Param::from_tensor(gamma.clone()));
        s.gate = Some(Param::from_tensor(Tensor::from_floats([-0.5], &x.device())));
        let residual =
            n(&s.post, s.branch.forward(x.clone())) * gamma.unsqueeze::<2>() * (-0.5f64).tanh();
        TensorMatcher::close_to(&residual, tol).assert(&s.residual(x.clone(), f));
        TensorMatcher::close_to(&(x.clone() + residual), tol)
            .assert(&s.residual_update_with(x.clone(), f));
        #[cfg(feature = "store")]
        {
            use burn::store::ModuleSnapshot;
            let names: Vec<String> = s
                .collect(None, None, false)
                .into_iter()
                .map(|t| t.name)
                .collect();
            assert_that!(names, contains(eq("gate")));
        }
        assert_that!(sublayer(ResidualSublayerConfig::new()).gate, none());
    }

    /// A branch output with a side output: the stream, and what rides along.
    struct WithAux {
        residual: Tensor<2>,
        aux: f32,
    }

    impl BranchOutput<2> for WithAux {
        type Updated = (Tensor<2>, f32);

        fn into_updated(
            self,
            update: impl FnOnce(Tensor<2>) -> Tensor<2>,
        ) -> (Tensor<2>, f32) {
            (update(self.residual), self.aux)
        }
    }

    /// A side output comes back beside the stream, untouched; the stream is
    /// the plain form's; the context form passes its context to `f`.
    #[test]
    #[serial]
    fn test_branch_outputs() {
        let tol = Tolerance::default();
        let x = x();
        let s = sublayer(
            ResidualSublayerConfig::new()
                .with_input(rms())
                .with_pre(rms())
                .with_post(rms())
                .with_out(rms()),
        );
        let plain = s.residual_update_with(x.clone(), |l, z| l.forward(z));

        let (stream, aux) = s.residual_update_with(x.clone(), |l, z| WithAux {
            residual: l.forward(z),
            aux: 7.0,
        });
        TensorMatcher::close_to(&plain, tol).assert(&stream);
        assert_that!(aux, near(7.0, 0.0));
    }
}
