//! [`BunsenGatedMlp`]: `down(act(gate(x)) * up(x))`.

use burn::{
    config::Config,
    module::Module,
    nn::{
        Linear,
        LinearConfig,
    },
    prelude::Tensor,
    tensor::{
        Device,
        FloatDType,
    },
};

use crate::{
    blocks::activation::{
        BunsenActivation,
        BunsenActivationConfig,
    },
    burner::module::{
        InputDTypes,
        ModuleInit,
        ResultDType,
    },
    errors::BunsenResult,
};

/// Common meta for [`BunsenGatedMlp`] and [`BunsenGatedMlpConfig`].
pub trait BunsenGatedMlpMeta {
    /// The input and output width.
    fn d_model(&self) -> usize;

    /// The hidden width.
    fn d_ff(&self) -> usize;
}

/// Config for [`BunsenGatedMlp`].
///
/// Implements [`BunsenGatedMlpMeta`].
///
/// ## Discussion
///
/// Voxtral Realtime's audio encoder biases only its down projection
/// (`down_bias` `Some(true)` without `bias`).
#[derive(Config, Debug)]
pub struct BunsenGatedMlpConfig {
    /// The input and output width.
    pub d_model: usize,

    /// The hidden width.
    pub d_ff: usize,

    /// Whether the three projections carry a bias.
    #[config(default = false)]
    pub bias: bool,

    /// Whether the down projection carries a bias; `None` follows `bias`.
    ///
    /// `Some(true)` without `bias` biases only the down projection.
    #[config(default = "None")]
    pub down_bias: Option<bool>,

    /// The gate's activation: `Silu` for a `SwiGLU`, `GeluApproximate` for a
    /// `GeGLU`.
    #[config(default = "BunsenActivationConfig::Silu")]
    pub act: BunsenActivationConfig,
}

impl BunsenGatedMlpConfig {
    /// Whether the down projection carries a bias: `down_bias`, else `bias`.
    pub fn down_bias(&self) -> bool {
        self.down_bias.unwrap_or(self.bias)
    }
}

impl BunsenGatedMlpMeta for BunsenGatedMlpConfig {
    fn d_model(&self) -> usize {
        self.d_model
    }

    fn d_ff(&self) -> usize {
        self.d_ff
    }
}

impl ModuleInit<BunsenGatedMlp> for BunsenGatedMlpConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<BunsenGatedMlp> {
        let linear = |i, o, bias| LinearConfig::new(i, o).with_bias(bias).init(device);
        Ok(BunsenGatedMlp {
            gate_proj: linear(self.d_model, self.d_ff, self.bias),
            up_proj: linear(self.d_model, self.d_ff, self.bias),
            down_proj: linear(self.d_ff, self.d_model, self.down_bias()),
            act: self.act.try_init(device)?,
        })
    }
}

/// The gated MLP: `down(act(gate(x)) * up(x))` over the last axis of a tensor
/// of any rank. With `silu`, a `SwiGLU`; with tanh-approximated GELU, a
/// `GeGLU`. The general form of burn's `SwiGlu`.
///
/// Built by [`BunsenGatedMlpConfig`].
/// Implements [`BunsenGatedMlpMeta`].
///
/// ## Discussion
///
/// The gated MLP is Shazeer's (2020). The `SwiGLU` is the MLP of Llama, Qwen
/// and their kin; the `GeGLU` is Gemma's. The fields carry the names
/// `transformers` gives them.
#[derive(Module, Debug)]
pub struct BunsenGatedMlp {
    /// `d_model -> d_ff`, the gate.
    pub gate_proj: Linear,

    /// `d_model -> d_ff`.
    pub up_proj: Linear,

    /// `d_ff -> d_model`.
    pub down_proj: Linear,

    /// The gate's activation.
    pub act: BunsenActivation,
}

impl BunsenGatedMlpMeta for BunsenGatedMlp {
    fn d_model(&self) -> usize {
        self.gate_proj.weight.dims()[0]
    }

    fn d_ff(&self) -> usize {
        self.gate_proj.weight.dims()[1]
    }
}

impl BunsenGatedMlp {
    /// The block over `x`'s last axis.
    ///
    /// # Arguments
    /// - `x`: a `[..., d_model]` input.
    ///
    /// # Returns
    /// A `[..., d_model]` result, its leading axes `x`'s.
    pub fn forward<const D: usize>(
        &self,
        x: Tensor<D>,
    ) -> Tensor<D> {
        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            [..., "d_model"],
            &x.dims(),
            &[("d_model", self.d_model())]
        );
        let gate = self.act.forward(self.gate_proj.forward(x.clone()));
        let y = self.down_proj.forward(gate * self.up_proj.forward(x));
        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            [..., "d_model"],
            &y.dims(),
            &[("d_model", self.d_model())]
        );
        y
    }
}

impl InputDTypes for BunsenGatedMlp {
    /// Its projections' dtype.
    fn preferred_dtype(&self) -> FloatDType {
        FloatDType::from(self.up_proj.weight.val().dtype())
    }
}

impl ResultDType for BunsenGatedMlp {
    /// Its own: the result is in its projections' dtype.
    fn result_dtype(
        &self,
        _input: FloatDType,
    ) -> FloatDType {
        self.preferred_dtype()
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::{
        Distribution,
        Tolerance,
    };
    use serial_test::serial;

    use super::*;
    use crate::support::testing::{
        ROUNDING,
        assert_meta,
        assert_tensors_close,
    };

    /// The config and the module agree on `d_model` and `d_ff`, `bias` puts a
    /// bias on the projections, and a zero input leaves only the biases:
    /// `down(silu(b_gate) * b_up)` at every position.
    #[test]
    #[serial]
    fn test_gated_mlp() {
        use burn::{
            nn::Linear,
            tensor::activation::silu,
        };

        use crate::support::testing::cpu_device;
        let config = BunsenGatedMlpConfig::new(6, 10).with_bias(true);
        let mlp: BunsenGatedMlp = config.init(&cpu_device());
        assert_meta!([config, mlp] agree => d_model, d_ff);
        assert!(mlp.up_proj.bias.is_some());
        let y = mlp.forward(Tensor::zeros([2, 3, 6], &cpu_device()));
        let bias = |linear: &Linear| linear.bias.as_ref().unwrap().val().reshape([1, 1, 10]);
        let expected = mlp
            .down_proj
            .forward(silu(bias(&mlp.gate_proj)) * bias(&mlp.up_proj))
            .expand([2, 3, 6]);
        assert_tensors_close(&y, &expected, ROUNDING);
    }

    /// The gated block applies its configured activation to the gate:
    /// `down(act(gate(x)) * up(x))`, `silu` by default.
    #[test]
    #[serial]
    fn test_gated_mlp_activation() {
        use crate::support::testing::{
            assert_tensors_close,
            cpu_device,
            seeded_tensor,
        };
        let device = cpu_device();
        let x = seeded_tensor::<3>(7, [2, 3, 6], Distribution::Default, &device);
        for (config, act) in [
            (
                BunsenGatedMlpConfig::new(6, 10),
                burn::tensor::activation::silu::<3> as fn(Tensor<3>) -> Tensor<3>,
            ),
            (
                BunsenGatedMlpConfig::new(6, 10).with_act(BunsenActivationConfig::GeluApproximate),
                burn::tensor::activation::gelu_approximate::<3>,
            ),
        ] {
            let mlp: BunsenGatedMlp = config.init(&device);
            let expected = mlp
                .down_proj
                .forward(act(mlp.gate_proj.forward(x.clone())) * mlp.up_proj.forward(x.clone()));
            assert_tensors_close(&mlp.forward(x.clone()), &expected, ROUNDING);
        }
    }

    /// The down projection's bias follows `bias` unless `down_bias` says
    /// otherwise.
    #[test]
    #[serial]
    fn test_gated_mlp_down_bias() {
        use crate::support::testing::cpu_device;
        let device = cpu_device();
        let config = BunsenGatedMlpConfig::new(6, 10).with_down_bias(Some(true));
        assert!(!config.bias);
        assert!(config.down_bias());
        let mlp: BunsenGatedMlp = config.init(&device);
        assert!(mlp.gate_proj.bias.is_none());
        assert!(mlp.up_proj.bias.is_none());
        assert!(mlp.down_proj.bias.is_some());
        // With no gate bias, a zero input is the down projection's bias.
        let y = mlp.forward(Tensor::zeros([1, 2, 6], &device));
        let bias = mlp.down_proj.bias.as_ref().unwrap().val();
        assert_tensors_close(
            &y,
            &bias.unsqueeze_dims::<3>(&[0, 0]).repeat_dim(1, 2),
            Tolerance::default(),
        );

        let config = BunsenGatedMlpConfig::new(6, 10)
            .with_bias(true)
            .with_down_bias(Some(false));
        let mlp: BunsenGatedMlp = config.init(&device);
        assert!(mlp.gate_proj.bias.is_some());
        assert!(mlp.down_proj.bias.is_none());
    }

    /// The forward runs over the last axis of any rank.
    #[test]
    #[serial]
    fn test_any_rank() {
        use crate::support::testing::cpu_device;
        let mlp: BunsenGatedMlp = BunsenGatedMlpConfig::new(4, 6).init(&cpu_device());
        assert_eq!(
            mlp.forward(Tensor::<2>::zeros([5, 4], &cpu_device()))
                .dims(),
            [5, 4]
        );
        assert_eq!(
            mlp.forward(Tensor::<4>::zeros([2, 3, 5, 4], &cpu_device()))
                .dims(),
            [2, 3, 5, 4]
        );
    }

    /// The dtypes are its projections': an f32 block prefers f32 and returns
    /// f32 for a bf16 input.
    #[test]
    #[serial]
    fn test_dtypes() {
        use crate::support::testing::cpu_device;
        let mlp: BunsenGatedMlp = BunsenGatedMlpConfig::new(4, 6).init(&cpu_device());
        assert_eq!(mlp.preferred_dtype(), FloatDType::F32);
        assert_eq!(mlp.result_dtype(FloatDType::BF16), FloatDType::F32);
    }
}
