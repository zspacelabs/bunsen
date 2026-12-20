//! Transformer feed-forwards: [`TransformerFeedForward`], a plain, gated or
//! sparse feed-forward chosen by config, the sublayer a layer holds; its
//! plain form a [`BunsenMlp`] (a transformer's usual one,
//! [`BunsenMlpConfig::expansion`]), its gated form a [`BunsenGatedMlp`].

use alloc::string::ToString;

use burn::{
    config::Config,
    module::Module,
    prelude::Tensor,
    tensor::Device,
};

use crate::{
    blocks::{
        mlp::{
            BunsenGatedMlp,
            BunsenGatedMlpConfig,
            BunsenGatedMlpMeta,
            BunsenMlp,
            BunsenMlpConfig,
            BunsenMlpMeta,
        },
        transformers::moe::sparse::{
            SparseMoe,
            SparseMoeConfig,
        },
    },
    burner::module::ModuleInit,
    errors::{
        BunsenResult,
        ConstraintError,
        Rule,
    },
};

/// Common meta for [`TransformerFeedForward`] and
/// [`TransformerFeedForwardConfig`].
pub trait TransformerFeedForwardMeta {
    /// The input and output width.
    fn d_model(&self) -> usize;
}

/// Config for [`TransformerFeedForward`]: which position-wise feed-forward, and
/// its config.
///
/// Implements [`TransformerFeedForwardMeta`].
#[derive(Config, Debug)]
pub enum TransformerFeedForwardConfig {
    /// [`BunsenMlp`]: expand, activate, project back, as wide out as in
    /// ([`BunsenMlpConfig::expansion`]).
    Mlp(BunsenMlpConfig),

    /// [`BunsenGatedMlp`]: the gated feed-forward (`SwiGLU`, `GeGLU`).
    Gated(BunsenGatedMlpConfig),

    /// [`SparseMoe`]: a sparse mixture of experts.
    Moe(SparseMoeConfig),
}

impl From<BunsenMlpConfig> for TransformerFeedForwardConfig {
    fn from(config: BunsenMlpConfig) -> Self {
        Self::Mlp(config)
    }
}

impl From<BunsenGatedMlpConfig> for TransformerFeedForwardConfig {
    fn from(config: BunsenGatedMlpConfig) -> Self {
        Self::Gated(config)
    }
}

impl From<SparseMoeConfig> for TransformerFeedForwardConfig {
    fn from(config: SparseMoeConfig) -> Self {
        Self::Moe(config)
    }
}

impl TransformerFeedForwardMeta for TransformerFeedForwardConfig {
    fn d_model(&self) -> usize {
        match self {
            Self::Mlp(c) => c.d_input(),
            Self::Gated(c) => BunsenGatedMlpMeta::d_model(c),
            Self::Moe(c) => c.d_model(),
        }
    }
}

impl ModuleInit<TransformerFeedForward> for TransformerFeedForwardConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<TransformerFeedForward> {
        Ok(match self {
            Self::Mlp(c) => {
                if c.d_output() != c.d_input() {
                    return Err(ConstraintError::new(
                        "TransformerFeedForwardConfig",
                        "Mlp",
                        Rule::Relation {
                            lhs: ("d_output".into(), c.d_output().to_string()),
                            op: "==",
                            rhs: ("d_input".into(), c.d_input().to_string()),
                        },
                    )
                    .into());
                }
                TransformerFeedForward::Mlp(c.try_init(device)?)
            }
            Self::Gated(c) => TransformerFeedForward::Gated(c.try_init(device)?),
            Self::Moe(c) => TransformerFeedForward::Moe(c.try_init(device)?),
        })
    }
}

/// A transformer layer's position-wise feed-forward, whichever its config
/// chose: the generic sublayer a layer holds, as
/// [`BunsenNormalization`](crate::blocks::norm::BunsenNormalization) is for a
/// norm. The variant is not part of its tensors' paths for the loaders bunsen
/// uses.
///
/// Built by [`TransformerFeedForwardConfig`].
/// Implements [`TransformerFeedForwardMeta`].
#[derive(Module, Debug)]
// One per layer: the variants' size gap costs nothing worth a box.
#[allow(clippy::large_enum_variant)]
pub enum TransformerFeedForward {
    /// [`BunsenMlp`].
    Mlp(BunsenMlp),

    /// [`BunsenGatedMlp`].
    Gated(BunsenGatedMlp),

    /// [`SparseMoe`].
    Moe(SparseMoe),
}

impl TransformerFeedForwardMeta for TransformerFeedForward {
    fn d_model(&self) -> usize {
        match self {
            Self::Mlp(m) => m.d_input(),
            Self::Gated(m) => BunsenGatedMlpMeta::d_model(m),
            Self::Moe(m) => m.d_model(),
        }
    }
}

impl TransformerFeedForward {
    /// The feed-forward, position by position.
    ///
    /// # Arguments
    /// * `x` - `[batch, seq_len, d_model]`.
    ///
    /// # Returns
    /// `[batch, seq_len, d_model]`.
    pub fn forward(
        &self,
        x: Tensor<3>,
    ) -> Tensor<3> {
        match self {
            Self::Mlp(m) => m.forward(x),
            Self::Gated(m) => m.forward(x),
            Self::Moe(m) => m.forward(x),
        }
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::Distribution;
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::activation::BunsenActivationConfig,
        contracts::assert_shape_contract,
        errors::testing::ErrorMatcher,
        support::testing::{
            ROUNDING,
            assert_tensors_close,
            cpu_device,
            expect_variant,
            guarded_performance_device,
            seeded_tensor,
        },
    };

    /// A mixture of experts is a feed-forward like the others: built from
    /// its variant, as wide as its router, and its forward the layer's own.
    #[test]
    #[serial]
    fn test_moe_variant() {
        use crate::blocks::transformers::moe::{
            experts::ExpertStackConfig,
            router::TopKRouterConfig,
        };
        let device = cpu_device();
        let config: TransformerFeedForwardConfig = SparseMoeConfig::new(
            TopKRouterConfig::new(8, 4, 2),
            ExpertStackConfig::new(4, 4, 6),
        )
        .with_latent(Some(4))
        .into();
        assert_eq!(config.d_model(), 8);
        let ff: TransformerFeedForward = config.init(&device);
        assert_eq!(ff.d_model(), 8);
        expect_variant!(let TransformerFeedForward::Moe(moe) = &ff, "a mixture of experts");
        let x = seeded_tensor::<3>(4, [2, 3, 8], Distribution::Default, &device);
        assert_eq!(
            ff.forward(x.clone()).into_data(),
            moe.forward(x).into_data()
        );
    }

    /// A transformer's plain feed-forward: `d_model * factor` hidden, as wide
    /// out as in, no bias.
    #[test]
    fn test_mlp_config() {
        let cfg = BunsenMlpConfig::expansion(3, 4);
        assert_eq!((cfg.d_input(), cfg.d_hidden(), cfg.d_output()), (3, 12, 3));
        assert!(!cfg.bias);
    }

    /// A transformer's plain feed-forward is as wide out as in: one that
    /// resizes is refused.
    #[test]
    #[serial]
    fn test_mlp_variant() {
        let device = cpu_device();
        let config: TransformerFeedForwardConfig = BunsenMlpConfig::expansion(4, 4).into();
        expect_variant!(
            let TransformerFeedForwardConfig::Mlp(structure) = &config,
            "a plain feed-forward",
        );
        assert_eq!(structure.d_hidden(), 16);
        let ff: TransformerFeedForward = config.init(&device);
        assert_eq!(ff.d_model(), 4);
        let resize: TransformerFeedForwardConfig = BunsenMlpConfig::new(4, 8, 2).into();
        ErrorMatcher::constraint()
            .message_contains("d_output (2) must be == d_input (4)")
            .assert_err(&ModuleInit::<TransformerFeedForward>::try_init(
                &resize, &device,
            ));
    }

    /// For each activation and expansion factor, the forward is
    /// `linear2(act(linear1(x)))` through the configured chain (the activation,
    /// then a square), widening to `ef * d_model` and back.
    #[test]
    #[serial]
    fn test_mlp() {
        let (device, _memory) = guarded_performance_device();

        for activation in [BunsenActivationConfig::Relu, BunsenActivationConfig::Gelu] {
            for ef in [4, 3] {
                let b = 2;
                let t = 3;
                let d_model = 10;

                let cfg = BunsenMlpConfig::expansion(d_model, ef).with_act(
                    BunsenActivationConfig::Chain(vec![
                        activation.clone(),
                        BunsenActivationConfig::Pow(2.0),
                    ]),
                );

                let mlp: BunsenMlp = cfg.init(&device);

                assert_eq!(mlp.d_input(), d_model);

                let input: Tensor<3> =
                    seeded_tensor(101, [b, t, d_model], Distribution::Default, &device);
                let output = mlp.forward(input.clone());

                let x = input;
                assert_shape_contract!(
                    ["batch", "time", "embed"],
                    &x.dims(),
                    &[("batch", b), ("time", t), ("embed", d_model)]
                );

                let x = mlp.linear1.forward(x);
                assert_shape_contract!(
                    ["batch", "time", "hidden"],
                    &x.dims(),
                    &[("batch", b), ("time", t), ("hidden", ef * d_model)]
                );

                let x = activation.init(&device).forward(x);
                assert_shape_contract!(
                    ["batch", "time", "hidden"],
                    &x.dims(),
                    &[("batch", b), ("time", t), ("hidden", ef * d_model)]
                );

                let x = x.clone() * x;
                let x = mlp.linear2.forward(x);
                assert_shape_contract!(
                    ["batch", "time", "embed"],
                    &x.dims(),
                    &[("batch", b), ("time", t), ("embed", d_model)]
                );

                assert_tensors_close(&output, &x, ROUNDING);
            }
        }
    }
}
