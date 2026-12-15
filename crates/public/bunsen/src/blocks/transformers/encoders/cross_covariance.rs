//! # Cross-covariance layers
//!
//! A [`CrossCovarianceStack`] is a stack of [`CrossCovarianceBlock`]s over a
//! grid of tokens. Each block is three pre-norm residual sublayers, each
//! layer-scaled:
//!
//! 1. a [`CrossCovarianceAttention`], which mixes each head's channels over
//!    every token;
//! 2. a [`LocalPatchInteraction`], which mixes each token with its `3x3`
//!    neighbours on the grid (depthwise conv, activation, batch norm, depthwise
//!    conv);
//! 3. a feed-forward.
//!
//! The attention never mixes the tokens with each other; the local patch
//! interaction does, over the grid, which the stack's forward takes.
//!
//! The stack has no final norm: a vision encoder's class-attention tail
//! normalizes after it.
//!
//! ## Discussion
//!
//! This is `XCiT`'s `XCABlock` and its `blocks`
//! ([El-Nouby et al. 2021][ref:elnouby2021xcit]). timm runs the
//! sublayers in the order attention, local, feed-forward, with the layer
//! scales `gamma1`, `gamma3`, `gamma2`.
//!
//! [ref:elnouby2021xcit]: https://arxiv.org/abs/2106.09681

use alloc::{
    string::ToString,
    vec::Vec,
};

use burn::{
    config::Config,
    module::Module,
    nn::{
        BatchNormConfig,
        PaddingConfig2d,
        conv::{
            Conv2d,
            Conv2dConfig,
        },
    },
    prelude::Tensor,
    tensor::Device,
};

use crate::{
    blocks::{
        activation::{
            BunsenActivation,
            BunsenActivationConfig,
        },
        norm::{
            BunsenNormalization,
            BunsenNormalizationConfig,
        },
        transformers::{
            attention::cross_covariance::{
                CrossCovarianceAttention,
                CrossCovarianceAttentionConfig,
            },
            mlp::{
                TransformerFeedForward,
                TransformerFeedForwardConfig,
                TransformerFeedForwardMeta,
            },
            sublayer::{
                ResidualSublayer,
                ResidualSublayerConfig,
            },
        },
    },
    burner::module::ModuleInit,
    contracts::unpack_shape_contract,
    errors::{
        BunsenResult,
        ConstraintError,
        ResultContext,
        Rule,
    },
};

/// [`LocalPatchInteraction`]'s config: the width, the kernel, the
/// activation and the norm between the two convs.
#[derive(Config, Debug)]
pub struct LocalPatchInteractionConfig {
    /// The token width; each conv is depthwise over it.
    pub d_model: usize,

    /// The convs' square kernel; odd, so the grid keeps its size.
    #[config(default = 3)]
    pub kernel_size: usize,

    /// The activation after the first conv.
    #[config(default = "BunsenActivationConfig::Gelu")]
    pub act: BunsenActivationConfig,

    /// The norm after the activation, sized to `d_model` at init.
    #[config(default = "BunsenNormalizationConfig::Batch(BatchNormConfig::new(0))")]
    pub norm: BunsenNormalizationConfig,
}

impl ModuleInit<LocalPatchInteraction> for LocalPatchInteractionConfig {
    /// Builds the convs, the activation and the norm.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for a zero width
    /// or an even kernel; as the activation's and the norm's `try_init`.
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<LocalPatchInteraction> {
        let (d, k) = (self.d_model, self.kernel_size);
        if d == 0 {
            return Err(
                ConstraintError::zero_or_empty("LocalPatchInteractionConfig", "d_model").into(),
            );
        }
        if k.is_multiple_of(2) {
            return Err(ConstraintError::custom(
                "LocalPatchInteractionConfig",
                "kernel_size",
                alloc::format!("a kernel of {k} is even: the grid would not keep its size"),
            )
            .into());
        }
        let pad = k / 2;
        let conv = || {
            Conv2dConfig::new([d, d], [k, k])
                .with_groups(d)
                .with_padding(PaddingConfig2d::Explicit(pad, pad, pad, pad))
                .init(device)
        };
        Ok(LocalPatchInteraction {
            conv1: conv(),
            act: self.act.try_init(device)?,
            norm: self.norm.clone().with_num_features(d).try_init(device)?,
            conv2: conv(),
        })
    }
}

/// The local patch interaction: a depthwise conv over the token grid, the
/// activation, the norm, a second depthwise conv. Built by
/// [`LocalPatchInteractionConfig`].
///
/// ## Discussion
///
/// This is timm's `LPI`; it names the [`norm`](Self::norm) `bn`.
#[derive(Module, Debug)]
pub struct LocalPatchInteraction {
    /// The first depthwise conv.
    pub conv1: Conv2d,

    /// The activation.
    pub act: BunsenActivation,

    /// The norm.
    pub norm: BunsenNormalization,

    /// The second depthwise conv.
    pub conv2: Conv2d,
}

impl LocalPatchInteraction {
    /// The interaction over `tokens`, laid out on `grid`.
    ///
    /// # Arguments
    ///
    /// - `tokens`: `[batch, grid_h * grid_w, d_model]`, row by row.
    /// - `grid`: `[grid_h, grid_w]`.
    ///
    /// # Returns
    ///
    /// `[batch, grid_h * grid_w, d_model]`.
    pub fn forward(
        &self,
        tokens: Tensor<3>,
        grid: [usize; 2],
    ) -> Tensor<3> {
        let [gh, gw] = grid;
        let [b, d] = unpack_shape_contract!(
            ["batch", "grid_h" * "grid_w", "d_model"],
            &tokens.dims(),
            &["batch", "d_model"],
            &[("grid_h", gh), ("grid_w", gw)]
        );
        let x = tokens.swap_dims(1, 2).reshape([b, d, gh, gw]);
        let x = self.conv1.forward(x);
        let x = self.norm.forward(self.act.forward(x));
        self.conv2
            .forward(x)
            .reshape([b, d, gh * gw])
            .swap_dims(1, 2)
    }
}

/// [`CrossCovarianceBlock`]'s config.
///
/// ## Discussion
///
/// timm names the layer scales `gamma1`, `gamma3`, `gamma2`.
#[derive(Config, Debug)]
pub struct CrossCovarianceBlockConfig {
    /// The attention over channels.
    pub attn: CrossCovarianceAttentionConfig,

    /// The local patch interaction.
    pub local: LocalPatchInteractionConfig,

    /// The feed-forward.
    pub mlp: TransformerFeedForwardConfig,

    /// The three sublayers' pre-norms, sized to the width at init.
    pub norm: BunsenNormalizationConfig,

    /// Whether each residual has a per-channel layer scale.
    #[config(default = true)]
    pub layer_scale: bool,
}

impl CrossCovarianceBlockConfig {
    /// The token width: the attention's.
    pub fn d_model(&self) -> usize {
        self.attn.d_model
    }
}

impl ModuleInit<CrossCovarianceBlock> for CrossCovarianceBlockConfig {
    /// Builds the block.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for a local
    /// interaction or feed-forward of another width than the attention's; as
    /// each part's `try_init`.
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<CrossCovarianceBlock> {
        let d = self.d_model();
        for (part, width) in [("local", self.local.d_model), ("mlp", self.mlp.d_model())] {
            if width != d {
                return Err(ConstraintError::new(
                    "CrossCovarianceBlockConfig",
                    part,
                    Rule::Relation {
                        lhs: (alloc::format!("{part}.d_model"), width.to_string()),
                        op: "==",
                        rhs: ("attn.d_model".into(), d.to_string()),
                    },
                )
                .into());
            }
        }
        let sublayer = ResidualSublayerConfig::pre_norm(Some(self.norm.clone()))
            .with_layer_scale(self.layer_scale);
        Ok(CrossCovarianceBlock {
            attn: sublayer.try_init(self.attn.try_init(device)?, d, device)?,
            local: sublayer.try_init(self.local.try_init(device)?, d, device)?,
            mlp: sublayer.try_init(self.mlp.try_init(device)?, d, device)?,
        })
    }
}

/// A cross-covariance block: the attention over channels, the local patch
/// interaction, the feed-forward, each a pre-norm, layer-scaled residual.
/// Built by [`CrossCovarianceBlockConfig`].
///
/// ## Discussion
///
/// This is timm's `XCABlock`. Its sublayers are timm's `norm1`, `attn`,
/// `gamma1` ([`attn`](Self::attn)); `norm3`, `local_mp`, `gamma3`
/// ([`local`](Self::local)); and `norm2`, `mlp`, `gamma2`
/// ([`mlp`](Self::mlp)).
#[derive(Module, Debug)]
pub struct CrossCovarianceBlock {
    /// The attention.
    pub attn: ResidualSublayer<CrossCovarianceAttention>,

    /// The local patch interaction.
    pub local: ResidualSublayer<LocalPatchInteraction>,

    /// The feed-forward.
    pub mlp: ResidualSublayer<TransformerFeedForward>,
}

impl CrossCovarianceBlock {
    /// The block over `tokens`, laid out on `grid`.
    ///
    /// # Arguments
    ///
    /// - `tokens`: `[batch, grid_h * grid_w, d_model]`, row by row.
    /// - `grid`: `[grid_h, grid_w]`.
    ///
    /// # Returns
    ///
    /// `[batch, grid_h * grid_w, d_model]`.
    pub fn forward(
        &self,
        tokens: Tensor<3>,
        grid: [usize; 2],
    ) -> Tensor<3> {
        let x = self
            .attn
            .residual_update_with(tokens, |attn, x| attn.forward(x));
        let x = self
            .local
            .residual_update_with(x, |local, x| local.forward(x, grid));
        self.mlp.residual_update_with(x, |mlp, x| mlp.forward(x))
    }
}

/// [`CrossCovarianceStack`]'s config: its blocks.
#[derive(Config, Debug)]
pub struct CrossCovarianceStackConfig {
    /// The blocks, in order.
    pub layers: Vec<CrossCovarianceBlockConfig>,
}

impl CrossCovarianceStackConfig {
    /// A stack of `n_layers` copies of `layer`.
    pub fn uniform(
        n_layers: usize,
        layer: CrossCovarianceBlockConfig,
    ) -> Self {
        Self::new(alloc::vec![layer; n_layers])
    }

    /// The token width: the first block's.
    ///
    /// # Panics
    ///
    /// For a stack of no blocks.
    pub fn d_model(&self) -> usize {
        self.layers[0].d_model()
    }

    /// The blocks.
    pub fn n_layers(&self) -> usize {
        self.layers.len()
    }
}

impl ModuleInit<CrossCovarianceStack> for CrossCovarianceStackConfig {
    /// Builds the blocks.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for no blocks, or
    /// blocks of different widths; as each block's `try_init`.
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<CrossCovarianceStack> {
        if self.layers.is_empty() {
            return Err(
                ConstraintError::zero_or_empty("CrossCovarianceStackConfig", "layers").into(),
            );
        }
        let d = self.d_model();
        if let Some((i, layer)) = self
            .layers
            .iter()
            .enumerate()
            .find(|(_, l)| l.d_model() != d)
        {
            return Err(ConstraintError::new(
                "CrossCovarianceStackConfig",
                "layers",
                Rule::Relation {
                    lhs: (
                        alloc::format!("layers[{i}].d_model"),
                        layer.d_model().to_string(),
                    ),
                    op: "==",
                    rhs: ("layers[0].d_model".into(), d.to_string()),
                },
            )
            .into());
        }
        Ok(CrossCovarianceStack {
            layers: self
                .layers
                .iter()
                .enumerate()
                .map(|(i, l)| {
                    l.try_init(device)
                        .with_context(|| alloc::format!("cross-covariance block {i}"))
                })
                .collect::<BunsenResult<_>>()?,
        })
    }
}

/// A stack of [`CrossCovarianceBlock`]s over a token grid. Built by
/// [`CrossCovarianceStackConfig`].
///
/// ## Discussion
///
/// This is timm's `XCiT` `blocks`.
#[derive(Module, Debug)]
pub struct CrossCovarianceStack {
    /// The blocks, in order.
    pub layers: Vec<CrossCovarianceBlock>,
}

impl CrossCovarianceStack {
    /// The token width.
    pub fn d_model(&self) -> usize {
        self.layers[0].attn.branch.c_q.weight.dims()[0]
    }

    /// The blocks.
    pub fn n_layers(&self) -> usize {
        self.layers.len()
    }

    /// The blocks over `tokens`, laid out on `grid`.
    ///
    /// # Arguments
    ///
    /// - `tokens`: `[batch, grid_h * grid_w, d_model]`, row by row.
    /// - `grid`: `[grid_h, grid_w]`.
    ///
    /// # Returns
    ///
    /// `[batch, grid_h * grid_w, d_model]`.
    pub fn forward(
        &self,
        tokens: Tensor<3>,
        grid: [usize; 2],
    ) -> Tensor<3> {
        self.layers
            .iter()
            .fold(tokens, |x, layer| layer.forward(x, grid))
    }

    /// The blocks over `tokens`, with each block's output.
    ///
    /// # Arguments
    ///
    /// - `tokens`: `[batch, grid_h * grid_w, d_model]`, row by row.
    /// - `grid`: `[grid_h, grid_w]`.
    ///
    /// # Returns
    ///
    /// The last block's output, and every block's, in order; each
    /// `[batch, grid_h * grid_w, d_model]`.
    pub fn forward_layers(
        &self,
        tokens: Tensor<3>,
        grid: [usize; 2],
    ) -> (Tensor<3>, Vec<Tensor<3>>) {
        let mut states = Vec::with_capacity(self.layers.len());
        let x = self.layers.iter().fold(tokens, |x, layer| {
            let y = layer.forward(x, grid);
            states.push(y.clone());
            y
        });
        (x, states)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        blocks::{
            mlp::BunsenMlpConfig,
            norm::BunsenLayerNormConfig,
        },
        errors::testing::ErrorMatcher,
        support::testing::cpu_device,
    };

    /// The fixtures' block: 16 wide in 4 heads, biased, torch's default
    /// `LayerNorm`, a GELU MLP four times as wide.
    fn block(d: usize) -> CrossCovarianceBlockConfig {
        CrossCovarianceBlockConfig::new(
            CrossCovarianceAttentionConfig::new(d, 4),
            LocalPatchInteractionConfig::new(d),
            BunsenMlpConfig::expansion(d, 4)
                .with_act(BunsenActivationConfig::Gelu)
                .with_bias(true)
                .into(),
            BunsenLayerNormConfig::new(0).with_epsilon(1e-5).into(),
        )
    }

    /// A zero width, an even kernel, parts of other widths than the
    /// attention's, no blocks, and blocks of different widths are `Constraint`;
    /// the stack keeps its input's shape.
    #[test]
    fn test_cross_covariance_refusals() {
        let device = cpu_device();
        for (config, field) in [
            (LocalPatchInteractionConfig::new(0), "d_model"),
            (
                LocalPatchInteractionConfig::new(16).with_kernel_size(4),
                "kernel_size",
            ),
        ] {
            ErrorMatcher::constraint()
                .message_contains(field)
                .assert_err(&config.try_init(&device));
        }
        let mut narrow_local = block(16);
        narrow_local.local = LocalPatchInteractionConfig::new(8);
        let mut narrow_mlp = block(16);
        narrow_mlp.mlp = block(8).mlp;
        for (config, field) in [(narrow_local, "local"), (narrow_mlp, "mlp")] {
            ErrorMatcher::constraint()
                .message_contains(field)
                .assert_err(&config.try_init(&device));
        }
        for config in [
            CrossCovarianceStackConfig::new(alloc::vec![]),
            CrossCovarianceStackConfig::new(alloc::vec![block(16), block(8)]),
        ] {
            ErrorMatcher::constraint()
                .message_contains("layers")
                .assert_err(&config.try_init(&device));
        }
        let stack = CrossCovarianceStackConfig::uniform(2, block(16)).init(&device);
        assert_eq!((stack.d_model(), stack.n_layers()), (16, 2));
        let tokens = Tensor::<3>::ones([2, 12, 16], &device);
        assert_eq!(stack.forward(tokens, [3, 4]).dims(), [2, 12, 16]);
    }

    /// Two blocks are timm's `XCABlock`s, block by block, over a grid that
    /// is not square.
    #[cfg(feature = "store")]
    #[test]
    fn test_cross_covariance_blocks_are_timms() {
        use burn::module::{
            Param,
            RunningState,
        };

        use crate::support::testing::{
            ToyFixture,
            assert_io_close,
            testdata,
            torch_linear,
        };

        let device = cpu_device();
        let fixture = ToyFixture::load_io(testdata!("xcit/blocks.safetensors"), &device);
        let mut stack = CrossCovarianceStackConfig::uniform(2, block(16)).init(&device);
        for (i, layer) in stack.layers.iter_mut().enumerate() {
            let t1 = |k: &str| fixture.io::<1>(&format!("blocks.{i}.{k}"));
            let t2 = |k: &str| fixture.io::<2>(&format!("blocks.{i}.{k}"));
            let linear =
                |k: &str| torch_linear(t2(&format!("{k}.weight")), Some(t1(&format!("{k}.bias"))));
            let layer_norm = |norm: &mut Option<BunsenNormalization>, k: &str| {
                let Some(BunsenNormalization::Layer(norm)) = norm else {
                    panic!("a layer norm");
                };
                norm.gamma = Param::from_tensor(t1(&format!("{k}.weight")));
                norm.beta = Some(Param::from_tensor(t1(&format!("{k}.bias"))));
            };
            layer_norm(&mut layer.attn.pre, "norm1");
            layer_norm(&mut layer.local.pre, "norm3");
            layer_norm(&mut layer.mlp.pre, "norm2");
            for (scale, k) in [
                (&mut layer.attn.scale, "gamma1"),
                (&mut layer.local.scale, "gamma3"),
                (&mut layer.mlp.scale, "gamma2"),
            ] {
                *scale = Some(Param::from_tensor(t1(k)));
            }

            let attn = &mut layer.attn.branch;
            let (qkv_w, qkv_b) = (t2("attn.qkv.weight"), t1("attn.qkv.bias"));
            let part = |j: usize| {
                torch_linear(
                    qkv_w.clone().narrow(0, 16 * j, 16),
                    Some(qkv_b.clone().narrow(0, 16 * j, 16)),
                )
            };
            (attn.c_q, attn.c_k, attn.c_v) = (part(0), part(1), part(2));
            attn.c_proj = linear("attn.proj");
            attn.temperature =
                Param::from_tensor(fixture.io(&format!("blocks.{i}.attn.temperature")));

            let local = &mut layer.local.branch;
            for (conv, k) in [(&mut local.conv1, "conv1"), (&mut local.conv2, "conv2")] {
                conv.weight =
                    Param::from_tensor(fixture.io(&format!("blocks.{i}.local_mp.{k}.weight")));
                conv.bias = Some(Param::from_tensor(t1(&format!("local_mp.{k}.bias"))));
            }
            let BunsenNormalization::Batch(bn) = &mut local.norm else {
                panic!("a batch norm");
            };
            bn.gamma = Param::from_tensor(t1("local_mp.bn.weight"));
            bn.beta = Param::from_tensor(t1("local_mp.bn.bias"));
            bn.running_mean = RunningState::new(t1("local_mp.bn.running_mean"));
            bn.running_var = RunningState::new(t1("local_mp.bn.running_var"));

            let TransformerFeedForward::Mlp(mlp) = &mut layer.mlp.branch else {
                panic!("a plain MLP");
            };
            mlp.linear1 = linear("mlp.fc1");
            mlp.linear2 = linear("mlp.fc2");
        }

        let x: Tensor<3> = fixture.io("x");
        let (y, states) = stack.forward_layers(x.clone(), [3, 4]);
        for (i, state) in states.into_iter().enumerate() {
            assert_io_close(
                &format!("block {i}"),
                state,
                fixture.io::<3>(&format!("y{i}")),
            );
        }
        assert_io_close("the stack", y, fixture.io::<3>("y1"));
        assert_io_close("forward", stack.forward(x, [3, 4]), fixture.io::<3>("y1"));
    }
}
