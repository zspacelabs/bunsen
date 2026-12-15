//! `SpatialSelfAttention`: multi-head self-attention over a map's positions.

use burn::{
    config::Config,
    module::Module,
    nn::BatchNormConfig,
    prelude::Tensor,
    tensor::{
        Device,
        activation::softmax,
    },
};
// `std` has these float methods inherently; `core` has them through `Float`.
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float;

use crate::{
    blocks::conv::{
        ConvBlock2d,
        ConvBlock2dConfig,
        ConvBlock2dMeta,
    },
    burner::module::ModuleInit,
    contracts::unpack_shape_contract,
    errors::{
        BunsenResult,
        ConstraintError,
        ResultContext,
    },
};

/// [`SpatialSelfAttention`] Meta: its width and head geometry.
///
/// Implemented by [`SpatialSelfAttentionConfig`] and
/// [`SpatialSelfAttention`].
pub trait SpatialSelfAttentionMeta {
    /// The map's channels: the attention's input and output width.
    fn channels(&self) -> usize;

    /// The heads.
    fn heads(&self) -> usize;

    /// Each head's value width: `channels / heads`.
    fn head_dim(&self) -> usize {
        self.channels() / self.heads()
    }

    /// Each head's query and key width.
    fn key_dim(&self) -> usize;

    /// The fused projection's width: per head, a query and a key of
    /// [`key_dim`](Self::key_dim) and a value of [`head_dim`](Self::head_dim).
    fn qkv_channels(&self) -> usize {
        self.heads() * (2 * self.key_dim() + self.head_dim())
    }
}

/// [`SpatialSelfAttention`] Config.
#[derive(Config, Debug)]
pub struct SpatialSelfAttentionConfig {
    /// The map's channels.
    pub channels: usize,

    /// The heads; they divide `channels`.
    pub heads: usize,

    /// Each head's query and key width over its value width: the key width
    /// is `floor(head_dim · key_ratio)`, at least 1.
    #[config(default = 0.5)]
    pub key_ratio: f64,

    /// The batch norms' epsilon.
    #[config(default = 1e-5)]
    pub norm_eps: f64,
}

impl SpatialSelfAttentionMeta for SpatialSelfAttentionConfig {
    fn channels(&self) -> usize {
        self.channels
    }

    fn heads(&self) -> usize {
        self.heads
    }

    fn key_dim(&self) -> usize {
        (self.head_dim() as f64 * self.key_ratio) as usize
    }
}

impl SpatialSelfAttentionConfig {
    /// Checks the geometry: channels, heads that divide them, and a key
    /// width of at least 1.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause naming the field.
    pub fn try_validate(&self) -> BunsenResult<()> {
        const OWNER: &str = "SpatialSelfAttentionConfig";
        if self.channels == 0 {
            return Err(ConstraintError::zero_or_empty(OWNER, "channels").into());
        }
        if self.heads == 0 || !self.channels.is_multiple_of(self.heads) {
            return Err(ConstraintError::custom(
                OWNER,
                "heads",
                format!(
                    "{} heads do not divide {} channels",
                    self.heads, self.channels
                ),
            )
            .into());
        }
        // A non-positive or NaN ratio truncates to a key width of 0 too.
        if self.key_dim() == 0 {
            return Err(ConstraintError::custom(
                OWNER,
                "key_ratio",
                format!(
                    "a key ratio of {} gives no key width on {}-wide heads",
                    self.key_ratio,
                    self.head_dim()
                ),
            )
            .into());
        }
        Ok(())
    }

    /// A conv block over `channels` to `out`: a bias-free `kernel x kernel`
    /// conv in `groups`, padded to keep the size, and a batch norm; no
    /// activation.
    fn conv(
        &self,
        [channels, out]: [usize; 2],
        kernel: usize,
        groups: usize,
    ) -> ConvBlock2dConfig {
        let mut block = ConvBlock2dConfig::padded([channels, out], kernel, 1)
            .with_norm(Some(
                BatchNormConfig::new(0).with_epsilon(self.norm_eps).into(),
            ))
            .match_norm_features();
        block.conv = block.conv.with_groups(groups);
        block
    }
}

impl ModuleInit<SpatialSelfAttention> for SpatialSelfAttentionConfig {
    /// Builds the projections and the positional branch.
    ///
    /// # Errors
    ///
    /// As [`try_validate`](SpatialSelfAttentionConfig::try_validate), and as
    /// the conv blocks' `try_init`.
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<SpatialSelfAttention> {
        self.try_validate()?;
        let c = self.channels;
        Ok(SpatialSelfAttention {
            qkv: self
                .conv([c, self.qkv_channels()], 1, 1)
                .try_init(device)
                .context("qkv")?,
            positional: self
                .conv([c, c], 3, c)
                .try_init(device)
                .context("positional")?,
            projection: self
                .conv([c, c], 1, 1)
                .try_init(device)
                .context("projection")?,
            heads: self.heads,
            key_dim: self.key_dim(),
        })
    }
}

/// Multi-head self-attention over a map's `height · width` positions, with
/// a convolutional positional branch.
///
/// For an input `x` of `[batch, channels, height, width]` and `N = height ·
/// width` positions:
///
/// 1. One `1x1` conv block (`qkv`: a batch norm, no activation) projects `x` to
///    [`qkv_channels`](SpatialSelfAttentionMeta::qkv_channels), laid out head
///    by head, each head's slice a query and a key of
///    [`key_dim`](SpatialSelfAttentionMeta::key_dim) and a value of
///    [`head_dim`](SpatialSelfAttentionMeta::head_dim) over the `N` positions.
/// 2. Per head, the scores are `qᵀ k / sqrt(key_dim)`, softmaxed over the key
///    positions; the attended values are `v · scoresᵀ`. The heads stack
///    head-major back into a `channels`-wide map.
/// 3. The values, as that map, go through a depthwise `3x3` conv block
///    (`positional`, a batch norm, no activation), added to the attended
///    values.
/// 4. A `1x1` conv block (`projection`, a batch norm, no activation).
///
/// Its output is the input's shape. Built by [`SpatialSelfAttentionConfig`].
///
/// ## Discussion
///
/// The query and key are narrower than the value (a key ratio of one half),
/// and every projection is normed: unlike a token attention's linear
/// projections of one width. This is the attention of `YOLO11`'s and
/// `YOLO26`'s classifiers and detectors (`Attention` in the `ultralytics`
/// package), where an attention layer is two residual steps on a map: this
/// attention, then a two-conv feed-forward.
#[derive(Module, Debug)]
pub struct SpatialSelfAttention {
    /// The fused query, key and value projection.
    pub qkv: ConvBlock2d,

    /// The depthwise conv over the values' map, added to the attended
    /// values.
    pub positional: ConvBlock2d,

    /// The output projection.
    pub projection: ConvBlock2d,

    /// The heads.
    #[module(skip)]
    pub heads: usize,

    /// Each head's query and key width.
    #[module(skip)]
    pub key_dim: usize,
}

impl SpatialSelfAttentionMeta for SpatialSelfAttention {
    fn channels(&self) -> usize {
        self.projection.out_channels()
    }

    fn heads(&self) -> usize {
        self.heads
    }

    fn key_dim(&self) -> usize {
        self.key_dim
    }
}

impl SpatialSelfAttention {
    /// Applies the attention.
    ///
    /// # Arguments
    ///
    /// - `input`: `[batch, channels, height, width]`.
    ///
    /// # Returns
    ///
    /// `[batch, channels, height, width]`.
    pub fn forward(
        &self,
        input: Tensor<4>,
    ) -> Tensor<4> {
        let [batch, height, width] = unpack_shape_contract!(
            ["batch", "channels", "height", "width"],
            &input.dims(),
            &["batch", "height", "width"],
            &[("channels", self.channels())]
        );
        let (heads, key_dim, head_dim) = (self.heads, self.key_dim, self.head_dim());
        let positions = height * width;

        // `[batch, heads, 2 · key_dim + head_dim, positions]`.
        let qkv =
            self.qkv
                .forward(input)
                .reshape([batch, heads, 2 * key_dim + head_dim, positions]);
        let q = qkv.clone().narrow(2, 0, key_dim);
        let k = qkv.clone().narrow(2, key_dim, key_dim);
        let v = qkv.narrow(2, 2 * key_dim, head_dim);

        // `[batch, heads, positions (queries), positions (keys)]`.
        let scores = q
            .swap_dims(2, 3)
            .matmul(k)
            .mul_scalar((key_dim as f64).powf(-0.5));
        let scores = softmax(scores, 3);
        // `[batch, heads, head_dim, positions]`.
        let attended = v.clone().matmul(scores.swap_dims(2, 3));

        let map = |t: Tensor<4>| t.reshape([batch, heads * head_dim, height, width]);
        let x = map(attended) + self.positional.forward(map(v));
        self.projection.forward(x)
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::Distribution;
    use serial_test::serial;

    use super::*;
    use crate::{
        errors::testing::ErrorMatcher,
        support::testing::{
            cpu_device,
            seeded_tensor,
        },
    };

    /// The head geometry: two heads of 64 at 128, keys half the value width,
    /// the fused projection's width; the output keeps the input's shape.
    #[test]
    #[serial]
    fn test_geometry() {
        let config = SpatialSelfAttentionConfig::new(128, 2);
        assert_eq!(
            (config.head_dim(), config.key_dim(), config.qkv_channels()),
            (64, 32, 256)
        );
        let device = cpu_device();
        let attn: SpatialSelfAttention = config.init(&device);
        assert_eq!(
            (attn.channels(), attn.heads(), attn.key_dim()),
            (128, 2, 32)
        );
        let x = seeded_tensor::<4>(1, [2, 128, 3, 5], Distribution::Default, &device);
        assert_eq!(attn.forward(x).dims(), [2, 128, 3, 5]);
    }

    /// A conv block is a bias-free `kernel x kernel` conv in its groups,
    /// padded `kernel / 2` on every side, and a batch norm at the config's
    /// epsilon sized to the conv's output; no activation.
    #[test]
    fn test_conv_block() {
        use burn::nn::{
            PaddingConfig2d,
            conv::Conv2dConfig,
        };

        use crate::support::testing::assert_config_eq;

        let config = SpatialSelfAttentionConfig::new(128, 2);
        for (kernel, groups) in [(1, 1), (3, 128)] {
            let pad = kernel / 2;
            assert_config_eq(
                &format!("kernel {kernel}, groups {groups}"),
                &config.conv([128, 128], kernel, groups),
                &ConvBlock2dConfig::new(
                    Conv2dConfig::new([128, 128], [kernel, kernel])
                        .with_groups(groups)
                        .with_padding(PaddingConfig2d::Explicit(pad, pad, pad, pad))
                        .with_bias(false),
                )
                .with_norm(Some(
                    BatchNormConfig::new(128)
                        .with_epsilon(config.norm_eps)
                        .into(),
                ))
                .with_act(None),
            );
        }
    }

    /// Heads that do not divide the channels, no channels, and a key ratio
    /// that leaves no key width are refused.
    #[test]
    fn test_refusals() {
        let illegal = |config: SpatialSelfAttentionConfig, field: &'static str| {
            ErrorMatcher::constraint()
                .constraint_on("SpatialSelfAttentionConfig", field)
                .assert_err(&config.try_validate());
        };
        illegal(SpatialSelfAttentionConfig::new(96, 5), "heads");
        illegal(SpatialSelfAttentionConfig::new(96, 0), "heads");
        illegal(SpatialSelfAttentionConfig::new(0, 1), "channels");
        illegal(
            SpatialSelfAttentionConfig::new(8, 4).with_key_ratio(0.25),
            "key_ratio",
        );
    }
}

/// Parity with the `ultralytics` package's attention and attention layer,
/// on the seeded toys
/// `validation/tools/agpl/gen_yolo_attention_toy_fixtures.py` writes.
#[cfg(all(test, feature = "store"))]
mod reference_tests {
    use alloc::vec;

    use burn::nn::conv::Conv2dConfig;
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::{
            activation::BunsenActivationConfig,
            maps::{
                MapResidual2dConfig,
                MapSeq2d,
                MapSeq2dConfig,
                MapStep2dConfig,
            },
        },
        burner::module::Rekey,
        support::testing::{
            ToyFixture,
            assert_io_close,
            guarded_performance_device,
            testdata,
        },
    };

    /// The package's conv-block names under `from` onto a conv block at
    /// `to`: `conv.` stays, `bn.` is its `norm.`.
    fn conv(
        rekey: Rekey,
        from: &str,
        to: &str,
    ) -> Rekey {
        rekey
            .rename(format!("{from}.conv."), format!("{to}.conv."))
            .rename(format!("{from}.bn."), format!("{to}.norm."))
    }

    /// The package's attention names onto a [`SpatialSelfAttention`] under
    /// `at`: `pe` is the positional branch, `proj` the projection.
    fn attention(
        rekey: Rekey,
        from: &str,
        at: &str,
    ) -> Rekey {
        let rekey = conv(rekey, &format!("{from}qkv"), &format!("{at}qkv"));
        let rekey = conv(rekey, &format!("{from}pe"), &format!("{at}positional"));
        conv(rekey, &format!("{from}proj"), &format!("{at}projection"))
    }

    /// The package's attention: 128 channels in 2 heads on a `5x6` map, its
    /// seeded weights loaded by name.
    #[test]
    #[serial]
    fn test_attention_is_the_references() {
        let (device, _memory) = guarded_performance_device();
        let mut fixture =
            ToyFixture::load(testdata!("yolo/toy_spatial_attention.safetensors"), &device);
        let mut attn: SpatialSelfAttention = SpatialSelfAttentionConfig::new(128, 2).init(&device);
        let loaded = attention(Rekey::keep_rest(), "", "")
            .apply_as(&mut attn, fixture.take_weights(), None)
            .expect("load the reference's weights");
        assert!(loaded.unused.is_empty(), "unused: {:?}", loaded.unused);
        let y = attn.forward(fixture.io("x"));
        assert_io_close("spatial attention", y, fixture.io::<4>("y"));
    }

    /// The package's attention layer is two residual steps on the map:
    /// `x + attention(x)`, then that plus a feed-forward of a `1x1` conv
    /// block to twice the width (`SiLU`) and one back (no activation),
    /// nothing after either sum.
    #[test]
    #[serial]
    fn test_attention_layer_is_two_residual_steps() {
        let (device, _memory) = guarded_performance_device();
        let mut fixture =
            ToyFixture::load(testdata!("yolo/toy_attention_layer.safetensors"), &device);
        let ffn = |[c, out]: [usize; 2], act: Option<BunsenActivationConfig>| {
            MapStep2dConfig::Conv(
                ConvBlock2dConfig::new(Conv2dConfig::new([c, out], [1, 1]).with_bias(false))
                    .with_norm(Some(BatchNormConfig::new(0).into()))
                    .with_act(act)
                    .match_norm_features(),
            )
        };
        let mut layer: MapSeq2d = MapSeq2dConfig::new(vec![
            MapStep2dConfig::Residual(MapResidual2dConfig::new(MapSeq2dConfig::new(vec![
                MapStep2dConfig::SpatialAttention(SpatialSelfAttentionConfig::new(128, 2)),
            ]))),
            MapStep2dConfig::Residual(MapResidual2dConfig::new(MapSeq2dConfig::new(vec![
                ffn([128, 256], Some(BunsenActivationConfig::Silu)),
                ffn([256, 128], None),
            ]))),
        ])
        .init(&device);
        let rekey = attention(Rekey::keep_rest(), "attn.", "steps.0.path.steps.0.");
        let rekey = conv(rekey, "ffn.0", "steps.1.path.steps.0");
        let rekey = conv(rekey, "ffn.1", "steps.1.path.steps.1");
        let loaded = rekey
            .apply_as(&mut layer, fixture.take_weights(), None)
            .expect("load the reference's weights");
        assert!(loaded.unused.is_empty(), "unused: {:?}", loaded.unused);
        let y = layer.forward(fixture.io("x"));
        assert_io_close("attention layer", y, fixture.io::<4>("y"));
    }
}
