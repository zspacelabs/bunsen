//! # Patch embedding layers.
use burn::{
    config::Config,
    module::Module,
    nn::conv::{
        Conv2d,
        Conv2dConfig,
    },
    prelude::Tensor,
    tensor::Device,
};

use crate::{
    blocks::norm::{
        BunsenNormalization,
        BunsenNormalizationConfig,
    },
    burner::module::ModuleInit,
    errors::{
        BunsenResult,
        ConstraintError,
        Rule,
    },
    ops::conv::patch_conv2d,
};

/// Common introspection interface for `PatchEmbed` module.
pub trait PatchEmbedMeta {
    /// Input resolution (height, width).
    fn input_resolution(&self) -> [usize; 2];

    /// Input height.
    fn input_height(&self) -> usize {
        self.input_resolution()[0]
    }

    /// Input width.
    fn input_width(&self) -> usize {
        self.input_resolution()[1]
    }

    /// Input feature dimension size.
    fn d_input(&self) -> usize;

    /// The size of each patch.
    fn patch_size(&self) -> usize;

    /// Image resolution, measured in patches.
    fn patches_resolution(&self) -> [usize; 2] {
        [self.patches_height(), self.patches_width()]
    }

    /// Height of the image, measured in patches.
    fn patches_height(&self) -> usize {
        self.input_height() / self.patch_size()
    }

    /// Width of the image, measured in patches.
    fn patches_width(&self) -> usize {
        self.input_width() / self.patch_size()
    }

    /// Total number of patches.
    fn num_patches(&self) -> usize {
        self.patches_height() * self.patches_width()
    }

    /// Output feature dimension size.
    fn d_output(&self) -> usize;

    /// Whether each patch token is normalized.
    fn enable_patch_norm(&self) -> bool;
}

/// Configuration for [`PatchEmbed`].
///
/// ## Discussion
///
/// - `norm`: a Swin's patch norm is a `LayerNorm`; a `ViT`'s patch embedding
///   has none.
/// - `bias`: timm's `PatchEmbed` has one; CLIP's `ViT` is pre-norm, and its
///   projection has no bias.
/// - `allow_remainder`: a `ViT` built by timm allows a remainder, the conv
///   dropping the pixels past the last whole patch as timm's `PatchEmbed` does;
///   a Swin refuses one.
#[derive(Config, Debug)]
pub struct PatchEmbedConfig {
    /// Input resolution (height, width).
    input_resolution: [usize; 2],

    /// Patch size.
    patch_size: usize,

    /// Input feature dimension size.
    d_input: usize,

    /// Output feature dimension size.
    d_output: usize,

    /// The norm of each patch token, sized to `d_output` at init; `None` for
    /// none.
    #[config(default = "None")]
    norm: Option<BunsenNormalizationConfig>,

    /// Whether the projection has a bias: as a rule it has one, except under
    /// a pre-norm vision transformer, which normalises the tokens before the
    /// first block.
    #[config(default = true)]
    bias: bool,

    /// Whether a side may be other than a whole number of patches, the conv
    /// dropping the pixels past the last whole patch; `false`, such a
    /// geometry is refused.
    #[config(default = false)]
    allow_remainder: bool,
}

impl PatchEmbedMeta for PatchEmbedConfig {
    fn input_resolution(&self) -> [usize; 2] {
        self.input_resolution
    }

    fn patch_size(&self) -> usize {
        self.patch_size
    }

    fn d_input(&self) -> usize {
        self.d_input
    }

    fn d_output(&self) -> usize {
        self.d_output
    }

    fn enable_patch_norm(&self) -> bool {
        self.norm.is_some()
    }
}

impl PatchEmbedConfig {
    /// Checks the geometry: a nonzero patch size that divides both sides of
    /// the input, or fits in both under `allow_remainder`.
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) when it doesn't.
    pub fn try_validate(&self) -> BunsenResult<()> {
        let [h, w] = self.input_resolution;
        let p = self.patch_size;
        if p == 0 {
            return Err(ConstraintError::zero_or_empty("PatchEmbedConfig", "patch_size").into());
        }
        if self.allow_remainder && (h < p || w < p) {
            return Err(ConstraintError::custom(
                "PatchEmbedConfig",
                "input_resolution",
                format!("{h}x{w} images don't hold a {p}x{p} patch"),
            )
            .into());
        }
        if !self.allow_remainder && !(h.is_multiple_of(p) && w.is_multiple_of(p)) {
            return Err(ConstraintError::new(
                "PatchEmbedConfig",
                "input_resolution",
                Rule::NotMultiple {
                    value: if h.is_multiple_of(p) { w } else { h },
                    of: format!("patch_size ({p})"),
                },
            )
            .into());
        }
        Ok(())
    }
}

impl ModuleInit<PatchEmbed> for PatchEmbedConfig {
    /// The patch embedding.
    ///
    /// # Errors
    ///
    /// As [`try_validate`](PatchEmbedConfig::try_validate), and as the
    /// norm's `try_init`.
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<PatchEmbed> {
        self.try_validate()?;
        let stride = [self.patch_size, self.patch_size];

        let module = PatchEmbed {
            input_resolution: self.input_resolution,
            patch_size: self.patch_size,
            projection: Conv2dConfig::new([self.d_input, self.d_output], stride)
                .with_stride(stride)
                .with_bias(self.bias)
                .init(device),
            norm: self
                .norm
                .clone()
                .map(|norm| norm.with_num_features(self.d_output).try_init(device))
                .transpose()?,
        };

        Ok(module)
    }
}

/// A patch embedding: a strided `patch_size` conv that cuts an image into
/// square patches and projects each to a token, then flattens the grid to a
/// row-major sequence, and optionally normalises each token. The conv runs
/// as one matmul ([`patch_conv2d`]).
///
/// Built by [`PatchEmbedConfig`].
///
/// ## Discussion
///
/// This is a `ViT`'s stem, and a Swin's, with the norm: timm's `PatchEmbed`.
#[derive(Module, Debug)]
pub struct PatchEmbed {
    /// Input resolution (height, width).
    pub input_resolution: [usize; 2],

    /// Size of each patch.
    pub patch_size: usize,

    /// Convolutional layer for patch projection.
    pub projection: Conv2d,

    /// Patch normalization layer, if enabled.
    pub norm: Option<BunsenNormalization>,
}

impl PatchEmbedMeta for PatchEmbed {
    fn input_resolution(&self) -> [usize; 2] {
        self.input_resolution
    }

    fn patch_size(&self) -> usize {
        self.patch_size
    }

    fn d_input(&self) -> usize {
        self.projection.weight.dims()[1]
    }

    fn d_output(&self) -> usize {
        self.projection.weight.dims()[0]
    }

    fn enable_patch_norm(&self) -> bool {
        self.norm.is_some()
    }
}

impl PatchEmbed {
    /// Applies the `PatchEmbed` module to an input tensor.
    ///
    /// # Arguments
    ///
    /// * `x` - `[B, C, H, W]` input tensor.
    ///
    /// # Returns
    ///
    /// * `[B, H/patch_size * W/patch_size, d_output]` output tensor.
    #[must_use]
    pub fn forward(
        &self,
        x: Tensor<4>,
    ) -> Tensor<3> {
        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            ["batch", "d_input", "height", "width"],
            &x.dims(),
            &[
                ("d_input", self.d_input()),
                ("height", self.input_height()),
                ("width", self.input_width()),
            ]
        );

        #[cfg(any(debug_assertions, test))]
        let batch = x.dims()[0];

        // The projection's stride is its kernel: one matmul, as exact as the
        // backend's (burn's bf16 conv on CUDA is not).
        let x = patch_conv2d(
            x,
            self.projection.weight.val(),
            self.projection.bias.as_ref().map(|b| b.val()),
        );
        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            ["batch", "patches_height", "patches_width", "d_output"],
            &x.dims(),
            &[
                ("batch", batch),
                ("d_output", self.d_output()),
                ("patches_height", self.patches_height()),
                ("patches_width", self.patches_width()),
            ],
        );

        let x = x.flatten(1, 2);
        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            ["batch", "num_patches", "d_output"],
            &x.dims(),
            &[
                ("batch", batch),
                ("num_patches", self.num_patches()),
                ("d_output", self.d_output()),
            ],
        );

        let x = match self.norm {
            None => x,
            Some(ref norm) => norm.forward(x),
        };
        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            ["batch", "num_patches", "d_output"],
            &x.dims(),
            &[
                ("batch", batch),
                ("num_patches", self.num_patches()),
                ("d_output", self.d_output()),
            ],
        );

        x
    }

    /// As [`forward`](Self::forward), at any size whose sides are whole
    /// numbers of patches: the grid is the input's.
    ///
    /// # Arguments
    ///
    /// * `x` - `[B, C, H, W]`, `H` and `W` positive multiples of the patch
    ///   size.
    ///
    /// # Returns
    ///
    /// * `[B, H/patch_size * W/patch_size, d_output]`, the patches row by row.
    ///
    /// # Panics
    ///
    /// When a side is not a positive multiple of the patch size.
    #[must_use]
    pub fn forward_any_size(
        &self,
        x: Tensor<4>,
    ) -> Tensor<3> {
        let [_, _, h, w] = crate::contracts::unpack_shape_contract!(
            ["batch", "d_input", "height", "width"],
            &x.dims(),
            &["batch", "d_input", "height", "width"],
            &[("d_input", self.d_input())]
        );
        let p = self.patch_size;
        assert!(
            h > 0 && w > 0 && h.is_multiple_of(p) && w.is_multiple_of(p),
            "a {h}x{w} input is not a whole number of {p}x{p} patches"
        );
        let x = patch_conv2d(
            x,
            self.projection.weight.val(),
            self.projection.bias.as_ref().map(|b| b.val()),
        )
        .flatten(1, 2);
        match self.norm {
            None => x,
            Some(ref norm) => norm.forward(x),
        }
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::TensorData;
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::norm::BunsenLayerNormConfig,
        errors::{
            WithOkOrPanic,
            testing::ErrorMatcher,
        },
        support::testing::{
            assert_meta,
            cpu_device,
        },
    };

    /// A `LayerNorm`, sized at init.
    fn layer_norm() -> BunsenNormalizationConfig {
        BunsenNormalizationConfig::Layer(BunsenLayerNormConfig::new(0))
    }

    /// The config and the module answer the meta alike: a 224-pixel image in
    /// 16-pixel patches is a 14x14 grid of 196 patches.
    #[test]
    #[serial]
    fn test_patch_embed_meta() {
        let config = PatchEmbedConfig {
            input_resolution: [224, 224],
            patch_size: 16,
            d_input: 3,
            d_output: 768,
            norm: Some(layer_norm()),
            bias: true,
            allow_remainder: false,
        };

        let device = cpu_device();
        let patch_embed: PatchEmbed = config.try_init(&device).ok_or_panic();

        assert_meta!([config, patch_embed] => {
            input_resolution: [224, 224],
            patch_size: 16,
            d_input: 3,
            d_output: 768,
            enable_patch_norm: true,
            patches_resolution: [14, 14],
            patches_height: 14,
            patches_width: 14,
            num_patches: 196,
        });
    }

    /// A resolution that is not a multiple of the patch size, a zero patch
    /// size, or (under `allow_remainder`) an image smaller than one patch is
    /// `Constraint`, and the message says which.
    #[test]
    fn test_patch_embed_invalid_resolution() {
        let device = cpu_device();
        for (config, message) in [
            (
                PatchEmbedConfig::new([224, 223], 16, 3, 768),
                "input_resolution: 223 is not a multiple of patch_size (16)",
            ),
            (
                PatchEmbedConfig::new([224, 224], 0, 3, 768),
                "PatchEmbedConfig.patch_size: must not be zero",
            ),
            (
                PatchEmbedConfig::new([224, 12], 16, 3, 768).with_allow_remainder(true),
                "PatchEmbedConfig.input_resolution: 224x12 images don't hold a 16x16 patch",
            ),
        ] {
            ErrorMatcher::constraint()
                .message_contains(message)
                .assert_err(&ModuleInit::<PatchEmbed>::try_init(&config, &device));
        }
    }

    /// Under `allow_remainder`, the pixels past the last whole patch are
    /// dropped: 38 pixels in 16-pixel patches are 2 patches a side.
    #[test]
    #[serial]
    fn test_patch_embed_remainder() {
        let device = cpu_device();
        let config = PatchEmbedConfig::new([38, 38], 16, 3, 8).with_allow_remainder(true);
        assert_eq!(config.patches_resolution(), [2, 2]);
        let embed: PatchEmbed = config.init(&device);
        let output = embed.forward(Tensor::<4>::zeros([1, 3, 38, 38], &device));
        assert_eq!(output.dims(), [1, 4, 8]);
    }

    /// The norm is the seam's, sized to the tokens.
    #[test]
    #[serial]
    fn test_patch_embed_norm_is_sized() {
        let device = cpu_device();
        let embed: PatchEmbed = PatchEmbedConfig::new([32, 32], 16, 3, 8)
            .with_norm(Some(layer_norm()))
            .init(&device);
        assert_eq!(embed.norm.as_ref().unwrap().num_features(), 8);
        assert!(embed.enable_patch_norm());
    }

    /// A normed embedding maps a `[1, 3, 224, 224]` image to `[1, 196, 768]`
    /// tokens.
    #[test]
    #[serial]
    fn test_patch_embed_forward() {
        let config = PatchEmbedConfig {
            input_resolution: [224, 224],
            patch_size: 16,
            d_input: 3,
            d_output: 768,
            norm: Some(layer_norm()),
            bias: true,
            allow_remainder: false,
        };
        let device = cpu_device();
        let patch_embed = config.try_init(&device).ok_or_panic();

        let input = Tensor::<4>::from_data(
            TensorData::new(vec![1.0; 3 * 224 * 224], [1, 3, 224, 224]),
            &device,
        );

        let output = patch_embed.forward(input);
        assert_eq!(output.dims(), [1, 196, 768]);
    }

    /// At any size, the grid is the input's: at its own size the tokens are
    /// [`forward`](PatchEmbed::forward)'s, and a wider input's right column
    /// of patches is that column's tokens, row by row.
    #[test]
    #[serial]
    fn test_patch_embed_any_size() {
        use burn::tensor::{
            Distribution,
            s,
        };

        use crate::support::testing::{
            ROUNDING,
            assert_tensors_close,
            seeded_tensor,
        };

        let device = cpu_device();
        let embed: PatchEmbed = PatchEmbedConfig::new([8, 8], 4, 3, 6)
            .with_norm(Some(layer_norm()))
            .init(&device);
        let images: Tensor<4> = seeded_tensor(5, [2, 3, 8, 12], Distribution::Default, &device);
        let own = images.clone().slice(s![.., .., .., 0..8]);
        assert_tensors_close(
            &embed.forward_any_size(own.clone()),
            &embed.forward(own),
            ROUNDING,
        );
        let wide = embed.forward_any_size(images.clone());
        assert_eq!(wide.dims(), [2, 2 * 3, 6]);
        // The right column of patches: tokens 2 and 5.
        let right = embed.forward(images.slice(s![.., .., .., 4..12]));
        for (row, token) in [(0, 2), (1, 5)] {
            assert_tensors_close(
                &wide.clone().slice(s![.., token..token + 1]),
                &right.clone().slice(s![.., 2 * row + 1..2 * row + 2]),
                ROUNDING,
            );
        }
    }

    /// A side that is not a whole number of patches panics.
    #[test]
    #[should_panic(expected = "is not a whole number of 4x4 patches")]
    fn test_patch_embed_any_size_refuses_a_remainder() {
        let device = cpu_device();
        let embed: PatchEmbed = PatchEmbedConfig::new([8, 8], 4, 3, 6).init(&device);
        let _ = embed.forward_any_size(Tensor::zeros([1, 3, 8, 10], &device));
    }

    /// A pre-norm `ViT`'s patch embedding has no conv bias.
    #[test]
    #[serial]
    fn test_patch_embed_without_bias() {
        let device = cpu_device();
        let with: PatchEmbed = PatchEmbedConfig::new([32, 32], 16, 3, 8).init(&device);
        assert!(with.projection.bias.is_some());
        let without: PatchEmbed = PatchEmbedConfig::new([32, 32], 16, 3, 8)
            .with_bias(false)
            .init(&device);
        assert!(without.projection.bias.is_none());
    }

    /// An embedding with no norm maps a `[1, 3, 224, 224]` image to `[1, 196,
    /// 768]` tokens.
    #[test]
    #[serial]
    fn test_patch_embed_without_norm() {
        let config = PatchEmbedConfig {
            input_resolution: [224, 224],
            patch_size: 16,
            d_input: 3,
            d_output: 768,
            norm: None,
            bias: true,
            allow_remainder: false,
        };
        let device = cpu_device();
        let patch_embed = config.try_init(&device).ok_or_panic();

        let input = Tensor::<4>::from_data(
            TensorData::new(vec![1.0; 3 * 224 * 224], [1, 3, 224, 224]),
            &device,
        );

        let output = patch_embed.forward(input);
        assert_eq!(output.dims(), [1, 196, 768]);
    }
}
