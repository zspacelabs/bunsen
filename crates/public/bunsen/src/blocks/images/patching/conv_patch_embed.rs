//! # Conv-stem patch embedding
//!
//! [`ConvPatchEmbed`] embeds an image as patch tokens through a conv stem: a
//! run of strided convs, each with its norm and activation, whose last map
//! is the token grid, one token per `stride x stride` patch. It stands where
//! a strided [`PatchEmbed`](super::patch_embed::PatchEmbed) would, and
//! implements the same [`PatchEmbedMeta`].
//!
//! ## Discussion
//!
//! This is `XCiT`'s `ConvPatchEmbed`: `3x3` stride-2 convs, each with a batch
//! norm, a `GELU` between them, three for patches of 8 and four for 16.

use alloc::format;

use burn::{
    config::Config,
    module::Module,
    prelude::Tensor,
    tensor::Device,
};

use crate::{
    blocks::{
        images::patching::patch_embed::PatchEmbedMeta,
        maps::{
            MapSeq2d,
            MapSeq2dConfig,
            MapSeq2dMeta,
        },
    },
    burner::module::{
        CanonicalKeys,
        ModuleInit,
        Rekey,
    },
    contracts::unpack_shape_contract,
    errors::{
        BunsenResult,
        ConstraintError,
        ResultContext,
        Rule,
    },
};

/// [`ConvPatchEmbed`]'s config: the image size and the stem.
///
/// Implements [`PatchEmbedMeta`]: the patch size is the stem's stride.
#[derive(Config, Debug)]
pub struct ConvPatchEmbedConfig {
    /// The `[height, width]` of the images it takes.
    pub input_resolution: [usize; 2],

    /// The stem, a conv first; its output channels are the token width.
    pub stem: MapSeq2dConfig,
}

impl PatchEmbedMeta for ConvPatchEmbedConfig {
    fn input_resolution(&self) -> [usize; 2] {
        self.input_resolution
    }

    fn d_input(&self) -> usize {
        self.stem.in_channels().unwrap_or_default()
    }

    fn patch_size(&self) -> usize {
        self.stem.stride()[0]
    }

    fn d_output(&self) -> usize {
        self.stem.out_channels().unwrap_or_default()
    }

    fn enable_patch_norm(&self) -> bool {
        false
    }
}

impl ConvPatchEmbedConfig {
    /// Checks the stem, and that its stride divides both sides of the
    /// images.
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) when the stride
    /// leaves a remainder; as the stem's
    /// [`try_validate`](MapSeq2dMeta::try_validate).
    pub fn try_validate(&self) -> BunsenResult<()> {
        self.stem.try_validate().context("the conv stem")?;
        let [h, w] = self.input_resolution;
        let p = self.patch_size();
        if !(h.is_multiple_of(p) && w.is_multiple_of(p)) {
            return Err(ConstraintError::new(
                "ConvPatchEmbedConfig",
                "input_resolution",
                Rule::NotMultiple {
                    value: if h.is_multiple_of(p) { w } else { h },
                    of: format!("the stem's stride ({p})"),
                },
            )
            .into());
        }
        Ok(())
    }
}

impl ModuleInit<ConvPatchEmbed> for ConvPatchEmbedConfig {
    /// Builds the stem.
    ///
    /// # Errors
    ///
    /// As [`try_validate`](ConvPatchEmbedConfig::try_validate), and the
    /// stem's `try_init`.
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<ConvPatchEmbed> {
        self.try_validate()?;
        Ok(ConvPatchEmbed {
            input_resolution: self.input_resolution,
            stem: self.stem.try_init(device)?,
        })
    }
}

/// A conv-stem patch embedding: the stem's last map, flattened row by row
/// to tokens. Built by [`ConvPatchEmbedConfig`].
///
/// Implements [`PatchEmbedMeta`].
#[derive(Module, Debug)]
pub struct ConvPatchEmbed {
    /// The `[height, width]` of the images it takes.
    #[module(skip)]
    pub input_resolution: [usize; 2],

    /// The stem.
    pub stem: MapSeq2d,
}

/// The stem's canonical names, from when it held its convs alone:
/// `stem.convs.{k}` is the stem's step `k`.
impl CanonicalKeys for ConvPatchEmbed {
    fn canonical_rekey(&self) -> Rekey {
        Rekey::keep_rest().rename("stem.convs.", "stem.steps.")
    }
}

impl PatchEmbedMeta for ConvPatchEmbed {
    fn input_resolution(&self) -> [usize; 2] {
        self.input_resolution
    }

    fn d_input(&self) -> usize {
        self.stem.in_channels().unwrap_or_default()
    }

    fn patch_size(&self) -> usize {
        self.stem.stride()[0]
    }

    fn d_output(&self) -> usize {
        self.stem.out_channels().unwrap_or_default()
    }

    fn enable_patch_norm(&self) -> bool {
        false
    }
}

impl ConvPatchEmbed {
    /// The patch tokens of `images`.
    ///
    /// # Arguments
    ///
    /// - `images`: `[batch, d_input, height, width]`, at the input resolution.
    ///
    /// # Returns
    ///
    /// `[batch, patches_height * patches_width, d_output]`, row by row.
    pub fn forward(
        &self,
        images: Tensor<4>,
    ) -> Tensor<3> {
        let [h, w] = self.input_resolution;
        let [batch] = unpack_shape_contract!(
            ["batch", "d_input", "height", "width"],
            &images.dims(),
            &["batch"],
            &[("d_input", self.d_input()), ("height", h), ("width", w)]
        );
        let map = self.stem.forward(images);
        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            ["batch", "d_output", "patches_height", "patches_width"],
            &map.dims(),
            &[
                ("batch", batch),
                ("d_output", self.d_output()),
                ("patches_height", self.patches_height()),
                ("patches_width", self.patches_width()),
            ]
        );
        let _ = batch;
        map.flatten::<3>(2, 3).swap_dims(1, 2)
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use burn::nn::{
        BatchNormConfig,
        PaddingConfig2d,
        conv::Conv2dConfig,
    };

    use super::*;
    use crate::{
        blocks::{
            activation::BunsenActivationConfig,
            conv::ConvBlock2dConfig,
        },
        errors::testing::ErrorMatcher,
        support::testing::cpu_device,
    };

    /// The fixtures' stem: `3x3` stride-2 convs from 3 channels to `d`,
    /// doubling to it, each with a batch norm, a GELU between them; four for
    /// patches of 16, three for 8.
    fn stem(
        patch: usize,
        d: usize,
    ) -> MapSeq2dConfig {
        let n = patch.trailing_zeros() as usize;
        let widths: Vec<usize> = (0..=n)
            .map(|i| match i {
                0 => 3,
                i => d >> (n - i),
            })
            .collect();
        MapSeq2dConfig::convs(
            (0..n)
                .map(|i| {
                    ConvBlock2dConfig::new(
                        Conv2dConfig::new([widths[i], widths[i + 1]], [3, 3])
                            .with_stride([2, 2])
                            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                            .with_bias(false),
                    )
                    .with_norm(Some(BatchNormConfig::new(0).into()))
                    .with_act((i + 1 < n).then_some(BunsenActivationConfig::Gelu))
                })
                .collect(),
        )
    }

    /// The patch size is the stem's stride; a side that is not a whole
    /// number of patches is `Constraint`.
    #[test]
    fn test_conv_patch_embed() {
        let device = cpu_device();
        let config = ConvPatchEmbedConfig::new([32, 32], stem(16, 32));
        assert_eq!(
            (config.patch_size(), config.d_input(), config.d_output()),
            (16, 3, 32)
        );
        assert_eq!(config.patches_resolution(), [2, 2]);
        let embed = config.init(&device);
        let images = Tensor::<4>::ones([2, 3, 32, 32], &device);
        assert_eq!(embed.forward(images).dims(), [2, 4, 32]);
        ErrorMatcher::constraint()
            .message_contains("input_resolution")
            .assert_err(&ConvPatchEmbedConfig::new([24, 32], stem(16, 32)).try_init(&device));
    }

    /// The stem is timm's `ConvPatchEmbed`, at patches of 16 and of 8.
    #[cfg(feature = "store")]
    #[test]
    fn test_conv_patch_embed_is_timms() {
        use burn::module::{
            Param,
            RunningState,
        };

        use crate::{
            blocks::{
                maps::MapStep2d,
                norm::BunsenNormalization,
            },
            support::testing::{
                ToyFixture,
                assert_io_close,
                testdata,
            },
        };

        let device = cpu_device();
        let fixture = ToyFixture::load_io(testdata!("xcit/conv_patch_embed.safetensors"), &device);
        for patch in [16, 8] {
            let case = format!("p{patch}");
            let mut embed = ConvPatchEmbedConfig::new([32, 32], stem(patch, 32)).init(&device);
            for (i, step) in embed.stem.steps.iter_mut().enumerate() {
                let MapStep2d::Conv(block) = step else {
                    panic!("a conv step");
                };
                // timm's `proj` interleaves the convs with their activations.
                let k = |name: &str| format!("{case}.embed.proj.{}.{name}", 2 * i);
                let t1 = |name: &str| fixture.io::<1>(&k(name));
                block.conv.weight = Param::from_tensor(fixture.io(&k("0.weight")));
                let Some(BunsenNormalization::Batch(bn)) = &mut block.norm else {
                    panic!("a batch norm");
                };
                bn.gamma = Param::from_tensor(t1("1.weight"));
                bn.beta = Param::from_tensor(t1("1.bias"));
                bn.running_mean = RunningState::new(t1("1.running_mean"));
                bn.running_var = RunningState::new(t1("1.running_var"));
            }
            assert_io_close(
                &case,
                embed.forward(fixture.io(&format!("{case}.x"))),
                fixture.io::<3>(&format!("{case}.y")),
            );
        }
    }
}
