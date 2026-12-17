//! The dense toys: a toy dense model against its reference, and its inputs.

#[cfg(feature = "store")]
use alloc::string::{
    String,
    ToString,
};
use alloc::{
    format,
    vec,
    vec::Vec,
};
use std::path::{
    Path,
    PathBuf,
};

#[cfg(feature = "store")]
use burn::{
    Tensor,
    store::burn_pack::Tensor as PackTensor,
    tensor::Device,
};
use image::{
    Rgb,
    RgbImage,
};

use crate::kits::images::support::transform::{
    ImageCropMode,
    ImageEvalTransformConfig,
    ImageInterpolation,
};
#[cfg(feature = "store")]
use crate::{
    blocks::images::models::dense_prediction::DensePredictionModel,
    burner::module::{
        ModuleInit,
        module_param_shapes,
    },
    data::formats::NamedTensorsApplied,
    errors::BunsenResult,
    support::testing::{
        Leftover,
        ToyFixture,
    },
};

/// A loaded dense toy: a tiny dense model of a kit's policy, its weights
/// loaded, and the reference's answers in its fixture.
///
/// A fixture (`validation/tools/agpl/gen_yolo_det_toy_fixtures.py`) holds the
/// input `images`, the backbone's taps (`tap_{i}`), the fused levels
/// (`level_{i}`), and what the kit's own heads return.
#[cfg(feature = "store")]
pub struct DenseToy {
    /// The toy's name, its fixture's file stem: the label of every failure.
    pub name: String,

    /// The model, its weights loaded.
    pub model: DensePredictionModel,

    /// The fixture, its weights taken.
    pub fixture: ToyFixture,
}

#[cfg(feature = "store")]
impl DenseToy {
    /// The toy whose fixture is at `path`
    /// (`testdata!("yolo/toy_26_depth.safetensors")`): `policy` built on
    /// `device`, its weights loaded by `load` (given the fixture's weights,
    /// none when the weights are a file of their own), every parameter
    /// loaded, leaving `leftover` unused.
    ///
    /// # Panics
    /// When the fixture does not read, the load fails, a parameter does not
    /// load, or the load leaves other than `leftover`.
    #[track_caller]
    pub fn load<C: ModuleInit<DensePredictionModel>>(
        path: impl AsRef<Path>,
        policy: &C,
        load: impl FnOnce(
            &mut DensePredictionModel,
            Vec<PackTensor>,
        ) -> BunsenResult<NamedTensorsApplied>,
        leftover: Leftover<'_>,
        device: &Device,
    ) -> Self {
        let path = path.as_ref();
        let name = path.file_stem().map_or_else(
            || path.display().to_string(),
            |s| s.to_string_lossy().into_owned(),
        );
        let mut fixture = ToyFixture::load(path, device);
        let mut model = policy.init(device);
        let loaded = load(&mut model, fixture.take_weights())
            .unwrap_or_else(|e| panic!("{name}: load the toy: {e}"));
        let mut expected: Vec<_> = module_param_shapes(&model)
            .into_iter()
            .map(|p| p.path)
            .collect();
        let mut applied = loaded.applied;
        expected.sort();
        applied.sort();
        assert_eq!(applied, expected, "{name}: every parameter loads");
        leftover.assert(&name, &loaded.unused);
        Self {
            name,
            model,
            fixture,
        }
    }

    /// The fixture's input `images`.
    ///
    /// # Panics
    /// When the fixture has none.
    pub fn images(&self) -> Tensor<4> {
        self.fixture.io("images")
    }

    /// The model's backbone taps and fused levels on the fixture's `images`
    /// are the reference's (`tap_{i}`, `level_{i}`), at the toy tolerance.
    ///
    /// # Panics
    /// When one differs, or the fixture lacks one the model returns.
    #[track_caller]
    pub fn assert_body(&self) {
        let (name, fixture, model) = (&self.name, &self.fixture, &self.model);
        let images = self.images();
        for (i, tap) in model.forward_taps(images.clone()).into_iter().enumerate() {
            fixture.assert_io(name, &format!("tap_{i}"), tap);
        }
        for (i, level) in model.forward_levels(images).into_iter().enumerate() {
            fixture.assert_io(name, &format!("level_{i}"), level);
        }
    }
}

/// A toy card's transform: a letterbox to `32x32`, padded to multiples of 8
/// with the YOLO grey (`114 / 255`), bilinear, unnormalized (mean 0, std 1).
pub fn toy_letterbox_transform() -> ImageEvalTransformConfig {
    ImageEvalTransformConfig::new()
        .with_size([32, 32])
        .with_crop_pct(1.0)
        .with_crop_mode(ImageCropMode::Letterbox)
        .with_interpolation(ImageInterpolation::BilinearUnaliased)
        .with_mean(vec![0.0; 3])
        .with_std(vec![1.0; 3])
        .with_pad_fill(Some(vec![114.0 / 255.0; 3]))
        .with_pad_multiple(Some(8))
}

/// Writes a PNG of each `(width, height)` of `sizes` into `dir`, as
/// `{i}.png`: a gradient, red across and green down.
///
/// # Returns
/// The files' paths, in `sizes`' order.
///
/// # Panics
/// When a file does not write.
pub fn write_toy_images(
    dir: &Path,
    sizes: &[(u32, u32)],
) -> Vec<PathBuf> {
    sizes
        .iter()
        .enumerate()
        .map(|(i, &(w, h))| {
            let path = dir.join(format!("{i}.png"));
            RgbImage::from_fn(w, h, |x, y| Rgb([(x * 7) as u8, (y * 5) as u8, 90]))
                .save(&path)
                .unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
            path
        })
        .collect()
}
