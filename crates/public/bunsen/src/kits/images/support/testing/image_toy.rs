use alloc::{
    format,
    string::{
        String,
        ToString,
    },
    vec::Vec,
};
use std::path::Path;

use burn::{
    Tensor,
    module::Module,
    store::burn_pack::Tensor as PackTensor,
    tensor::Device,
};

use crate::{
    burner::module::ModuleInit,
    data::formats::NamedTensorsApplied,
    errors::BunsenResult,
    kits::images::{
        classification::driver::ImageClassifier,
        support::encoder::ImageFeatures,
    },
    support::testing::{
        Leftover,
        ToyFixture,
    },
};

/// A loaded image toy: a tiny model of a kit's policy, its weights read from
/// a fixture, and the reference's answers in the same fixture.
///
/// A fixture (`validation/tools/gen_*_toy_fixtures.py`) holds the input
/// `images`, every intermediate the reference returns (`stage_{k}` for a staged
/// model, `layer_{k}` for a plain vision transformer), the unpooled `features`
/// of a transformer, the `pooled` features and the `logits`.
pub struct ImageToy<M> {
    /// The toy's name, its fixture's file stem: the label of every failure.
    pub name: String,

    /// The model, its weights loaded.
    pub model: M,

    /// The fixture, its weights taken.
    pub fixture: ToyFixture,
}

impl<M: ImageClassifier + Module> ImageToy<M> {
    /// The toy at `path` (`testdata!("resnet").join("toy_basic.safetensors")`):
    /// `policy` built on `device`, the fixture's weights loaded by `load`,
    /// leaving `leftover` unused.
    ///
    /// # Panics
    /// When the fixture does not read, the load fails, or it leaves other than
    /// `leftover`.
    #[track_caller]
    pub fn load<C: ModuleInit<M>>(
        path: impl AsRef<Path>,
        policy: &C,
        load: impl FnOnce(&mut M, Vec<PackTensor>) -> BunsenResult<NamedTensorsApplied>,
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
        let applied = load(&mut model, fixture.take_weights())
            .unwrap_or_else(|e| panic!("{name}: load the toy: {e}"));
        leftover.assert(&name, &applied.unused);
        Self {
            name,
            model,
            fixture,
        }
    }

    /// The model's answers on the fixture's `images` are the reference's, at
    /// the toy tolerance: every intermediate the fixture holds, and exactly as
    /// many as it holds; the unpooled `features` when it holds them; the
    /// pooled features; and the logits.
    ///
    /// # Panics
    /// When an answer differs, or the fixture holds no intermediates.
    #[track_caller]
    pub fn assert_answers(&self) {
        let (name, fixture, model) = (&self.name, &self.fixture, &self.model);
        let images: Tensor<4> = fixture.io("images");

        let prefix = ["stage", "layer"]
            .into_iter()
            .find(|p| fixture.has(&format!("{p}_0")))
            .unwrap_or_else(|| panic!("{name}: the fixture holds no stage_0 or layer_0"));
        let held = (0..)
            .take_while(|k| fixture.has(&format!("{prefix}_{k}")))
            .count();
        let intermediates = model.forward_intermediates(images.clone());
        assert_eq!(
            intermediates.len(),
            held,
            "{name}: the model's intermediates against the fixture's {prefix}s"
        );
        for (k, map) in intermediates.into_iter().enumerate() {
            fixture.assert_io(name, &format!("{prefix}_{k}"), map);
        }

        if fixture.has("features") {
            match model.forward_features(images.clone()) {
                ImageFeatures::Spatial(map) => fixture.assert_io(name, "features", map),
                ImageFeatures::Tokens { tokens, .. } => fixture.assert_io(name, "features", tokens),
            }
        }
        fixture.assert_io(name, "pooled", model.forward_pooled(images.clone()));
        fixture.assert_io(name, "logits", model.forward_logits(images));
    }
}

/// [`ImageToy::load`] then [`assert_answers`](ImageToy::assert_answers).
///
/// # Panics
/// As both.
#[track_caller]
pub fn assert_image_toy<M: ImageClassifier + Module, C: ModuleInit<M>>(
    path: impl AsRef<Path>,
    policy: &C,
    load: impl FnOnce(&mut M, Vec<PackTensor>) -> BunsenResult<NamedTensorsApplied>,
    leftover: Leftover<'_>,
    device: &Device,
) {
    ImageToy::load(path, policy, load, leftover, device).assert_answers();
}
