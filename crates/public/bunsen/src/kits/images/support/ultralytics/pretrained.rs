//! The YOLO kits' shared pretrained pathway.

use alloc::{
    sync::Arc,
    vec,
    vec::Vec,
};

use burn::{
    module::Module,
    store::burn_pack::Tensor as PackTensor,
};

use super::interop::read_ultralytics_class_names;
use crate::{
    burner::module::{
        ModuleInit,
        Rekey,
    },
    data::{
        builds::{
            BuildProvider,
            CHECKPOINT,
        },
        catalog::ProcessCatalog,
        resources::LoadedResourceSet,
    },
    errors::BunsenResult,
    kits::images::support::{
        card::ImageModelCard,
        labels::ImageLabelSet,
        pretrained::ImageKitContract,
    },
};

/// What a YOLO kit states of the Ultralytics release files it loads, beyond
/// what [`ImageKitContract`] asks of every image kit: the names a release
/// file gives its tensors, onto the kit's model, and what the kit checks of
/// those tensors before it loads them.
///
/// The generic pathway is written over it: [`load_ultralytics`](super::interop::load_ultralytics) (the kit's
/// `load_yolo_*` entry point), [`load_ultralytics_tensors`](super::interop::load_ultralytics_tensors),
/// [`ultralytics_providers`], and the row audit
/// `testing::assert_ultralytics_rows` (feature `testing`). A kit implements
/// [`ImageKitContract`] itself, its `load` over [`load_ultralytics`](super::interop::load_ultralytics).
pub trait UltralyticsYoloContract:
    ImageKitContract<Model: Module> + ModuleInit<<Self as ImageKitContract>::Model>
{
    /// A release file's state-dict names onto the paths of the model this
    /// config builds, the batch norms' counters dropped.
    ///
    /// # Errors
    /// The kit's, when the config does not lower to a structure.
    fn try_ultralytics_rekey(&self) -> BunsenResult<Rekey>;

    /// Checks a release file's tensors, as stored, before they load: what
    /// the kit's model assumes of a fixed tensor (a detector's bin table).
    /// By default, nothing.
    ///
    /// # Errors
    /// The kit's: by convention,
    /// [`InvalidResource`](crate::errors::BunsenErrorKind::InvalidResource)
    /// for tensors the model cannot take.
    fn try_check_ultralytics_tensors(
        &self,
        _tensors: &[PackTensor],
    ) -> BunsenResult<()> {
        Ok(())
    }
}

/// A YOLO kit's compiled-in providers: the built-in catalog's provider of
/// `C`'s [`CATALOG_CONTRACT`](ImageKitContract::CATALOG_CONTRACT) (the
/// kit's `catalog:` rows, each a release file in the geometry it states).
pub fn ultralytics_providers<C: UltralyticsYoloContract>() -> Vec<Arc<dyn BuildProvider>> {
    vec![Arc::new(ProcessCatalog::expect_provider(
        C::CATALOG_CONTRACT,
    ))]
}

impl ImageModelCard {
    /// The card, with the labels `loaded`'s release file carries (its
    /// [`CHECKPOINT`]'s model's class names,
    /// [`read_ultralytics_class_names`]) unless it has labels already: those
    /// a build binds win.
    ///
    /// # Errors
    /// As [`LoadedResourceSet::expect`], for a set with no checkpoint; as
    /// [`read_ultralytics_class_names`], for a release file whose names do
    /// not read; as [`ImageLabelSet::try_from_names`].
    pub fn try_with_ultralytics_names(
        self,
        loaded: &LoadedResourceSet,
    ) -> BunsenResult<Self> {
        if self.labels.is_some() {
            return Ok(self);
        }
        let names = read_ultralytics_class_names(loaded.expect(CHECKPOINT)?)?;
        Ok(self.with_labels(Some(ImageLabelSet::try_from_names(names)?)))
    }
}
