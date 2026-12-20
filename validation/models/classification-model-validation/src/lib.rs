//! # Image classification model validation
//!
//! bunsen's image classification kits (`kits::images::classification`)
//! against their references, on `ImageNet`'s validation images, by the block
//! family each kit's model is ([`TimmBlockFamily`]), then by kit:
//!
//! - [`conv_net`]: the kits that build a [`ConvNetModel`]: `resnet`,
//!   `resnetv2`, `regnet`, `res2net`, `resnest` and `sknet`, against timm, and
//!   `yolo_cls`, the Ultralytics classifiers, against the `ultralytics` package
//!   (their fixtures come from
//!   `validation/tools/agpl/gen_ultralytics_cls_fixtures.py`, AGPL-3.0, in the
//!   same form, from the same plan);
//! - [`vision_encoder`]: the kits that build a [`VisionEncoderModel`]: `vit`,
//!   `deit`, `beit`, `cait` and `xcit`, against timm;
//! - [`staged_vision_encoder`]: the kits that build a
//!   [`StagedVisionEncoderModel`]: `swin_v1` and `swin_v2`, against timm.
//!
//! Every family's rows are checked the same way, parameterised by catalog
//! row; a test's path is its group, its kit and its row
//! (`vision_encoder::beit::beit_base_patch16_224_in22k_ft_in22k_in1k`).
//!
//! The images are `ImageNet`'s own: the first [`IMAGES`] samples of the
//! validation set's first shard (`timm/imagenet-1k-validation`, from the
//! gated `timm/imagenet-1k-wds` mirror), pulled into the cache at run time
//! with the user's Hub token, never committed. What is committed is what
//! timm computes from them, per row, in its family's
//! `testdata/<group>/<kit>/<segment>.safetensors`:
//! the logits and the pre-logits features, in float64 cast to float32, and,
//! in the file's metadata, the digest of the preprocessed input they were
//! computed from, the sample keys and their classes. timm's preprocessed
//! inputs themselves are pixels, and stay in the local cache
//! ([`FIXTURES`]).
//!
//! ## Making the fixtures
//!
//! A fresh checkout runs two steps before the checks can run:
//!
//! 1. `cargo run -p classification-model-validation --features checkpoints
//!    --bin classification-fixture-plan > plan.json`: resolves each row through
//!    bunsen, fetches its checkpoint and the validation shard into the cache,
//!    and writes the plan: each row's checkpoint path, timm architecture, eval
//!    transform, and where its inputs and fixture go.
//! 2. `python -I validation/tools/gen_timm_fixtures.py plan.json`: timm reads
//!    the same files, writes each transform's preprocessed inputs into the
//!    cache and each row's fixture into `testdata/`. For the `ultralytics/`
//!    rows, a plan of those rows alone, and
//!    `validation/tools/agpl/gen_ultralytics_cls_fixtures.py` in the
//!    `ultralytics` venv.
//!
//! Step 2 rewrites every committed fixture it covers (`git diff` shows which
//! changed); on another machine it only fills the cache.
//!
//! ## The checks
//!
//! Per row (`<group>::<kit>::<segment>`, `checks.rs`): bunsen's model, its
//! card's transform the plan's, on timm's preprocessed input (its digest the
//! fixture's): its logits and pooled features against timm's, and the same top
//! class for every image. bunsen's own preprocessing of the same images is held
//! to timm's input at a pixel tolerance, so a resize difference never hides in
//! the model check.

#[cfg(feature = "checkpoints")]
use std::path::PathBuf;

use bunsen::{
    blocks::{
        images::models::conv_net::ConvNetModel,
        transformers::models::{
            staged_vision_encoder::StagedVisionEncoderModel,
            vision_encoder::VisionEncoderModel,
        },
    },
    data::resources::ResourceCache,
    kits::images::{
        classification::{
            beit::BEiTContractConfig,
            cait::CaiTContractConfig,
            deit::DeiTContractConfig,
            pretrained::ImageKitFactory,
            regnet::RegNetContractConfig,
            res2net::Res2NetContractConfig,
            resnest::ResNeStContractConfig,
            resnet::ResNetContractConfig,
            resnetv2::ResNetV2ContractConfig,
            sknet::SKNetContractConfig,
            swin::{
                v1::SwinV1ContractConfig,
                v2::SwinV2ContractConfig,
            },
            vit::ViTContractConfig,
            xcit::XCiTContractConfig,
            yolo::YoloClassifierContractConfig,
        },
        support::pretrained::ImageKitContract,
    },
    support::testing::{
        NamedTolerance,
        TestBackend,
    },
};
use validation_support::{
    concat_rows,
    photos::{
        PhotoFixtureLayout,
        ReferenceInput,
        SafetensorsFixture,
    },
};

pub mod conv_net;
pub mod staged_vision_encoder;
pub mod vision_encoder;

/// Each family's rows and where their fixtures are: every kit's.
pub const FAMILIES: &[(&[&str], &PhotoFixtureLayout)] = &[
    (conv_net::resnet::ROWS, &conv_net::resnet::FIXTURES),
    (conv_net::resnetv2::ROWS, &conv_net::resnetv2::FIXTURES),
    (conv_net::regnet::ROWS, &conv_net::regnet::FIXTURES),
    (conv_net::res2net::ROWS, &conv_net::res2net::FIXTURES),
    (conv_net::resnest::ROWS, &conv_net::resnest::FIXTURES),
    (conv_net::sknet::ROWS, &conv_net::sknet::FIXTURES),
    (conv_net::yolo_cls::ROWS, &conv_net::yolo_cls::FIXTURES),
    (vision_encoder::vit::ROWS, &vision_encoder::vit::FIXTURES),
    (vision_encoder::deit::ROWS, &vision_encoder::deit::FIXTURES),
    (vision_encoder::beit::ROWS, &vision_encoder::beit::FIXTURES),
    (vision_encoder::cait::ROWS, &vision_encoder::cait::FIXTURES),
    (vision_encoder::xcit::ROWS, &vision_encoder::xcit::FIXTURES),
    (
        staged_vision_encoder::swin_v1::ROWS,
        &staged_vision_encoder::swin_v1::FIXTURES,
    ),
    (
        staged_vision_encoder::swin_v2::ROWS,
        &staged_vision_encoder::swin_v2::FIXTURES,
    ),
];

/// The rows with committed fixtures, by bunsen's row name: every family's
/// ([`FAMILIES`]), in its order.
pub const ROWS: &[&str] = &concat_rows::<
    {
        conv_net::resnet::ROWS.len()
            + conv_net::resnetv2::ROWS.len()
            + conv_net::regnet::ROWS.len()
            + conv_net::res2net::ROWS.len()
            + conv_net::resnest::ROWS.len()
            + conv_net::sknet::ROWS.len()
            + conv_net::yolo_cls::ROWS.len()
            + vision_encoder::vit::ROWS.len()
            + vision_encoder::deit::ROWS.len()
            + vision_encoder::beit::ROWS.len()
            + vision_encoder::cait::ROWS.len()
            + vision_encoder::xcit::ROWS.len()
            + staged_vision_encoder::swin_v1::ROWS.len()
            + staged_vision_encoder::swin_v2::ROWS.len()
    },
>(&[
    conv_net::resnet::ROWS,
    conv_net::resnetv2::ROWS,
    conv_net::regnet::ROWS,
    conv_net::res2net::ROWS,
    conv_net::resnest::ROWS,
    conv_net::sknet::ROWS,
    conv_net::yolo_cls::ROWS,
    vision_encoder::vit::ROWS,
    vision_encoder::deit::ROWS,
    vision_encoder::beit::ROWS,
    vision_encoder::cait::ROWS,
    vision_encoder::xcit::ROWS,
    staged_vision_encoder::swin_v1::ROWS,
    staged_vision_encoder::swin_v2::ROWS,
]);

/// Where `row`'s fixture is: its family's layout ([`FAMILIES`]).
///
/// # Panics
/// When no family has `row`.
pub fn fixtures(row: &str) -> &'static PhotoFixtureLayout {
    FAMILIES
        .iter()
        .find(|(rows, _)| rows.contains(&row))
        .map(|(_, layout)| *layout)
        .unwrap_or_else(|| panic!("no family has {row}"))
}

/// How many validation images a fixture covers: the first of the shard.
pub const IMAGES: usize = 8;

/// Where the reference's preprocessed inputs are, and what makes them: every
/// family's, which each family's layout keeps with its own fixtures
/// directory ([`fixtures`]).
pub const FIXTURES: PhotoFixtureLayout = PhotoFixtureLayout {
    testdata: concat!(env!("CARGO_MANIFEST_DIR"), "/testdata"),
    area: "timm",
    plan_bin: "classification-fixture-plan",
    generator: "validation/tools/gen_timm_fixtures.py",
};

/// One row's committed fixture: timm's answers on the validation images.
#[derive(Debug, Clone)]
pub struct RowFixture {
    /// The `[IMAGES, classes]` logits, row-major.
    pub logits: Vec<f32>,
    /// The logits' class count.
    pub classes: usize,
    /// The `[IMAGES, d]` pre-logits features, row-major.
    pub pre_logits: Vec<f32>,
    /// The features' width.
    pub d: usize,
    /// The key of the inputs they were computed from.
    pub input_key: String,
    /// The SHA-256 of those inputs' float32 bytes.
    pub input_sha256: String,
    /// Each image's `ImageNet` class, as the shard labels it.
    pub labels: Vec<usize>,
    /// Each image's sample key in the shard.
    pub keys: Vec<String>,
}

/// Reads a row's committed fixture.
///
/// # Panics
/// When it is missing or malformed.
pub fn read_fixture(row: &str) -> RowFixture {
    let file = SafetensorsFixture::open(fixtures(row).fixture_path(row));
    let (logits, logits_shape) = file.f32("logits");
    let (pre_logits, pre_shape) = file.f32("pre_logits");
    file.assert_row(row);
    RowFixture {
        logits,
        classes: logits_shape[1],
        pre_logits,
        d: pre_shape[1],
        input_key: file.metadata("input_key"),
        input_sha256: file.metadata("input_sha256"),
        labels: file
            .metadata::<Vec<String>>("labels")
            .iter()
            .map(|c| c.parse().expect("a class index"))
            .collect(),
        keys: file.metadata("keys"),
    }
}

/// Reads the preprocessed inputs of `key` from `cache`: the
/// `[IMAGES, channels, height, width]` batch, and the SHA-256 of its
/// float32 bytes.
///
/// # Panics
/// When the file is missing (with how to make it) or malformed.
pub fn read_inputs(
    cache: &ResourceCache,
    key: &str,
) -> ReferenceInput {
    FIXTURES.open_inputs(cache, key).input("inputs")
}

pub use validation_support::weights_cache;

/// The validation shard's path, fetched into the cache's data directory with
/// the user's Hub token.
///
/// # Panics
/// When the shard cannot be fetched: an account that has not accepted
/// `ImageNet`'s terms, say.
#[cfg(feature = "checkpoints")]
pub fn validation_shard(cache: &ResourceCache) -> PathBuf {
    use bunsen::{
        data::datasets::{
            ShardId,
            ShardSet,
            ShardSetDescriptor,
        },
        kits::images::support::imagenet::IMAGENET_1K_VALIDATION,
    };
    let desc = ShardSetDescriptor::from_builtin(IMAGENET_1K_VALIDATION);
    ShardSet::in_cache(cache.disk(), desc)
        .fetch(ShardId(0))
        .unwrap_or_else(|e| panic!("fetch ImageNet's validation shard: {e:#}"))
}

/// The kit whose catalog holds `row`, among `kits`
/// ([`image_kit_factories`](bunsen::kits::images::classification::pretrained::image_kit_factories)).
///
/// # Panics
/// When no kit's catalog names `row`: a row here is a catalog row.
pub fn row_kit<'k>(
    kits: &'k [Box<dyn ImageKitFactory>],
    row: &str,
) -> &'k dyn ImageKitFactory {
    kits.iter()
        .find(|kit| {
            kit.lookup(row)
                .is_ok_and(|(provider, _)| provider == "catalog")
        })
        .unwrap_or_else(|| panic!("no image kit's catalog has {row}"))
        .as_ref()
}

/// A row's block family: the model its kit builds. Each family's logits and
/// features are held to timm's by a tolerance of its own
/// ([`TimmBlockFamily::tolerance`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimmBlockFamily {
    /// [`ConvNetModel`]: `ResNet` and its kin, `RegNet`, the YOLO classifiers.
    ConvNet,
    /// [`VisionEncoderModel`]: `ViT` (its hybrids too), `DeiT`, `BEiT`,
    /// `CaiT`, `XCiT`.
    VisionEncoder,
    /// [`StagedVisionEncoderModel`]: Swin V1 and V2.
    StagedVisionEncoder,
}

/// The [`TimmBlockFamily`] of a model type.
pub trait TimmBlockFamilyOf {
    /// The model type's family.
    const FAMILY: TimmBlockFamily;
}

impl TimmBlockFamilyOf for ConvNetModel {
    const FAMILY: TimmBlockFamily = TimmBlockFamily::ConvNet;
}

impl TimmBlockFamilyOf for VisionEncoderModel {
    const FAMILY: TimmBlockFamily = TimmBlockFamily::VisionEncoder;
}

impl TimmBlockFamilyOf for StagedVisionEncoderModel {
    const FAMILY: TimmBlockFamily = TimmBlockFamily::StagedVisionEncoder;
}

/// A kit's catalog contract, and the family of the model its contract
/// builds.
const fn kit_block_family<C>() -> (&'static str, TimmBlockFamily)
where
    C: ImageKitContract,
    C::Model: TimmBlockFamilyOf,
{
    (C::CATALOG_CONTRACT, <C::Model as TimmBlockFamilyOf>::FAMILY)
}

/// Each image classification kit's catalog contract, and the
/// [`TimmBlockFamily`] of the model it builds, by the kit's
/// [`ImageKitContract::Model`].
pub const KIT_BLOCK_FAMILIES: &[(&str, TimmBlockFamily)] = &[
    kit_block_family::<ResNetContractConfig>(),
    kit_block_family::<ResNetV2ContractConfig>(),
    kit_block_family::<Res2NetContractConfig>(),
    kit_block_family::<ResNeStContractConfig>(),
    kit_block_family::<SKNetContractConfig>(),
    kit_block_family::<RegNetContractConfig>(),
    kit_block_family::<YoloClassifierContractConfig>(),
    kit_block_family::<ViTContractConfig>(),
    kit_block_family::<DeiTContractConfig>(),
    kit_block_family::<BEiTContractConfig>(),
    kit_block_family::<CaiTContractConfig>(),
    kit_block_family::<XCiTContractConfig>(),
    kit_block_family::<SwinV1ContractConfig>(),
    kit_block_family::<SwinV2ContractConfig>(),
];

/// The tolerance of a [`TimmBlockFamily::ConvNet`] row's logits and
/// features against timm's float64, per value:
/// `|bunsen - timm| <= absolute + relative * |timm|`. Off CUDA, bunsen's
/// float32 parts from timm's float64 by float32's rounding, summed in its
/// own order: the absolute part is about twice timm's own float32 error on
/// its features (on the CPU, where a GPU sums in another order), and the
/// relative part covers the larger logits of a head of more classes
/// (`ImageNet`-12k's).
///
/// CUDA, whose TF32 matmuls keep 10 bits of significand, has a looser
/// absolute part of its own.
///
/// Its worst measurement on each backend and dtype is in the tolerance
/// ledger, `validation/tolerances.yml` (`timm` / `timm conv net`).
pub const TIMM_CONV_NET: NamedTolerance =
    NamedTolerance::new("timm conv net", 1e-4, 2e-4).on_backend(TestBackend::Cuda, 1e-4, 2e-2);

/// The tolerance of a [`TimmBlockFamily::VisionEncoder`] row's logits and
/// features against timm's float64, per value, as [`TIMM_CONV_NET`]'s off
/// CUDA.
///
/// CUDA, whose TF32 matmuls keep 10 bits of significand, has a looser
/// absolute part of its own, looser than a conv net's: every layer of an
/// attention model is matmuls (its queries and keys, the scores' mix of the
/// values, its MLP), each rounded through TF32, and the error compounds over
/// its layers into logits further from timm's than a conv net's.
///
/// Its worst measurement on each backend and dtype is in the tolerance
/// ledger, `validation/tolerances.yml` (`timm` / `timm vision encoder`).
pub const TIMM_VISION_ENCODER: NamedTolerance = NamedTolerance::new(
    "timm vision encoder",
    1e-4,
    2e-4,
)
.on_backend(TestBackend::Cuda, 1e-4, 1.5e-1);

/// The tolerance of a [`TimmBlockFamily::StagedVisionEncoder`] row's logits
/// and features against timm's float64, per value, as [`TIMM_CONV_NET`]'s
/// off CUDA.
///
/// CUDA, whose TF32 matmuls keep 10 bits of significand, has a looser
/// absolute part of its own, as [`TIMM_VISION_ENCODER`]'s: a staged
/// encoder's windowed attention runs through TF32 as a vision encoder's
/// does.
///
/// Its worst measurement on each backend and dtype is in the tolerance
/// ledger, `validation/tolerances.yml` (`timm` / `timm staged vision
/// encoder`).
pub const TIMM_STAGED_VISION_ENCODER: NamedTolerance = NamedTolerance::new(
    "timm staged vision encoder",
    1e-4,
    2e-4,
)
.on_backend(TestBackend::Cuda, 1e-4, 1.5e-1);

impl TimmBlockFamily {
    /// The family of the model built by the kit whose catalog contract is
    /// `contract`; `None` for a kit not in [`KIT_BLOCK_FAMILIES`].
    pub fn of_contract(contract: &str) -> Option<Self> {
        KIT_BLOCK_FAMILIES
            .iter()
            .find(|(c, _)| *c == contract)
            .map(|&(_, family)| family)
    }

    /// The family of the model `row`'s kit builds, among `kits` ([`row_kit`]).
    ///
    /// # Panics
    /// When no kit's catalog names `row`, or its kit is not in
    /// [`KIT_BLOCK_FAMILIES`].
    pub fn of_row(
        kits: &[Box<dyn ImageKitFactory>],
        row: &str,
    ) -> Self {
        let contract = row_kit(kits, row).catalog_contract();
        Self::of_contract(contract)
            .unwrap_or_else(|| panic!("{row}: its kit's contract `{contract}` has no block family"))
    }

    /// The family's tolerance against timm.
    pub const fn tolerance(self) -> &'static NamedTolerance {
        match self {
            Self::ConvNet => &TIMM_CONV_NET,
            Self::VisionEncoder => &TIMM_VISION_ENCODER,
            Self::StagedVisionEncoder => &TIMM_STAGED_VISION_ENCODER,
        }
    }
}

/// `row`'s build, resolved through its kit's factory.
#[cfg(feature = "checkpoints")]
pub fn resolve_row(
    row: &str,
    cache: &ResourceCache,
) -> bunsen::data::builds::BuildRef {
    let kits = bunsen::kits::images::classification::pretrained::image_kit_factories()
        .expect("the image kits' factories");
    row_kit(&kits, row)
        .resolve(row, cache)
        .unwrap_or_else(|e| panic!("resolve {row}: {e:#}"))
}

/// `row`'s model, its weights loaded under `policy`, and its card, through
/// its kit's factory.
#[cfg(feature = "checkpoints")]
pub fn load_row(
    row: &str,
    cache: &ResourceCache,
    device: &burn::tensor::Device,
    policy: bunsen::data::formats::LoadPolicy,
) -> (
    Box<dyn bunsen::kits::images::classification::driver::ImageClassifier>,
    bunsen::kits::images::support::card::ImageModelCard,
) {
    let kits = bunsen::kits::images::classification::pretrained::image_kit_factories()
        .expect("the image kits' factories");
    row_kit(&kits, row)
        .load(row, cache, device, policy)
        .unwrap_or_else(|e| panic!("load {row}: {e:#}"))
}

/// Each row's check: its model against its reference.
#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod checks;

#[cfg(test)]
mod tests {
    use bunsen::kits::images::classification::pretrained::image_kit_factories;
    use validation_support::segment;

    use super::*;

    /// Every row is a catalog row of some image kit, so a mistyped row fails
    /// here and not as another kit's lookup.
    #[test]
    fn test_every_row_has_a_kit() {
        let kits = image_kit_factories().unwrap();
        for row in ROWS {
            row_kit(&kits, row);
        }
    }

    /// Every kit has a block family, and every row resolves to one, through
    /// its kit.
    #[test]
    fn test_every_row_has_a_block_family() {
        let kits = image_kit_factories().unwrap();
        for kit in &kits {
            let contract = kit.catalog_contract();
            assert!(
                TimmBlockFamily::of_contract(contract).is_some(),
                "{contract}"
            );
        }
        assert_eq!(KIT_BLOCK_FAMILIES.len(), kits.len());
        for row in ROWS {
            TimmBlockFamily::of_row(&kits, row);
        }
    }

    /// Every row is in one family, and every row has its fixture, of
    /// [`IMAGES`] images, readable.
    #[test]
    fn test_fixture_integrity() {
        for row in ROWS {
            assert_eq!(
                FAMILIES
                    .iter()
                    .filter(|(rows, _)| rows.contains(row))
                    .count(),
                1,
                "{row}"
            );
            let fixture = read_fixture(row);
            assert_eq!(fixture.labels.len(), IMAGES, "{row}");
            assert_eq!(fixture.keys.len(), IMAGES, "{row}");
            assert_eq!(fixture.logits.len(), IMAGES * fixture.classes, "{row}");
            assert_eq!(fixture.pre_logits.len(), IMAGES * fixture.d, "{row}");
            assert_eq!(fixture.input_sha256.len(), 64, "{row}");
        }
    }

    /// Segments are distinct, as `cargo validate` needs them.
    #[test]
    fn test_segments_are_distinct() {
        let mut segments: Vec<_> = ROWS.iter().map(|r| segment(r)).collect();
        segments.sort();
        segments.dedup();
        assert_eq!(segments.len(), ROWS.len());
        assert_eq!(segment("timm/resnet50.a1_in1k"), "resnet50_a1_in1k");
    }
}
