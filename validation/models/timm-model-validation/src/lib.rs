//! # timm model validation
//!
//! bunsen's image kits against timm itself, on `ImageNet`'s validation
//! images. One crate for every timm family, parameterised by catalog row.
//! The `yolo_cls` kit's rows (`ultralytics/…`) are checked here too, against
//! the `ultralytics` package: their fixtures come from
//! `validation/tools/agpl/gen_ultralytics_cls_fixtures.py` (AGPL-3.0), in the
//! same form, from the same plan.
//!
//! The images are `ImageNet`'s own: the first [`IMAGES`] samples of the
//! validation set's first shard (`timm/imagenet-1k-validation`, from the
//! gated `timm/imagenet-1k-wds` mirror), pulled into the cache at run time
//! with the user's Hub token, never committed. What is committed is what
//! timm computes from them, per row, in `testdata/<segment>.safetensors`:
//! the logits and the pre-logits features, in float64 cast to float32, and,
//! in the file's metadata, the digest of the preprocessed input they were
//! computed from, the sample keys and their classes. timm's preprocessed
//! inputs themselves are pixels, and stay in the local cache
//! ([`inputs_path`]).
//!
//! ## Making the fixtures
//!
//! A fresh checkout runs two steps before the checks can run:
//!
//! 1. `cargo run -p timm-model-validation --features checkpoints --bin
//!    timm-fixture-plan > plan.json`: resolves each row through bunsen, fetches
//!    its checkpoint and the validation shard into the cache, and writes the
//!    plan: each row's checkpoint path, timm architecture, eval transform, and
//!    where its inputs and fixture go.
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
//! Per row (`models::<segment>`): bunsen's model, its card's transform the
//! plan's, on timm's preprocessed input (its digest the fixture's): its
//! logits and pooled features against timm's, and the same top class for
//! every image. bunsen's own preprocessing of the same images is held to
//! timm's input at a pixel tolerance, so a resize difference never hides in
//! the model check.

use std::path::{
    Path,
    PathBuf,
};

use bunsen::kits::images::support::transform::ImageEvalTransformConfig;
use bunsen_fetch::sha256_of_bytes;
use validation_support::{
    concat_rows,
    segment,
};

/// The `test => "row"` pairs of [`TORCHVISION_ROWS`]:
/// `torchvision_rows!(check)` writes a test of each row
/// ([`validation_support::row_tests!`]).
macro_rules! torchvision_rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            resnet18 => "torchvision/resnet18",
            resnet50 => "torchvision/resnet50",
        );
    };
}
torchvision_rows!(
    /// The torchvision rows.
    pub const TORCHVISION_ROWS
);

/// The `test => "row"` pairs of [`HUB_ROWS`]: `hub_rows!(check)` writes a
/// test of each row ([`validation_support::row_tests!`]).
macro_rules! hub_rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            resnet18_a1_in1k => "timm/resnet18.a1_in1k",
            resnet26_bt_in1k => "timm/resnet26.bt_in1k",
            resnet50_a1_in1k => "timm/resnet50.a1_in1k",
            resnet101_tv2_in1k => "timm/resnet101.tv2_in1k",
            resnet50_gn_a1h_in1k => "timm/resnet50_gn.a1h_in1k",
            resnext50_32x4d_a1h_in1k => "timm/resnext50_32x4d.a1h_in1k",
            wide_resnet50_2_racm_in1k => "timm/wide_resnet50_2.racm_in1k",
            resnet50d_a1_in1k => "timm/resnet50d.a1_in1k",
            resnet26t_ra2_in1k => "timm/resnet26t.ra2_in1k",
            resnet50s_gluon_in1k => "timm/resnet50s.gluon_in1k",
            seresnet50_a1_in1k => "timm/seresnet50.a1_in1k",
            ecaresnet50d_miil_in1k => "timm/ecaresnet50d.miil_in1k",
            resnetblur50_bt_in1k => "timm/resnetblur50.bt_in1k",
            resnetaa50_a1h_in1k => "timm/resnetaa50.a1h_in1k",
            seresnextaa101d_32x8d_sw_in12k_ft_in1k_288 => "timm/seresnextaa101d_32x8d.sw_in12k_ft_in1k_288",
            resnetrs50_tf_in1k => "timm/resnetrs50.tf_in1k",
            resnetaa50d_sw_in12k => "timm/resnetaa50d.sw_in12k",
            vit_base_patch16_224_augreg2_in21k_ft_in1k => "timm/vit_base_patch16_224.augreg2_in21k_ft_in1k",
            vit_small_patch16_224_augreg_in21k => "timm/vit_small_patch16_224.augreg_in21k",
            vit_base_patch16_224_miil_in21k => "timm/vit_base_patch16_224_miil.in21k",
            vit_base_patch16_384_augreg_in21k_ft_in1k => "timm/vit_base_patch16_384.augreg_in21k_ft_in1k",
            vit_base_patch32_clip_224_laion400m_e32 => "timm/vit_base_patch32_clip_224.laion400m_e32",
            vit_small_patch16_224_dino => "timm/vit_small_patch16_224.dino",
            vit_base_patch32_clip_224_openai => "timm/vit_base_patch32_clip_224.openai",
            flexivit_small_1200ep_in1k => "timm/flexivit_small.1200ep_in1k",
            vit_little_patch16_reg1_gap_256_sbb_in12k => "timm/vit_little_patch16_reg1_gap_256.sbb_in12k",
            vit_small_patch14_reg4_dinov2_lvd142m => "timm/vit_small_patch14_reg4_dinov2.lvd142m",
            vit_xsmall_patch16_clip_224_tinyclip_yfcc15m => "timm/vit_xsmall_patch16_clip_224.tinyclip_yfcc15m",
            vit_base_patch32_siglip_gap_256_v2_webli => "timm/vit_base_patch32_siglip_gap_256.v2_webli",
            vit_base_patch16_radio_v3_c_radio => "timm/vit_base_patch16_radio_v3.c_radio",
            eva_large_patch14_196_in22k_ft_in1k => "timm/eva_large_patch14_196.in22k_ft_in1k",
            vit_base_patch16_rpn_224_sw_in1k => "timm/vit_base_patch16_rpn_224.sw_in1k",
            vit_base_patch16_siglip_224_webli => "timm/vit_base_patch16_siglip_224.webli",
            vit_base_patch32_siglip_256_v2_webli => "timm/vit_base_patch32_siglip_256.v2_webli",
            aimv2_large_patch14_224_apple_pt => "timm/aimv2_large_patch14_224.apple_pt",
            vit_giant_patch14_dinov2_lvd142m => "timm/vit_giant_patch14_dinov2.lvd142m",
            beit3_base_patch16_224_in22k_ft_in1k => "timm/beit3_base_patch16_224.in22k_ft_in1k",
            vit_small_r26_s32_224_augreg_in21k_ft_in1k => "timm/vit_small_r26_s32_224.augreg_in21k_ft_in1k",
            vit_base_r50_s16_384_orig_in21k_ft_in1k => "timm/vit_base_r50_s16_384.orig_in21k_ft_in1k",
            vit_tiny_r_s16_p8_224_augreg_in21k => "timm/vit_tiny_r_s16_p8_224.augreg_in21k",
            regnetx_002_pycls_in1k => "timm/regnetx_002.pycls_in1k",
            regnety_032_ra_in1k => "timm/regnety_032.ra_in1k",
            regnety_008_tv_tv2_in1k => "timm/regnety_008_tv.tv2_in1k",
            regnety_120_sw_in12k => "timm/regnety_120.sw_in12k",
            regnety_320_seer => "timm/regnety_320.seer",
            regnety_160_swag_ft_in1k => "timm/regnety_160.swag_ft_in1k",
            regnetv_040_ra3_in1k => "timm/regnetv_040.ra3_in1k",
            regnetv_064_ra3_in1k => "timm/regnetv_064.ra3_in1k",
            regnetz_040_ra3_in1k => "timm/regnetz_040.ra3_in1k",
            regnetz_040_h_ra3_in1k => "timm/regnetz_040_h.ra3_in1k",
            resnetv2_50x1_bit_goog_in21k_ft_in1k => "timm/resnetv2_50x1_bit.goog_in21k_ft_in1k",
            resnetv2_50x1_bit_goog_in21k => "timm/resnetv2_50x1_bit.goog_in21k",
            resnetv2_50_a1h_in1k => "timm/resnetv2_50.a1h_in1k",
            resnetv2_18d_ra4_e3600_r224_in1k => "timm/resnetv2_18d.ra4_e3600_r224_in1k",
            resnetv2_50d_gn_ah_in1k => "timm/resnetv2_50d_gn.ah_in1k",
            resnetv2_50d_evos_ah_in1k => "timm/resnetv2_50d_evos.ah_in1k",
            res2net50_26w_4s_in1k => "timm/res2net50_26w_4s.in1k",
            res2next50_in1k => "timm/res2next50.in1k",
            res2net50d_in1k => "timm/res2net50d.in1k",
            resnest14d_gluon_in1k => "timm/resnest14d.gluon_in1k",
            resnest50d_in1k => "timm/resnest50d.in1k",
            resnest50d_4s2x40d_in1k => "timm/resnest50d_4s2x40d.in1k",
            resnest50d_1s4x24d_in1k => "timm/resnest50d_1s4x24d.in1k",
            skresnet18_ra_in1k => "timm/skresnet18.ra_in1k",
            skresnet34_ra_in1k => "timm/skresnet34.ra_in1k",
            skresnext50_32x4d_ra_in1k => "timm/skresnext50_32x4d.ra_in1k",
            deit_small_patch16_224_fb_in1k => "timm/deit_small_patch16_224.fb_in1k",
            deit_base_distilled_patch16_224_fb_in1k => "timm/deit_base_distilled_patch16_224.fb_in1k",
            deit3_small_patch16_224_fb_in1k => "timm/deit3_small_patch16_224.fb_in1k",
            beit_base_patch16_224_in22k_ft_in22k_in1k => "timm/beit_base_patch16_224.in22k_ft_in22k_in1k",
            beit_base_patch16_384_in22k_ft_in22k_in1k => "timm/beit_base_patch16_384.in22k_ft_in22k_in1k",
            beitv2_base_patch16_224_in1k_ft_in22k_in1k => "timm/beitv2_base_patch16_224.in1k_ft_in22k_in1k",
            cait_xxs24_224_fb_dist_in1k => "timm/cait_xxs24_224.fb_dist_in1k",
            cait_xs24_384_fb_dist_in1k => "timm/cait_xs24_384.fb_dist_in1k",
            cait_s24_224_fb_dist_in1k => "timm/cait_s24_224.fb_dist_in1k",
            xcit_nano_12_p16_224_fb_in1k => "timm/xcit_nano_12_p16_224.fb_in1k",
            xcit_tiny_12_p8_224_fb_dist_in1k => "timm/xcit_tiny_12_p8_224.fb_dist_in1k",
            xcit_small_24_p16_384_fb_dist_in1k => "timm/xcit_small_24_p16_384.fb_dist_in1k",
            swin_tiny_patch4_window7_224_ms_in1k => "timm/swin_tiny_patch4_window7_224.ms_in1k",
            swin_base_patch4_window12_384_ms_in22k_ft_in1k => "timm/swin_base_patch4_window12_384.ms_in22k_ft_in1k",
            swin_s3_tiny_224_ms_in1k => "timm/swin_s3_tiny_224.ms_in1k",
            swinv2_tiny_window8_256_ms_in1k => "timm/swinv2_tiny_window8_256.ms_in1k",
            swinv2_tiny_window16_256_ms_in1k => "timm/swinv2_tiny_window16_256.ms_in1k",
            swinv2_base_window12to16_192to256_ms_in22k_ft_in1k => "timm/swinv2_base_window12to16_192to256.ms_in22k_ft_in1k",
        );
    };
}
hub_rows!(
    /// The timm hub rows.
    pub const HUB_ROWS
);

/// The `test => "row"` pairs of [`ULTRALYTICS_ROWS`]:
/// `ultralytics_rows!(check)` writes a test of each row
/// ([`validation_support::row_tests!`]).
#[macro_export]
macro_rules! ultralytics_rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            yolov8n_cls => "ultralytics/yolov8n-cls",
            yolov8s_cls => "ultralytics/yolov8s-cls",
            yolov8m_cls => "ultralytics/yolov8m-cls",
            yolov8l_cls => "ultralytics/yolov8l-cls",
            yolov8x_cls => "ultralytics/yolov8x-cls",
            yolo11n_cls => "ultralytics/yolo11n-cls",
            yolo11s_cls => "ultralytics/yolo11s-cls",
            yolo11m_cls => "ultralytics/yolo11m-cls",
            yolo11l_cls => "ultralytics/yolo11l-cls",
            yolo11x_cls => "ultralytics/yolo11x-cls",
            yolo26n_cls => "ultralytics/yolo26n-cls",
            yolo26s_cls => "ultralytics/yolo26s-cls",
            yolo26m_cls => "ultralytics/yolo26m-cls",
            yolo26l_cls => "ultralytics/yolo26l-cls",
            yolo26x_cls => "ultralytics/yolo26x-cls",
        );
    };
}
ultralytics_rows!(
    /// The Ultralytics rows, the `yolo_cls` kit's.
    pub const ULTRALYTICS_ROWS
);

/// The rows with committed fixtures, by bunsen's row name: the
/// [`TORCHVISION_ROWS`], the [`HUB_ROWS`] and the [`ULTRALYTICS_ROWS`].
pub const ROWS: &[&str] = &concat_rows::<
    { TORCHVISION_ROWS.len() + HUB_ROWS.len() + ULTRALYTICS_ROWS.len() },
>(&[TORCHVISION_ROWS, HUB_ROWS, ULTRALYTICS_ROWS]);

/// How many validation images a fixture covers: the first of the shard.
pub const IMAGES: usize = 8;

/// A row's committed fixture.
pub fn fixture_path(row: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("testdata")
        .join(format!("{}.safetensors", segment(row)))
}

/// The key of an eval transform's preprocessed inputs: the first 16 hex
/// digits of the SHA-256 of its JSON, its unset fields left out
/// ([`config_key`](validation_support::config_key)). Rows of one transform
/// share inputs.
pub fn input_key(transform: &ImageEvalTransformConfig) -> String {
    validation_support::config_key(transform)
}

/// Where the preprocessed inputs of `key` are kept, in the cache's data
/// directory: local, never committed.
pub fn inputs_path(
    cache: &bunsen::data::resources::ResourceCache,
    key: &str,
) -> PathBuf {
    cache
        .disk()
        .data_path(&["validation", "timm"], format!("inputs-{key}.safetensors"))
}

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

/// A tensor of a safetensors file as `f32`s, with its shape.
fn f32_tensor(
    file: &safetensors::SafeTensors<'_>,
    name: &str,
    path: &Path,
) -> (Vec<f32>, Vec<usize>) {
    let view = file
        .tensor(name)
        .unwrap_or_else(|e| panic!("{}: {name}: {e}", path.display()));
    assert_eq!(
        view.dtype(),
        safetensors::Dtype::F32,
        "{}: {name}",
        path.display()
    );
    let values = view
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    (values, view.shape().to_vec())
}

/// A safetensors file's `__metadata__` entry `key`.
fn metadata(
    bytes: &[u8],
    key: &str,
    path: &Path,
) -> String {
    let (_, header) = safetensors::SafeTensors::read_metadata(bytes)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    header
        .metadata()
        .as_ref()
        .and_then(|m| m.get(key).cloned())
        .unwrap_or_else(|| panic!("{}: no metadata {key}", path.display()))
}

/// Reads a row's committed fixture.
///
/// # Panics
/// When it is missing or malformed.
pub fn read_fixture(row: &str) -> RowFixture {
    let path = fixture_path(row);
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let file = safetensors::SafeTensors::deserialize(&bytes)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let (logits, logits_shape) = f32_tensor(&file, "logits", &path);
    let (pre_logits, pre_shape) = f32_tensor(&file, "pre_logits", &path);
    let list = |key: &str| -> Vec<String> {
        serde_json::from_str(&metadata(&bytes, key, &path))
            .unwrap_or_else(|e| panic!("{}: {key}: {e}", path.display()))
    };
    assert_eq!(metadata(&bytes, "row", &path), row, "{}", path.display());
    RowFixture {
        logits,
        classes: logits_shape[1],
        pre_logits,
        d: pre_shape[1],
        input_key: metadata(&bytes, "input_key", &path),
        input_sha256: metadata(&bytes, "input_sha256", &path),
        labels: list("labels")
            .iter()
            .map(|c| c.parse().expect("a class index"))
            .collect(),
        keys: list("keys"),
    }
}

/// Reads preprocessed inputs, `[IMAGES, channels, height, width]`, and the
/// SHA-256 of their float32 bytes.
///
/// # Panics
/// When the file is missing (with how to make it) or malformed.
pub fn read_inputs(path: &Path) -> (Vec<f32>, [usize; 4], String) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| {
        panic!(
            "{}: {e}: the preprocessed inputs are made locally: run \
             `timm-fixture-plan`, then `validation/tools/gen_timm_fixtures.py` \
             (the crate's docs)",
            path.display()
        )
    });
    let file = safetensors::SafeTensors::deserialize(&bytes)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let view = file.tensor("inputs").expect("an inputs tensor");
    let shape: [usize; 4] = view.shape().try_into().expect("a 4D batch");
    let sha = sha256_of_bytes(view.data());
    let (values, _) = f32_tensor(&file, "inputs", path);
    (values, shape, sha)
}

pub use validation_support::weights_cache;

/// The validation shard's path, fetched into the cache's data directory with
/// the user's Hub token.
///
/// # Panics
/// When the shard cannot be fetched: an account that has not accepted
/// `ImageNet`'s terms, say.
#[cfg(feature = "checkpoints")]
pub fn validation_shard(cache: &bunsen::data::resources::ResourceCache) -> PathBuf {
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
    kits: &'k [Box<dyn bunsen::kits::images::classification::pretrained::ImageKitFactory>],
    row: &str,
) -> &'k dyn bunsen::kits::images::classification::pretrained::ImageKitFactory {
    kits.iter()
        .find(|kit| {
            kit.lookup(row)
                .is_ok_and(|(provider, _)| provider == "catalog")
        })
        .unwrap_or_else(|| panic!("no image kit's catalog has {row}"))
        .as_ref()
}

/// `row`'s build, resolved through its kit's factory.
#[cfg(feature = "checkpoints")]
pub fn resolve_row(
    row: &str,
    cache: &bunsen::data::resources::ResourceCache,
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
    cache: &bunsen::data::resources::ResourceCache,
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

#[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
mod models;

#[cfg(test)]
mod tests {
    use super::*;

    /// Every row is a catalog row of some image kit, so a mistyped row fails
    /// here and not as another kit's lookup.
    #[test]
    fn test_every_row_has_a_kit() {
        let kits = bunsen::kits::images::classification::pretrained::image_kit_factories().unwrap();
        for row in ROWS {
            row_kit(&kits, row);
        }
    }

    /// Every row has its fixture, of [`IMAGES`] images, readable.
    #[test]
    fn test_fixture_integrity() {
        for row in ROWS {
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
