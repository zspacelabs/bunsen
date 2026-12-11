//! Each row's model against timm's, on `ImageNet`'s validation images.

use bunsen::{
    data::{
        datasets::try_read_webdataset,
        formats::LoadPolicy,
    },
    kits::images::support::eval::try_eval_input,
    support::{
        images::try_decode_image,
        testing::{
            NamedTolerance,
            TestBackend,
            guarded_performance_device,
        },
    },
};
use burn::{
    Tensor,
    tensor::{
        DType,
        Device,
        FloatDType,
        TensorData,
    },
};

use super::*;

/// How far bunsen's float32 (on wgpu) may be from timm's float64, per
/// value: `|bunsen - timm| <= absolute + relative * |timm|`. Measured on the
/// rows (2026-11-26): at most 2.7e-4 on an `ImageNet`-1k logit
/// (`beit3_base_patch16_224.in22k_ft_in1k`, where timm's own float32 is
/// 1.2e-4 from its float64; a `ResNet`'s at most 3.4e-5) and 2.7e-4 on an
/// `ImageNet`-12k one, whose logits are larger (`resnetaa50d.sw_in12k`);
/// 1.9e-4 on a feature (`flexivit_small.1200ep_in1k`; a `ResNet`'s at most
/// 2.6e-5). The absolute `2e-4` is twice timm's own float32 error there:
/// timm's float32 is 9.3e-5 from its float64 on that row's features, on the
/// CPU, and a GPU sums in another order; the relative is `1e-4`.
///
/// On CUDA, whose TF32 matmuls round differently: relative `1e-4` and
/// absolute `2e-2`, about twice its largest error in validation's cuda f32
/// pass (5.1e-3, a `ResNet`'s logit).
const TIMM: NamedTolerance =
    NamedTolerance::new("timm", 1e-4, 2e-4).on_backend(TestBackend::Cuda, 1e-4, 2e-2);

/// How far bunsen's own preprocessing may be from timm's input, on average
/// over every value, in normalised units: `image`'s resize against `PIL`'s.
/// Measured on the rows (2026-11-24): 0.0028 to 0.0034.
const PREPROCESS_MEAN_ABS: f32 = 0.01;

/// The largest `|a - b|`, and whether every value is within [`TIMM`] on
/// `device`'s backend; a NaN on either side is a miss, and the largest
/// difference infinite.
fn compare(
    what: &str,
    actual: &[f32],
    expected: &[f32],
    device: &Device,
) {
    let (rel, abs) = TIMM.rel_abs_on(TestBackend::of(device));
    let (rel, abs) = (rel as f32, abs as f32);
    assert_eq!(actual.len(), expected.len(), "{what}: lengths");
    let mut worst = 0f32;
    let mut misses = 0usize;
    for (a, e) in actual.iter().zip(expected) {
        let d = (a - e).abs();
        if d.is_nan() {
            worst = f32::INFINITY;
            misses += 1;
            continue;
        }
        worst = worst.max(d);
        if d > abs + rel * e.abs() {
            misses += 1;
        }
    }
    println!("{what}: max |bunsen - timm| = {worst:.3e}");
    assert_eq!(
        misses, 0,
        "{what}: {misses} values out of {} (max {worst:.3e})",
        TIMM.name
    );
}

/// The top class of each row of `[n, classes]` values.
fn top1(
    values: &[f32],
    classes: usize,
) -> Vec<usize> {
    values
        .chunks_exact(classes)
        .map(|row| {
            row.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0
        })
        .collect()
}

/// A tensor's values as `f32`s.
fn host<const D: usize>(x: Tensor<D>) -> Vec<f32> {
    x.into_data()
        .convert::<f32>()
        .try_into_vec::<f32>()
        .unwrap()
}

/// `row`'s model, its weights loaded in f32 at least, against its fixture.
fn check_row(row: &str) {
    let (device, _memory) = guarded_performance_device();
    let fixture = read_fixture(row);
    let cache = weights_cache();
    let (model, card) = load_row(
        row,
        &cache,
        &device,
        LoadPolicy::min_precision(FloatDType::F32),
    );
    let card = &card;
    let key = input_key(&card.transform);
    assert_eq!(
        key, fixture.input_key,
        "{row}: the card's transform is the fixture's"
    );

    let (inputs, shape, sha) = read_inputs(&inputs_path(&cache, &key));
    assert_eq!(
        sha, fixture.input_sha256,
        "{row}: the local inputs are the fixture's"
    );
    let images = Tensor::<4>::from_data(TensorData::new(inputs.clone(), shape), &device);

    let logits = host(model.forward_logits(images.clone()));
    compare(&format!("{row} logits"), &logits, &fixture.logits, &device);
    compare(
        &format!("{row} pre-logits"),
        &host(model.forward_pooled(images)),
        &fixture.pre_logits,
        &device,
    );
    let ours = top1(&logits, fixture.classes);
    assert_eq!(ours, top1(&fixture.logits, fixture.classes), "{row}: top-1");
    // The shard's labels are `ImageNet`-1k classes: another head's top-1
    // agrees with timm's, but isn't scored against them.
    if fixture.classes == 1000 {
        let correct = ours
            .iter()
            .zip(&fixture.labels)
            .filter(|(a, b)| a == b)
            .count();
        println!("{row}: {correct}/{IMAGES} top-1 correct against the labels");
    }

    // bunsen's own preprocessing of the same images, against timm's input.
    let samples = try_read_webdataset(
        &validation_shard(&cache),
        Some(&["jpg", "cls"]),
        Some(IMAGES),
    )
    .expect("read the shard");
    assert_eq!(
        samples.iter().map(|s| s.key.as_str()).collect::<Vec<_>>(),
        fixture.keys,
        "{row}: the shard's first samples are the fixture's"
    );
    let ours: Vec<Tensor<3>> = samples
        .iter()
        .map(|s| {
            let image = try_decode_image(s.field("jpg").unwrap()).expect("decode");
            try_eval_input(&card.transform, &image, &device).expect("bunsen's eval input")
        })
        .collect();
    let ours = host(Tensor::stack::<4>(ours, 0).cast(DType::F32));
    let mean_abs = ours
        .iter()
        .zip(&inputs)
        .map(|(a, b)| (a - b).abs())
        .sum::<f32>()
        / ours.len() as f32;
    println!("{row}: bunsen's preprocessing, mean |bunsen - timm| = {mean_abs:.4}");
    assert!(
        mean_abs < PREPROCESS_MEAN_ABS,
        "{row}: bunsen's preprocessing is {mean_abs} from timm's on average"
    );
}

/// The torchvision rows.
mod torchvision {
    use super::*;

    #[test]
    #[serial_test::serial]
    fn resnet18() {
        check_row("torchvision/resnet18");
    }

    #[test]
    #[serial_test::serial]
    fn resnet50() {
        check_row("torchvision/resnet50");
    }
}

/// The timm hub rows.
mod timm {
    use super::*;

    #[test]
    #[serial_test::serial]
    fn resnet18_a1_in1k() {
        check_row("timm/resnet18.a1_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn resnet26_bt_in1k() {
        check_row("timm/resnet26.bt_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn resnet50_a1_in1k() {
        check_row("timm/resnet50.a1_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn resnet101_tv2_in1k() {
        check_row("timm/resnet101.tv2_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn resnet50_gn_a1h_in1k() {
        check_row("timm/resnet50_gn.a1h_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn resnext50_32x4d_a1h_in1k() {
        check_row("timm/resnext50_32x4d.a1h_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn wide_resnet50_2_racm_in1k() {
        check_row("timm/wide_resnet50_2.racm_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn resnet50d_a1_in1k() {
        check_row("timm/resnet50d.a1_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn resnet26t_ra2_in1k() {
        check_row("timm/resnet26t.ra2_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn resnet50s_gluon_in1k() {
        check_row("timm/resnet50s.gluon_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn seresnet50_a1_in1k() {
        check_row("timm/seresnet50.a1_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn ecaresnet50d_miil_in1k() {
        check_row("timm/ecaresnet50d.miil_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn resnetblur50_bt_in1k() {
        check_row("timm/resnetblur50.bt_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn resnetaa50_a1h_in1k() {
        check_row("timm/resnetaa50.a1h_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn seresnextaa101d_32x8d_sw_in12k_ft_in1k_288() {
        check_row("timm/seresnextaa101d_32x8d.sw_in12k_ft_in1k_288");
    }

    #[test]
    #[serial_test::serial]
    fn resnetrs50_tf_in1k() {
        check_row("timm/resnetrs50.tf_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn resnetaa50d_sw_in12k() {
        check_row("timm/resnetaa50d.sw_in12k");
    }

    #[test]
    #[serial_test::serial]
    fn vit_base_patch16_224_augreg2_in21k_ft_in1k() {
        check_row("timm/vit_base_patch16_224.augreg2_in21k_ft_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn vit_small_patch16_224_augreg_in21k() {
        check_row("timm/vit_small_patch16_224.augreg_in21k");
    }

    #[test]
    #[serial_test::serial]
    fn vit_base_patch16_224_miil_in21k() {
        check_row("timm/vit_base_patch16_224_miil.in21k");
    }

    #[test]
    #[serial_test::serial]
    fn vit_base_patch16_384_augreg_in21k_ft_in1k() {
        check_row("timm/vit_base_patch16_384.augreg_in21k_ft_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn vit_base_patch32_clip_224_laion400m_e32() {
        check_row("timm/vit_base_patch32_clip_224.laion400m_e32");
    }

    #[test]
    #[serial_test::serial]
    fn vit_small_patch16_224_dino() {
        check_row("timm/vit_small_patch16_224.dino");
    }

    #[test]
    #[serial_test::serial]
    fn vit_base_patch32_clip_224_openai() {
        check_row("timm/vit_base_patch32_clip_224.openai");
    }

    #[test]
    #[serial_test::serial]
    fn flexivit_small_1200ep_in1k() {
        check_row("timm/flexivit_small.1200ep_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn vit_little_patch16_reg1_gap_256_sbb_in12k() {
        check_row("timm/vit_little_patch16_reg1_gap_256.sbb_in12k");
    }

    #[test]
    #[serial_test::serial]
    fn vit_small_patch14_reg4_dinov2_lvd142m() {
        check_row("timm/vit_small_patch14_reg4_dinov2.lvd142m");
    }

    #[test]
    #[serial_test::serial]
    fn vit_xsmall_patch16_clip_224_tinyclip_yfcc15m() {
        check_row("timm/vit_xsmall_patch16_clip_224.tinyclip_yfcc15m");
    }

    #[test]
    #[serial_test::serial]
    fn vit_base_patch32_siglip_gap_256_v2_webli() {
        check_row("timm/vit_base_patch32_siglip_gap_256.v2_webli");
    }

    #[test]
    #[serial_test::serial]
    fn vit_base_patch16_radio_v3_c_radio() {
        check_row("timm/vit_base_patch16_radio_v3.c_radio");
    }

    #[test]
    #[serial_test::serial]
    fn eva_large_patch14_196_in22k_ft_in1k() {
        check_row("timm/eva_large_patch14_196.in22k_ft_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn vit_base_patch16_rpn_224_sw_in1k() {
        check_row("timm/vit_base_patch16_rpn_224.sw_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn vit_base_patch16_siglip_224_webli() {
        check_row("timm/vit_base_patch16_siglip_224.webli");
    }

    #[test]
    #[serial_test::serial]
    fn vit_base_patch32_siglip_256_v2_webli() {
        check_row("timm/vit_base_patch32_siglip_256.v2_webli");
    }

    #[test]
    #[serial_test::serial]
    fn aimv2_large_patch14_224_apple_pt() {
        check_row("timm/aimv2_large_patch14_224.apple_pt");
    }

    #[test]
    #[serial_test::serial]
    fn vit_giant_patch14_dinov2_lvd142m() {
        check_row("timm/vit_giant_patch14_dinov2.lvd142m");
    }

    #[test]
    #[serial_test::serial]
    fn beit3_base_patch16_224_in22k_ft_in1k() {
        check_row("timm/beit3_base_patch16_224.in22k_ft_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn vit_small_r26_s32_224_augreg_in21k_ft_in1k() {
        check_row("timm/vit_small_r26_s32_224.augreg_in21k_ft_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn vit_base_r50_s16_384_orig_in21k_ft_in1k() {
        check_row("timm/vit_base_r50_s16_384.orig_in21k_ft_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn vit_tiny_r_s16_p8_224_augreg_in21k() {
        check_row("timm/vit_tiny_r_s16_p8_224.augreg_in21k");
    }

    #[test]
    #[serial_test::serial]
    fn regnetx_002_pycls_in1k() {
        check_row("timm/regnetx_002.pycls_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn regnety_032_ra_in1k() {
        check_row("timm/regnety_032.ra_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn regnety_008_tv_tv2_in1k() {
        check_row("timm/regnety_008_tv.tv2_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn regnety_120_sw_in12k() {
        check_row("timm/regnety_120.sw_in12k");
    }

    #[test]
    #[serial_test::serial]
    fn regnety_320_seer() {
        check_row("timm/regnety_320.seer");
    }

    #[test]
    #[serial_test::serial]
    fn regnety_160_swag_ft_in1k() {
        check_row("timm/regnety_160.swag_ft_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn regnetv_040_ra3_in1k() {
        check_row("timm/regnetv_040.ra3_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn regnetv_064_ra3_in1k() {
        check_row("timm/regnetv_064.ra3_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn regnetz_040_ra3_in1k() {
        check_row("timm/regnetz_040.ra3_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn regnetz_040_h_ra3_in1k() {
        check_row("timm/regnetz_040_h.ra3_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn resnetv2_50x1_bit_goog_in21k_ft_in1k() {
        check_row("timm/resnetv2_50x1_bit.goog_in21k_ft_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn resnetv2_50x1_bit_goog_in21k() {
        check_row("timm/resnetv2_50x1_bit.goog_in21k");
    }

    #[test]
    #[serial_test::serial]
    fn resnetv2_50_a1h_in1k() {
        check_row("timm/resnetv2_50.a1h_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn resnetv2_18d_ra4_e3600_r224_in1k() {
        check_row("timm/resnetv2_18d.ra4_e3600_r224_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn resnetv2_50d_gn_ah_in1k() {
        check_row("timm/resnetv2_50d_gn.ah_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn resnetv2_50d_evos_ah_in1k() {
        check_row("timm/resnetv2_50d_evos.ah_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn res2net50_26w_4s_in1k() {
        check_row("timm/res2net50_26w_4s.in1k");
    }

    #[test]
    #[serial_test::serial]
    fn res2next50_in1k() {
        check_row("timm/res2next50.in1k");
    }

    #[test]
    #[serial_test::serial]
    fn res2net50d_in1k() {
        check_row("timm/res2net50d.in1k");
    }

    #[test]
    #[serial_test::serial]
    fn resnest14d_gluon_in1k() {
        check_row("timm/resnest14d.gluon_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn resnest50d_in1k() {
        check_row("timm/resnest50d.in1k");
    }

    #[test]
    #[serial_test::serial]
    fn resnest50d_4s2x40d_in1k() {
        check_row("timm/resnest50d_4s2x40d.in1k");
    }

    #[test]
    #[serial_test::serial]
    fn resnest50d_1s4x24d_in1k() {
        check_row("timm/resnest50d_1s4x24d.in1k");
    }

    #[test]
    #[serial_test::serial]
    fn skresnet18_ra_in1k() {
        check_row("timm/skresnet18.ra_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn skresnet34_ra_in1k() {
        check_row("timm/skresnet34.ra_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn skresnext50_32x4d_ra_in1k() {
        check_row("timm/skresnext50_32x4d.ra_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn deit_small_patch16_224_fb_in1k() {
        check_row("timm/deit_small_patch16_224.fb_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn deit_base_distilled_patch16_224_fb_in1k() {
        check_row("timm/deit_base_distilled_patch16_224.fb_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn deit3_small_patch16_224_fb_in1k() {
        check_row("timm/deit3_small_patch16_224.fb_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn beit_base_patch16_224_in22k_ft_in22k_in1k() {
        check_row("timm/beit_base_patch16_224.in22k_ft_in22k_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn beit_base_patch16_384_in22k_ft_in22k_in1k() {
        check_row("timm/beit_base_patch16_384.in22k_ft_in22k_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn beitv2_base_patch16_224_in1k_ft_in22k_in1k() {
        check_row("timm/beitv2_base_patch16_224.in1k_ft_in22k_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn cait_xxs24_224_fb_dist_in1k() {
        check_row("timm/cait_xxs24_224.fb_dist_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn cait_xs24_384_fb_dist_in1k() {
        check_row("timm/cait_xs24_384.fb_dist_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn cait_s24_224_fb_dist_in1k() {
        check_row("timm/cait_s24_224.fb_dist_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn xcit_nano_12_p16_224_fb_in1k() {
        check_row("timm/xcit_nano_12_p16_224.fb_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn xcit_tiny_12_p8_224_fb_dist_in1k() {
        check_row("timm/xcit_tiny_12_p8_224.fb_dist_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn xcit_small_24_p16_384_fb_dist_in1k() {
        check_row("timm/xcit_small_24_p16_384.fb_dist_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn swin_tiny_patch4_window7_224_ms_in1k() {
        check_row("timm/swin_tiny_patch4_window7_224.ms_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn swin_base_patch4_window12_384_ms_in22k_ft_in1k() {
        check_row("timm/swin_base_patch4_window12_384.ms_in22k_ft_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn swin_s3_tiny_224_ms_in1k() {
        check_row("timm/swin_s3_tiny_224.ms_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn swinv2_tiny_window8_256_ms_in1k() {
        check_row("timm/swinv2_tiny_window8_256.ms_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn swinv2_tiny_window16_256_ms_in1k() {
        check_row("timm/swinv2_tiny_window16_256.ms_in1k");
    }

    #[test]
    #[serial_test::serial]
    fn swinv2_base_window12to16_192to256_ms_in22k_ft_in1k() {
        check_row("timm/swinv2_base_window12to16_192to256.ms_in22k_ft_in1k");
    }
}

/// The Ultralytics rows, against the `ultralytics` package.
mod ultralytics {
    use super::*;

    #[test]
    #[serial_test::serial]
    fn yolov8n_cls() {
        check_row("ultralytics/yolov8n-cls");
    }

    #[test]
    #[serial_test::serial]
    fn yolov8s_cls() {
        check_row("ultralytics/yolov8s-cls");
    }

    #[test]
    #[serial_test::serial]
    fn yolov8m_cls() {
        check_row("ultralytics/yolov8m-cls");
    }

    #[test]
    #[serial_test::serial]
    fn yolov8l_cls() {
        check_row("ultralytics/yolov8l-cls");
    }

    #[test]
    #[serial_test::serial]
    fn yolov8x_cls() {
        check_row("ultralytics/yolov8x-cls");
    }

    #[test]
    #[serial_test::serial]
    fn yolo11n_cls() {
        check_row("ultralytics/yolo11n-cls");
    }

    #[test]
    #[serial_test::serial]
    fn yolo11s_cls() {
        check_row("ultralytics/yolo11s-cls");
    }

    #[test]
    #[serial_test::serial]
    fn yolo11m_cls() {
        check_row("ultralytics/yolo11m-cls");
    }

    #[test]
    #[serial_test::serial]
    fn yolo11l_cls() {
        check_row("ultralytics/yolo11l-cls");
    }

    #[test]
    #[serial_test::serial]
    fn yolo11x_cls() {
        check_row("ultralytics/yolo11x-cls");
    }

    #[test]
    #[serial_test::serial]
    fn yolo26n_cls() {
        check_row("ultralytics/yolo26n-cls");
    }

    #[test]
    #[serial_test::serial]
    fn yolo26s_cls() {
        check_row("ultralytics/yolo26s-cls");
    }

    #[test]
    #[serial_test::serial]
    fn yolo26m_cls() {
        check_row("ultralytics/yolo26m-cls");
    }

    #[test]
    #[serial_test::serial]
    fn yolo26l_cls() {
        check_row("ultralytics/yolo26l-cls");
    }

    #[test]
    #[serial_test::serial]
    fn yolo26x_cls() {
        check_row("ultralytics/yolo26x-cls");
    }
}
