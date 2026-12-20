//! bunsen's prompt and float32 logits against `qwen_tts`' float32, over
//! every request's take, dictated upstream's greedy codes.

use bunsen::support::testing::{
    NamedBound,
    TestBackend,
};

use super::*;
use crate::qwen3_tts::qwen3_tts::fixtures::{
    REFERENCE,
    REQUESTS,
    SAMPLE_STRIDE,
};

/// The reference margin (top-1 minus top-2) under which two float32
/// implementations may pick either id.
///
/// On CUDA, whose TF32 matmuls round differently: `2e-1`, about four times the
/// largest top-8 logit error in validation's cuda f32 pass (3.7e-2): two such
/// errors close a margin twice as wide, and this is twice that.
pub const NEAR_TIE: NamedBound =
    NamedBound::new("near tie", 0.02).on_backend(TestBackend::Cuda, 2e-1);

/// The most a top-8 logit may stray from the reference's. Measured: at most
/// 1.1e-4 on wgpu, the predictor's.
///
/// On CUDA, whose TF32 matmuls round differently: `8e-2`, about twice the
/// largest value in validation's cuda f32 pass (3.7e-2).
pub const LOGIT_ABS: NamedBound =
    NamedBound::new("top-8 logit", 5e-4).on_backend(TestBackend::Cuda, 8e-2);

/// The most a logit row's sums may stray, relative to its absolute sum.
/// Measured: at most 4.5e-6.
///
/// On CUDA, whose TF32 matmuls round differently: `3e-3`, about twice the
/// largest value in validation's cuda f32 pass (1.4e-3).
pub const SUMS_REL: NamedBound =
    NamedBound::new("logit sums", 5e-5).on_backend(TestBackend::Cuda, 3e-3);

/// The most a prompt row's norm, or a sampled prompt value, may stray.
/// Measured: at most 9.5e-7.
///
/// On CUDA, whose TF32 matmuls round differently: `2e-4`, about twice the
/// largest value in validation's cuda f32 pass (7.1e-5).
pub const PROMPT_ABS: NamedBound =
    NamedBound::new("prompt", 1e-5).on_backend(TestBackend::Cuda, 2e-4);

mod qwen3_tts_12hz_0_6b_customvoice {
    use bunsen::support::testing::guarded_performance_device;
    use serial_test::serial;

    use super::*;

    /// Every request: the prompt's rows and trailing text as upstream's;
    /// the talker's and the code predictor's logits with no argmax
    /// differing but at a near tie, every top-8 logit within
    /// [`LOGIT_ABS`], the rows' sums within [`SUMS_REL`].
    #[test]
    #[serial]
    fn logits() {
        let (device, _memory) = guarded_performance_device();
        let construct = load_construct(&device);
        let reference = FixtureFile::load(REFERENCE);
        for name in REQUESTS {
            let request = reference_request(&construct.prompt, &reference, name);
            let codes = reference_codes(&reference, name);
            let run = run_forced(&construct, &request, &codes, &device);

            let near = |got: &[f32], want: &[f32], what: &str| {
                assert_eq!(got.len(), want.len(), "{name}: {what}");
                let gap = got
                    .iter()
                    .zip(want)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f32::max);
                PROMPT_ABS.assert_holds(&format!("{name}: {what}"), gap as f64, &device);
                gap
            };
            let norms = near(
                &run.prompt_norms,
                &reference.floats(&format!("{name}.prompt.norms")),
                "prompt norms",
            );
            let sample: Vec<f32> = run.prompt.iter().step_by(SAMPLE_STRIDE).copied().collect();
            near(
                &sample,
                &reference.floats(&format!("{name}.prompt.sample")),
                "prompt sample",
            );
            near(
                &run.trailing_norms,
                &reference.floats(&format!("{name}.trailing.norms")),
                "trailing norms",
            );

            let [talker, predictor] =
                compare_logits(&run, &reference, name, NEAR_TIE.on(&device) as f32);
            for (part, report) in [("talker", &talker), ("predictor", &predictor)] {
                eprintln!(
                    "{name} {part}: argmax {}/{} differ ({} decided, worst margin {:.4}), \
                     top8 max {:.2e}, sums rel {:.1e}; prompt norms {norms:.1e}",
                    report.argmax_differ,
                    report.argmaxes,
                    report.argmax_differ_decided,
                    report.worst_differing_margin,
                    report.top8_max(),
                    report.sums_rel,
                );
                assert_eq!(report.argmax_differ_decided, 0, "{name} {part}: {report:?}");
                LOGIT_ABS.assert_holds(
                    &format!("{name} {part}: top8"),
                    report.top8_max() as f64,
                    &device,
                );
                SUMS_REL.assert_holds(&format!("{name} {part}: sums"), report.sums_rel, &device);
            }
        }
    }
}
