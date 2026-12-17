//! bunsen's float32 logits against the reference's float32, over every
//! request: the prefill and the teacher-forced decode steps.

use bunsen::support::testing::{
    NamedBound,
    TestBackend,
};

use super::*;
use crate::zonos3::zonos3::fixtures::{
    REFERENCE,
    REQUESTS,
};

/// The reference margin (top-1 minus top-2) under which two float32
/// implementations may pick either id.
///
/// On CUDA, whose TF32 matmuls round differently: `3e-1`, about four times the
/// largest top-8 logit error in validation's cuda f32 pass (6.2e-2): two such
/// errors close a margin twice as wide, and this is twice that.
pub const NEAR_TIE: NamedBound =
    NamedBound::new("near tie", 0.02).on_backend(TestBackend::Cuda, 3e-1);

/// The most a top-8 or sampled logit may stray from the reference's.
///
/// On CUDA, whose TF32 matmuls round differently: `5e-1`, about twice the
/// largest value in validation's cuda f32 pass (0.21 on a sampled logit, 6.2e-2
/// on a top-8 one).
pub const LOGIT_ABS: NamedBound =
    NamedBound::new("logit", 5e-4).on_backend(TestBackend::Cuda, 5e-1);

/// The most the prefill logits' sums may stray, relative to their absolute
/// sum.
///
/// On CUDA, whose TF32 matmuls round differently: `3e-4`, about twice the
/// largest value in validation's cuda f32 pass (1.2e-4).
pub const SUMS_REL: NamedBound =
    NamedBound::new("logit sums", 2e-6).on_backend(TestBackend::Cuda, 3e-4);

mod zonos3_mini {
    use bunsen::support::testing::guarded_performance_device;
    use serial_test::serial;

    use super::*;

    /// Every request's prefill and steps: no argmax differs but at a near
    /// tie, every top-8 and sampled logit within [`LOGIT_ABS`], the sums
    /// within [`SUMS_REL`].
    #[test]
    #[serial]
    fn logits() {
        let (device, _memory) = guarded_performance_device();
        let construct = load_construct(&device);
        let reference = FixtureFile::load(REFERENCE);
        for name in REQUESTS {
            let prompt = reference_prompt(&reference, name);
            let run = run_lm(
                &construct,
                &prompt,
                &reference_generated(&reference, name),
                &device,
            );
            let stride = reference.request(name).stats_stride;
            let report =
                compare_logits(&run, &reference, name, stride, NEAR_TIE.on(&device) as f32);
            eprintln!(
                "{name}: argmax {}/{} differ ({} decided, worst margin {:.4}), top8 max {:.2e}, \
                 sample max {:.2e}, sums rel {:.1e} {:.1e}",
                report.argmax_differ,
                report.argmaxes,
                report.argmax_differ_decided,
                report.worst_differing_margin,
                report.top8_max(),
                report.sample_max(),
                report.sums_rel[0],
                report.sums_rel[1],
            );
            assert_eq!(report.argmax_differ_decided, 0, "{name}: {report:?}");
            LOGIT_ABS.assert_holds(&format!("{name}: top8"), report.top8_max() as f64, &device);
            LOGIT_ABS.assert_holds(
                &format!("{name}: sample"),
                report.sample_max() as f64,
                &device,
            );
            let sums_rel = report.sums_rel.iter().copied().fold(0.0, f64::max);
            SUMS_REL.assert_holds(
                &format!("{name}: sums {:?}", report.sums_rel),
                sums_rel,
                &device,
            );
        }
    }
}
