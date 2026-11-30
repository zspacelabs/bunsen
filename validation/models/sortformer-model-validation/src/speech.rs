//! Diarizations of `bunsen-test-audio`'s AMI excerpt, against `NeMo`'s own:
//! `Nemotron-3-Diarization`'s, and the streaming Sortformer v2's and v2.1's.
//!
//! The probabilities are compared elementwise, and the turns by their
//! diarization error against the RTTM: a frame near 0.5 can land either side
//! of the threshold on another backend's last digits, and the error rate is
//! what a diarization is judged on.

use bunsen::{
    kits::speech::{
        diarization::{
            RttmSegment,
            SpeakerActivityModel,
            TurnFilterConfig,
            sortformer::SortformerStreamingConfig,
        },
        support::testing::der::diarization_error,
    },
    support::{
        audio::load_audio_mono_sr,
        testing::{
            DeviceMemoryGuard,
            NamedTolerance,
            TestBackend,
            performance_device,
        },
    },
};

use super::*;

/// The clip, the preset, and `NeMo`'s run of it, through bunsen's whole
/// pipeline: the factory, the front end, the speaker cache; then the turns'
/// error against the RTTM, beside `NeMo`'s.
fn check_preset(
    name: &str,
    latency: &str,
) {
    let device = performance_device();
    let _memory = DeviceMemoryGuard::new(&device);
    let construct = load_named_construct(
        &format!("nvidia/nemotron-3-diarization[{latency}]"),
        &device,
    );
    let streaming = construct.streaming().unwrap();
    check_diarization(
        name,
        &construct,
        streaming,
        &ami_reference().presets[name],
        PROBS_TOL,
        &device,
    );
}

/// `construct` diarizes the clip under `streaming` as `reference` records
/// `NeMo` did: its probabilities within `tolerance`, its turns' error against
/// the RTTM to [`DER_MARGIN`].
fn check_diarization(
    what: &str,
    construct: &bunsen::kits::speech::diarization::sortformer::SortformerConstruct,
    streaming: SortformerStreamingConfig,
    reference: &AmiPreset,
    tolerance: NamedTolerance,
    device: &Device,
) {
    let ami = bunsen_test_audio::AMI_EN2002D_2132;
    let samples = load_audio_mono_sr(ami.audio_path(), 16_000).expect("read the AMI clip");
    let diarizer = construct.diarizer(streaming).unwrap();
    let n_speakers = diarizer.max_speakers();
    let frame_seconds = diarizer.frame_samples() as f64 / diarizer.sample_rate() as f64;
    let t0 = std::time::Instant::now();
    let activity = diarizer.activity(&samples).unwrap();
    eprintln!(
        "{what}: {} frames in {:.2?}",
        activity.frames(),
        t0.elapsed()
    );
    let probs = Tensor::<1>::from_floats(activity.probs.as_slice(), device).reshape([
        1,
        activity.frames(),
        n_speakers,
    ]);
    let error = reference
        .probs
        .assert_matches(&format!("{what}: probabilities"), probs, tolerance);

    let turns = TurnFilterConfig::none().turns(&activity.probs, n_speakers, frame_seconds);
    let hypothesis: Vec<RttmSegment> = turns
        .iter()
        .map(|t| RttmSegment::from_turn("ami", t))
        .collect();
    let truth = RttmSegment::parse(&std::fs::read_to_string(ami.rttm_path()).unwrap()).unwrap();
    let e = diarization_error(&truth, &hypothesis, 0.25, false);
    eprintln!(
        "{what}: probabilities {error}; DER {:.4} (confusion {:.4}, false alarm {:.4}, missed {:.4}); NeMo {:.4}",
        e.der(),
        e.confusion / e.total,
        e.false_alarm / e.total,
        e.missed / e.total,
        reference.der.der
    );
    assert!(
        (e.der() - reference.der.der).abs() < DER_MARGIN,
        "{what}: DER {} where NeMo's is {}",
        e.der(),
        reference.der.der
    );
}

/// The streaming Sortformer `model` (`v2` or `v2_1`), loaded by its
/// catalog name under its family's `latency` preset, diarizes the clip as
/// `NeMo` did at `preset`.
fn check_v2(
    model: &str,
    name: &str,
    preset: &str,
    latency: &str,
) {
    let device = performance_device();
    let _memory = DeviceMemoryGuard::new(&device);
    let construct = load_named_construct(&format!("{name}[{latency}]"), &device);
    let streaming = construct.streaming().unwrap();
    check_diarization(
        &format!("{name} {preset}"),
        &construct,
        streaming,
        &ami_reference_v2().models[model].presets[preset],
        V2_PROBS_TOL,
        &device,
    );
}

/// The largest difference allowed in a probability. Measured on wgpu against
/// `NeMo` on the CPU, the worst is 1.3e-4 at low latency (84 steps through
/// the speaker cache) and 1.5e-5 offline-style; the margin is for backends
/// whose matmuls drift further.
///
/// On CUDA, whose TF32 matmuls round differently: relative `2e-4` and absolute
/// `5e-2`, about twice its largest error in validation's cuda f32 pass (2.2e-2
/// on a probability; a sum off by 0.22).
const PROBS_TOL: NamedTolerance =
    NamedTolerance::new("probabilities", 0.0, 2e-3).on_backend(TestBackend::Cuda, 2e-4, 5e-2);

/// How far bunsen's error rate may sit from `NeMo`'s.
const DER_MARGIN: f64 = 0.01;

/// `Nemotron-3-Diarization`'s presets.
mod nemotron_3_diarization {
    use super::*;

    /// The low-latency preset (1.04 s): `NeMo`'s probabilities and error rate.
    #[test]
    #[serial_test::serial]
    fn low_latency_diarizes_like_nemo() {
        check_preset("low_latency", "low");
    }

    /// The offline-style preset (30.4 s): `NeMo`'s probabilities and error
    /// rate.
    #[test]
    #[serial_test::serial]
    fn offline_diarizes_like_nemo() {
        check_preset("offline", "offline");
    }
}

/// The largest difference allowed in a v2 probability. Measured on wgpu
/// against `NeMo` on the CPU, the worst is 2.5e-6 over both models and both
/// presets; the margin is [`PROBS_TOL`]'s.
///
/// On CUDA, whose TF32 matmuls round differently: relative `0.0` and absolute
/// `1e-2`, about twice its largest error in validation's cuda f32 pass (1.0e-3
/// on a probability; a sum off by 3.9e-3).
const V2_PROBS_TOL: NamedTolerance =
    NamedTolerance::new("v2 probabilities", 0.0, 2e-3).on_backend(TestBackend::Cuda, 0.0, 1e-2);

/// Sortformer v2's latencies.
mod sortformer_v2 {
    use super::*;

    /// Sortformer v2 at low latency (1.04 s): `NeMo`'s probabilities and error
    /// rate.
    #[test]
    #[serial_test::serial]
    fn low_latency_diarizes_like_nemo() {
        check_v2("v2", "sortformer-v2", "low_latency", "low");
    }

    /// Sortformer v2 at very high latency (30.4 s).
    #[test]
    #[serial_test::serial]
    fn very_high_latency_diarizes_like_nemo() {
        check_v2("v2", "sortformer-v2", "very_high_latency", "offline");
    }
}

/// Sortformer v2.1's latencies.
mod sortformer_v2_1 {
    use super::*;

    /// Sortformer v2.1 at low latency (1.04 s).
    #[test]
    #[serial_test::serial]
    fn low_latency_diarizes_like_nemo() {
        check_v2("v2_1", "sortformer-v2.1", "low_latency", "low");
    }

    /// Sortformer v2.1 at very high latency (30.4 s).
    #[test]
    #[serial_test::serial]
    fn very_high_latency_diarizes_like_nemo() {
        check_v2("v2_1", "sortformer-v2.1", "very_high_latency", "offline");
    }
}
