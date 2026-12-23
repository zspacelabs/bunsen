//! [`caramel_release_master`]: Caramel-2's release mastering.

use alloc::vec;

use crate::{
    kits::speech::tts::driver::{
        TtsAudioStage,
        TtsAudioStep,
    },
    ops::signal::{
        iir::{
            ButterworthDesign,
            RbjPeakingEq,
        },
        loudness::LimitedLoudnessNormalizer,
    },
};

/// The name of [`caramel_release_master`]'s stage.
pub const CARAMEL_RELEASE_MASTER: &str = "caramel-2-release-master";

/// The peak under which the release leaves a take as it is (caramel.py's
/// `_master_audio` returns it unchanged).
pub const CARAMEL_MASTER_MIN_PEAK: f64 = 0.001;

/// Caramel-2's release mastering (caramel.py's `_master_audio`), as a
/// driver audio stage
/// ([`TtsDriverConfig::master`](crate::kits::speech::tts::driver::TtsDriverConfig::master)),
/// each take in turn:
///
/// 1. a high-pass, Butterworth of order 2 at 72 Hz;
/// 2. presence, +1 dB at 2.7 kHz (a peaking EQ, Q 0.8);
/// 3. loudness normalization to -16 LUFS under a smooth peak limiter
///    ([`LimitedLoudnessNormalizer::SPEECH_MINUS_16_LUFS`]: one gain of at most
///    +24 dB, up to three passes, a -1.35 dB ceiling).
///
/// A take whose peak is under [`CARAMEL_MASTER_MIN_PEAK`] is left as it
/// is. With `ffmpeg` on its `PATH`, the release also round-trips each take
/// through Opus (48 kbit/s) between the presence EQ and the loudness step;
/// this chain is the release's without it, as `_master_audio` runs with no
/// `ffmpeg`.
///
/// The driver over [`VoxCpmEngine`](super::VoxCpmEngine)
/// ([`voxcpm_driver`](super::voxcpm_driver)) has no master by default: its
/// takes are the model's raw render.
pub fn caramel_release_master() -> TtsAudioStage {
    TtsAudioStage::new(
        CARAMEL_RELEASE_MASTER.into(),
        vec![
            TtsAudioStep::Butterworth(ButterworthDesign::high_pass(2, 72.0)),
            TtsAudioStep::PeakingEq(RbjPeakingEq {
                center_hz: 2700.0,
                gain_db: 1.0,
                q: 0.8,
            }),
            TtsAudioStep::Loudness(LimitedLoudnessNormalizer::SPEECH_MINUS_16_LUFS),
        ],
    )
    .with_min_peak(CARAMEL_MASTER_MIN_PEAK)
}
