pub(crate) use burn::tensor::Device;
/// The reference models, generated from the `onnx-community` export.
///
/// These used to be generated here. They moved to `bind-whisper-onnx` so
/// that one crate owns every Whisper asset — the checkpoint bunsen loads and
/// the export it is judged against — leaving this family as only the
/// comparison.
#[cfg(feature = "whisper-reference")]
pub mod reference {
    pub use bind_whisper_onnx::onnx_gen::*;
}

/// Whisper's fixed analysis window: 30 s at 16 kHz, 3000 mel frames.
pub const N_FRAMES: usize = 3000;

pub use validation_support::weights_cache;

/// bunsen's Whisper `openai/base`, at the precision it ships in (fp16), with
/// its token layout and vocabulary, shared.
pub fn load_base(
    device: &Device
) -> std::sync::Arc<bunsen::kits::speech::asr::whisper::WhisperConstruct> {
    bunsen::kits::speech::asr::whisper::pretrained::default_whisper_factory()
        .load_construct(
            "openai/base",
            &weights_cache(),
            device,
            bunsen::data::formats::LoadPolicy::load_as_stored(),
        )
        .expect("load openai/base")
}

/// The mel channel count for `base`.
pub const N_MELS: usize = 80;

/// The encoder's model width for `base`.
pub const D_MODEL: usize = 512;

/// The multilingual `base` vocabulary. `base.en` is one smaller.
pub const N_VOCAB: usize = 51865;

/// A short, deterministic token sequence, well inside the vocabulary.
///
/// The comparison is numerical, so these need only be valid ids — they are not
/// meant to decode to anything.
pub const TOKENS: [i64; 4] = [50258, 50259, 50359, 1770];

/// A deterministic `[1, N_MELS, N_FRAMES]` stand-in for real
/// log-mels.
///
/// Cheap and seed-free, so both implementations get bit-identical input
/// without needing an audio fixture.
pub fn synthetic_mels(device: &Device) -> burn::prelude::Tensor<3> {
    use burn::prelude::*;

    let data: Vec<f64> = (0..N_MELS * N_FRAMES)
        .map(|k| {
            let (m, f) = (k / N_FRAMES, k % N_FRAMES);
            // Bounded, non-separable, and varying along both axes.
            ((m * 7 + f * 13) % 211) as f64 / 105.0 - 1.0
        })
        .collect();

    Tensor::from_data(TensorData::new(data, [1, N_MELS, N_FRAMES]), device)
}

/// A deterministic `[1, N_FRAMES / 2, D_MODEL]` stand-in for encoder output.
///
/// Using a synthetic `xa` rather than either encoder's real output isolates
/// the decoder: a disagreement cannot be inherited from upstream.
pub fn synthetic_encoder_output(device: &Device) -> burn::prelude::Tensor<3> {
    use burn::prelude::*;

    let (seq, width) = (N_FRAMES / 2, D_MODEL);
    let data: Vec<f64> = (0..seq * width)
        .map(|k| {
            let (t, c) = (k / width, k % width);
            ((t * 11 + c * 5) % 197) as f64 / 98.0 - 1.0
        })
        .collect();

    Tensor::from_data(TensorData::new(data, [1, seq, width]), device)
}

/// A fixture, and the accuracy it is held to.
pub struct Fixture {
    /// The basename of its reference,
    /// `testdata/whisper/whisper/{name}.reference.json`.
    pub name: &'static str,

    /// The clip, and its ground-truth transcript.
    pub clip: bunsen_test_audio::AudioFixture,

    /// Expected number of 30 s windows, as a cheap shape check.
    pub windows: usize,

    /// **The accuracy knob.** Ceiling on word error rate against the
    /// ground-truth transcript.
    ///
    /// Raise it to accept a weaker model or a harder clip; lower it to hold a
    /// gain. A failure here means the pipeline got worse at transcribing,
    /// which is the thing worth knowing.
    pub max_wer: f64,

    /// Ceiling on word error rate against the committed `openai-whisper`
    /// decode.
    ///
    /// Separate from [`Self::max_wer`] because it measures a different thing:
    /// not "is this accurate" but "does this agree with the implementation
    /// bunsen was transliterated from". A backend whose arithmetic flips an
    /// argmax moves this without moving accuracy much, so it has its own knob.
    pub max_reference_wer: f64,
}
