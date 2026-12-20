use alloc::{
    string::ToString,
    vec::Vec,
};

use burn::module::Module;

use crate::{
    errors::{
        BunsenError,
        BunsenResult,
        LookupError,
        WithOkOrPanic,
    },
    kits::speech::vad::silero_vad::SileroVad,
};

/// Collection of sample-rate Silero VAD models.
///
/// What a Silero checkpoint holds, and what
/// [`SileroConstructConfig`](crate::kits::speech::vad::silero_vad::pretrained::SileroConstructConfig)
/// builds: one [`SileroVad`] per sample rate (16 kHz and 8 kHz for the
/// upstream graph). A stream picks its branch by rate with
/// [`try_branch`](Self::try_branch) or [`expect_branch`](Self::expect_branch).
#[derive(Module, Debug)]
pub struct SileroVadCollection {
    /// Per-sample-rate models.
    pub branches: Vec<(usize, SileroVad)>,
}

impl SileroVadCollection {
    /// A collection of one 16 kHz model: what upstream's
    /// `silero_vad_16k.safetensors` holds.
    pub fn from_16khz(vad_16: SileroVad) -> Self {
        Self {
            branches: vec![(16000, vad_16)],
        }
    }

    /// A collection of a 16 kHz and an 8 kHz model: what upstream's ONNX
    /// graph holds.
    pub fn from_16khz_8khz(
        vad_16: SileroVad,
        vad_8: SileroVad,
    ) -> Self {
        Self {
            branches: vec![(16000, vad_16), (8000, vad_8)],
        }
    }

    /// The model for the given sample rate.
    ///
    /// # Arguments
    /// * `sample_rate`: Sample rate in Hz.
    ///
    /// # Errors
    /// [`Absent`](crate::errors::BunsenErrorCategory::Absent), with a
    /// [`LookupError`] cause whose candidates are the rates there are, when
    /// no branch runs at `sample_rate`.
    pub fn try_branch(
        &self,
        sample_rate: usize,
    ) -> BunsenResult<&SileroVad> {
        self.branches
            .iter()
            .find(|(rate, _)| *rate == sample_rate)
            .map(|(_, vad)| vad)
            .ok_or_else(|| {
                BunsenError::absent(
                    LookupError::missing("sample-rate branch", sample_rate.to_string())
                        .with_candidates(self.branches.iter().map(|(rate, _)| rate.to_string())),
                )
            })
    }

    /// Select the branch for the given signal rate.
    ///
    /// Panics if the sample rate is not supported.
    pub fn expect_branch(
        &self,
        sample_rate: usize,
    ) -> &SileroVad {
        self.try_branch(sample_rate).ok_or_panic()
    }
}
