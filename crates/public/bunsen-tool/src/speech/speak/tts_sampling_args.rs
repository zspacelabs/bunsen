//! [`TtsSamplingArgs`]: how a take's codes are sampled.

use bunsen::kits::speech::tts::driver::TtsSamplingOverrides;

/// How a take's codes are sampled, over the release's: the talker's
/// sampling and the seed, a request's. The code predictor's, Qwen3-TTS's,
/// is a family flag ([`TtsPredictorArgs`](crate::speech::speak::TtsPredictorArgs)).
/// For `#[command(flatten)]`.
#[derive(clap::Args, Clone, Debug, Default)]
pub struct TtsSamplingArgs {
    /// The sampling temperature; the release's when omitted.
    #[arg(long)]
    pub temperature: Option<f64>,

    /// Codes kept per choice, the most probable; the release's when
    /// omitted.
    #[arg(long)]
    pub top_k: Option<usize>,

    /// The probability mass kept per choice; the release's when omitted.
    #[arg(long)]
    pub top_p: Option<f64>,

    /// Seeds the takes, to repeat them; a seed from the clock when omitted.
    ///
    /// The seed is printed with the speech either way.
    #[arg(long)]
    pub seed: Option<u64>,
}

impl TtsSamplingArgs {
    /// The talker's sampling overrides, for a request.
    pub fn overrides(&self) -> TtsSamplingOverrides {
        TtsSamplingOverrides {
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            ..TtsSamplingOverrides::default()
        }
    }
}
