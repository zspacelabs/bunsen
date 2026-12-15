//! `speech transcribe presets show`.

use std::io::Write;

use bunsen::errors::{
    BunsenResult,
    sys_at,
};
use bunsen_app::logging::{
    LogArgs,
    LogPolicy,
};

use super::speech_transcribe_presets_list::title;
use crate::{
    speech::transcribe::{
        AsrPreset,
        Mode,
        lookup,
        presets,
        shell_line,
    },
    support::ModelFitArgs,
};

/// Shows presets: each recipe, as the `--family` command it runs on the
/// device.
#[derive(clap::Args, Debug)]
pub struct SpeechTranscribePresetsShowCommand {
    /// The log levels.
    #[clap(flatten)]
    logging: LogArgs,

    /// The device the presets' models are chosen for, as `transcribe` and
    /// `live` choose them.
    #[clap(flatten)]
    fit: ModelFitArgs,

    /// Presets, by name or alias; every preset when none is named.
    names: Vec<String>,
}

impl SpeechTranscribePresetsShowCommand {
    pub fn run(&self) -> BunsenResult<()> {
        self.logging.try_init(LogPolicy::default())?;
        let presets: Vec<&AsrPreset> = if self.names.is_empty() {
            presets().iter().collect()
        } else {
            self.names
                .iter()
                .map(|n| lookup(n))
                .collect::<BunsenResult<_>>()?
        };
        let fit = self.fit.fit()?;
        let mut out = std::io::stdout().lock();
        let w = |e| sys_at("write to", "stdout")(e);
        for (i, preset) in presets.into_iter().enumerate() {
            if i > 0 {
                writeln!(out).map_err(w)?;
            }
            writeln!(out, "{}", title(preset)).map_err(w)?;
            writeln!(out, "  {}", preset.description).map_err(w)?;
            for mode in [Mode::Offline, Mode::Live] {
                let resolved = preset.resolve(mode, fit)?;
                writeln!(
                    out,
                    "  {}: {}",
                    mode.command(),
                    shell_line(&resolved.command_line())
                )
                .map_err(w)?;
            }
        }
        Ok(())
    }
}
