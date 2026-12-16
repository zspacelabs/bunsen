//! `speech transcribe presets list`.

use std::io::Write;

use bunsen::errors::{
    BunsenResult,
    sys_at,
};
use bunsen_app::logging::{
    LogArgs,
    LogPolicy,
};

use crate::{
    speech::transcribe::{
        AsrPreset,
        Mode,
        construct_config,
        presets,
    },
    support::{
        ModelFit,
        ModelFitArgs,
    },
};

/// Lists the presets: what each is for, and the model each runs on the
/// device.
#[derive(clap::Args, Debug, Default)]
pub struct SpeechTranscribePresetsListCommand {
    /// The log levels.
    #[clap(flatten)]
    pub logging: LogArgs,

    /// The device the presets' models are chosen for, as `transcribe` and
    /// `live` choose them.
    #[clap(flatten)]
    pub fit: ModelFitArgs,
}

impl SpeechTranscribePresetsListCommand {
    pub fn run(&self) -> BunsenResult<()> {
        self.logging.try_init(LogPolicy::default())?;
        list(&mut std::io::stdout().lock(), self.fit.fit()?)
    }
}

/// A preset's name, and its aliases when it has any.
pub(super) fn title(preset: &AsrPreset) -> String {
    match preset.aliases.as_slice() {
        [] => preset.name.clone(),
        aliases => format!("{} ({})", preset.name, aliases.join(", ")),
    }
}

/// Writes each preset, and what each of its recipes runs, held to `fit`;
/// then the axes their needs are on.
pub(super) fn list(
    out: &mut impl Write,
    fit: Option<ModelFit>,
) -> BunsenResult<()> {
    let w = |e| sys_at("write to", "stdout")(e);
    for (i, preset) in presets().iter().enumerate() {
        if i > 0 {
            writeln!(out).map_err(w)?;
        }
        writeln!(out, "{}", title(preset)).map_err(w)?;
        writeln!(out, "  {}", preset.description).map_err(w)?;
        for mode in [Mode::Offline, Mode::Live] {
            let resolved = preset.resolve(mode, fit)?;
            writeln!(
                out,
                "  {:<5} {} {}",
                format!("{}:", mode.command()),
                resolved.family.name(),
                resolved.model
            )
            .map_err(w)?;
        }
    }
    // The axes the presets' needs are on, and what each value means.
    writeln!(out).map_err(w)?;
    writeln!(out, "The axes (`--speech`, `--task`, `--quality`):").map_err(w)?;
    for axis in &construct_config().axes {
        writeln!(out, "  {}: {}", axis.name, axis.description).map_err(w)?;
        for member in &axis.members {
            writeln!(out, "    {:<11} {}", member.name, member.description).map_err(w)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every preset is listed, with both recipes.
    #[test]
    fn test_list() {
        let mut out = Vec::new();
        list(&mut out, None).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.starts_with("en (default)\n"), "{text}");
        for preset in presets() {
            for mode in [Mode::Offline, Mode::Live] {
                assert!(
                    text.contains(&preset.resolve(mode, None).unwrap().model),
                    "{text}"
                );
            }
        }
        assert!(
            text.contains("  live: qwen3-asr qwen/qwen3-asr-0.6b\n"),
            "{text}"
        );
        assert!(
            text.contains(
                "  run:  whisper openai/whisper/large/large-v3[translate]{beam_size: 5}\n"
            ),
            "{text}"
        );
    }
}
