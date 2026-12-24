//! `speech speak voices`.

use bunsen::{
    data::{
        formats::SafetensorsCheckpoint,
        resources::{
            ResourceCache,
            ResourceSet,
        },
    },
    errors::{
        BunsenErrorCategory,
        BunsenResult,
        ForeignResultExt,
        sys_at,
    },
    kits::speech::tts::{
        driver::{
            TtsVoiceInfo,
            TtsVoicePrint,
        },
        qwen3_tts::{
            interop::qwen_tts::Qwen3TtsPromptMirror,
            pretrained::{
                CONFIG,
                default_qwen3_tts_factory,
            },
        },
        voxcpm::{
            driver::VoxCpmEngineConfig,
            interop::caramel::{
                CaramelConfigMirror,
                check_caramel_voices,
            },
            pretrained::{
                CONFIG as CARAMEL_CONFIG,
                VOICES as CARAMEL_VOICE_FILE,
                caramel_languages,
                default_caramel_factory,
            },
        },
        zonos3::{
            driver::zonos3_voice_list,
            interop::zonos::load_zonos3_voices,
            pretrained::{
                VOICE_INFO,
                VOICES,
                default_zonos3_factory,
            },
        },
    },
};
use bunsen_app::{
    cache::WeightsCacheArgs,
    choose::run_model_help,
    device::BackendArgs,
    logging::{
        LogArgs,
        LogPolicy,
    },
    precision::MinPrecisionArgs,
};
use log::LevelFilter;

use crate::{
    speech::speak::{
        SpeechSpeakTask,
        TtsFamily,
        voice_files,
    },
    support::{
        ChooseArgs,
        ModelTask,
    },
};

/// Lists a checkpoint's stock voices.
#[derive(clap::Args, Debug)]
#[command(after_long_help = run_model_help(<SpeechSpeakTask as ModelTask>::EXAMPLES))]
pub struct SpeechSpeakVoicesCommand {
    #[clap(flatten)]
    logging: LogArgs,

    #[clap(flatten)]
    cache: WeightsCacheArgs,

    /// The checkpoint, chosen as `speech speak run` chooses it.
    #[clap(flatten)]
    choose: ChooseArgs,

    /// The device the checkpoint is chosen for, as `speech speak run` takes it:
    /// opened only to read its memory.
    #[clap(flatten)]
    device: BackendArgs,

    /// The narrowest float the checkpoint's weights would be placed in, as
    /// `speech speak run` takes it: what they take on the device.
    #[clap(flatten)]
    precision: MinPrecisionArgs,

    /// The family the checkpoint is chosen among, as `speech speak run` takes
    /// it.
    #[arg(long, value_enum)]
    family: Option<TtsFamily>,

    /// A voice directory, whose voice files are listed too.
    ///
    /// Each with the family, mode and build it was made for.
    #[arg(long)]
    voice_dir: Option<std::path::PathBuf>,
}

impl SpeechSpeakVoicesCommand {
    /// Prints each voice: its name, what the release says of it, and its
    /// reference length; first, `--select-help` and `--model list`
    /// ([`ChooseArgs::answer_early`]).
    pub fn run(&self) -> BunsenResult<()> {
        self.logging
            .try_init(LogPolicy::new(LevelFilter::Warn, LevelFilter::Warn))?;
        let policy = self.precision.load_policy();
        if self.choose.answer_early_on(
            || SpeechSpeakTask::menu(self.family),
            &self.device,
            policy,
            &[],
        )? {
            return Ok(());
        }
        let cache = self.cache.try_init()?;
        let flags = self.choose.flags(&[])?;
        let choice = SpeechSpeakTask::choose(
            self.family,
            &self.choose.model,
            &flags,
            self.choose.open_fit(&self.device, policy)?,
        )?;
        let (model, family) = (choice.spec(), choice.kind);
        let voices = match family {
            TtsFamily::Zonos3 => self.zonos3_voices(&model, &cache)?,
            TtsFamily::Qwen3Tts => self.qwen3_tts_voices(&model, &cache)?,
            TtsFamily::Caramel => self.caramel_voices(&model, &cache)?,
        };
        println!("# {model}: {} stock voices", voices.len());
        print!("{}", voice_table(&voices));
        if let Some(dir) = &self.voice_dir {
            let files = voice_files(dir)?;
            println!("# {}: {} voice files", dir.display(), files.len());
            let mut rows = vec![["name", "family", "mode", "build"].map(String::from)];
            for (name, path) in files {
                let voice = TtsVoicePrint::read(&path)?;
                rows.push([
                    name,
                    voice.identity.family,
                    voice.identity.mode,
                    voice.identity.encoder,
                ]);
            }
            print!("{}", table(&rows));
        }
        Ok(())
    }

    /// ZONOS3's voices, from its voices' files alone.
    fn zonos3_voices(
        &self,
        model: &str,
        cache: &ResourceCache,
    ) -> BunsenResult<Vec<TtsVoiceInfo>> {
        let plan = default_zonos3_factory()
            .resolve(model, cache)?
            .plan(cache)?;
        let mut set = ResourceSet::new(plan.name.clone());
        set.insert(plan.try_get(VOICES)?.clone());
        if let Some(info) = plan.get(VOICE_INFO) {
            set.insert(info.clone());
        }
        let loaded = cache.load(&set)?;
        Ok(zonos3_voice_list(&load_zonos3_voices(&loaded)?))
    }

    /// Qwen3-TTS's speakers, from its `config.json` alone.
    fn qwen3_tts_voices(
        &self,
        model: &str,
        cache: &ResourceCache,
    ) -> BunsenResult<Vec<TtsVoiceInfo>> {
        let plan = default_qwen3_tts_factory()
            .resolve(model, cache)?
            .plan(cache)?;
        let mut set = ResourceSet::new(plan.name.clone());
        set.insert(plan.try_get(CONFIG)?.clone());
        let loaded = cache.load(&set)?;
        let path = loaded.try_path(CONFIG)?;
        let text = std::fs::read_to_string(path).map_err(sys_at("read", path))?;
        let json: Qwen3TtsPromptMirror = serde_json::from_str(&text)
            .or_category_with(BunsenErrorCategory::Malformed, || {
                path.display().to_string()
            })?;
        Ok(Qwen3TtsPromptMirror::prompt_config(&json)?.voices())
    }

    /// Caramel's voices, from its `config.json` and its voices' file alone:
    /// the voices' names, from the file's header, said as the engine says
    /// them ([`VoxCpmEngineConfig::voice_list`]) in the row's languages
    /// ([`caramel_languages`]).
    fn caramel_voices(
        &self,
        model: &str,
        cache: &ResourceCache,
    ) -> BunsenResult<Vec<TtsVoiceInfo>> {
        let build = default_caramel_factory().resolve(model, cache)?;
        let languages = caramel_languages(&build.model)?;
        let plan = build.plan(cache)?;
        let mut set = ResourceSet::new(plan.name.clone());
        for key in [CARAMEL_CONFIG, CARAMEL_VOICE_FILE] {
            set.insert(plan.try_get(key)?.clone());
        }
        let loaded = cache.load(&set)?;
        let config_path = loaded.try_path(CARAMEL_CONFIG)?;
        let model_config = CaramelConfigMirror::from_path(config_path)?
            .model_config()
            .map_err(|e| e.context(config_path.display()))?;
        let voices_path = loaded.try_path(CARAMEL_VOICE_FILE)?;
        let voices = check_caramel_voices(
            SafetensorsCheckpoint::single(voices_path).tensors()?,
            &model_config,
        )
        .map_err(|e| e.context(voices_path.display()))?;
        Ok(VoxCpmEngineConfig::new()
            .with_languages(languages)
            .voice_list(voices.keys().map(String::as_str)))
    }
}

/// The voices as a table: name, language (its default, a model key, or what
/// the release says), style and gender; `-` where nothing is said.
fn voice_table(voices: &[TtsVoiceInfo]) -> String {
    let mut rows = vec![[
        "name".to_string(),
        "language".to_string(),
        "style".to_string(),
        "gender".to_string(),
    ]];
    for voice in voices {
        let dash = || "-".to_string();
        rows.push([
            voice.name.clone(),
            voice
                .default_language
                .clone()
                .or_else(|| voice.description.clone())
                .unwrap_or_else(dash),
            voice.style.clone().unwrap_or_else(dash),
            voice.gender.clone().unwrap_or_else(dash),
        ]);
    }
    table(&rows)
}

/// `rows` as a table, each column as wide as its widest cell.
fn table(rows: &[[String; 4]]) -> String {
    let widths: Vec<usize> = (0..4)
        .map(|c| rows.iter().map(|r| r[c].chars().count()).max().unwrap_or(0))
        .collect();
    let mut out = String::new();
    for row in rows {
        let line: Vec<String> = row
            .iter()
            .zip(&widths)
            .map(|(cell, &w)| format!("{cell:<w$}"))
            .collect();
        out.push_str(line.join("  ").trim_end());
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One row a voice, aligned; `-` where nothing is said of it.
    #[test]
    fn test_voice_table() {
        let mut cillian = TtsVoiceInfo::stock("Cillian");
        cillian.description = Some("English".into());
        cillian.style = Some("Irish".into());
        cillian.gender = Some("male".into());
        let mut eric = TtsVoiceInfo::stock("eric");
        eric.default_language = Some("sichuan_dialect".into());
        let voices = [cillian, eric, TtsVoiceInfo::stock("Zed")];
        assert_eq!(
            voice_table(&voices),
            "name     language         style  gender\n\
             Cillian  English          Irish  male\n\
             eric     sichuan_dialect  -      -\n\
             Zed      -                -      -\n"
        );
    }
}
