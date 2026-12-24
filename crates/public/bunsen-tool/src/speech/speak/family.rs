//! The TTS families `bunsen-tool speech speak` serves.

use std::sync::Arc;

use bunsen::{
    data::{
        builds::KitFactory,
        formats::LoadPolicy,
        resources::ResourceCache,
    },
    errors::{
        BunsenBlame,
        BunsenError,
        BunsenResult,
    },
    kits::{
        speech::tts::{
            driver::{
                TtsAudioStage,
                TtsDriver,
                TtsDriverConfig,
                TtsSynthesizer,
            },
            pretrained::tts_kit_factories,
            qwen3_tts::{
                driver::Qwen3TtsEngine,
                pretrained::{
                    DEFAULT_QWEN3_TTS_MODEL,
                    QWEN3_TTS_KIT,
                    default_qwen3_tts_factory,
                },
            },
            voxcpm::{
                driver::{
                    VoxCpmEngine,
                    caramel_release_master,
                },
                pretrained::{
                    DEFAULT_CARAMEL_MODEL,
                    VOXCPM_KIT,
                    default_caramel_factory,
                },
            },
            zonos3::{
                driver::{
                    Zonos3Engine,
                    zonos3_release_normalization,
                },
                pretrained::{
                    DEFAULT_ZONOS3_MODEL,
                    ZONOS3_KIT,
                    default_zonos3_factory,
                },
            },
        },
        support::{
            text::TextNormalizationConfig,
            tokens::BunsenTokenizer,
        },
    },
};
use burn::tensor::Device;

use crate::speech::speak::TtsFlowArgs;

/// A TTS model family: one kit, its factory, its default model, and its
/// release's text normalization and mastering.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TtsFamily {
    /// Zyphra's ZONOS3-Mini.
    Zonos3,

    /// Alibaba's Qwen3-TTS.
    #[value(name = "qwen3-tts")]
    Qwen3Tts,

    /// Cloudy's Caramel-2 and its fine-tunes, through the `VoxCPM` kit.
    Caramel,
}

impl TtsFamily {
    /// Every family, in listing order.
    pub const ALL: [Self; 3] = [Self::Zonos3, Self::Qwen3Tts, Self::Caramel];

    /// Its name, as `--family` takes it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Zonos3 => "zonos3",
            Self::Qwen3Tts => "qwen3-tts",
            Self::Caramel => "caramel",
        }
    }

    /// Its default checkpoint.
    pub fn default_model(self) -> &'static str {
        match self {
            Self::Zonos3 => DEFAULT_ZONOS3_MODEL,
            Self::Qwen3Tts => DEFAULT_QWEN3_TTS_MODEL,
            Self::Caramel => DEFAULT_CARAMEL_MODEL,
        }
    }

    /// How its release normalizes a text: ZONOS3's, Zyphra's normalizer
    /// after line breaks are collapsed; Qwen3-TTS's and Caramel's, none (the
    /// text as typed).
    pub fn release_normalization(self) -> TextNormalizationConfig {
        match self {
            Self::Zonos3 => zonos3_release_normalization(),
            Self::Qwen3Tts | Self::Caramel => TextNormalizationConfig::None,
        }
    }

    /// How its release masters each take: Caramel's, a 72 Hz high-pass,
    /// +1 dB of presence at 2.7 kHz, an Opus round trip (with an `ffmpeg` on
    /// the `PATH` and the `video` feature; else skipped, with a note) and
    /// -16 LUFS under a peak limiter ([`caramel_release_master`]); ZONOS3's
    /// and Qwen3-TTS's, none.
    pub fn release_master(self) -> Option<TtsAudioStage> {
        match self {
            Self::Caramel => Some(caramel_release_master()),
            Self::Zonos3 | Self::Qwen3Tts => None,
        }
    }

    /// Its kit's entry in bunsen's table ([`tts_kit_factories`]): its
    /// providers, rows and fetch.
    ///
    /// # Errors
    /// When a kit's factory doesn't build.
    pub fn kit(self) -> BunsenResult<Box<dyn KitFactory>> {
        let name = match self {
            Self::Zonos3 => ZONOS3_KIT,
            Self::Qwen3Tts => QWEN3_TTS_KIT,
            Self::Caramel => VOXCPM_KIT,
        };
        tts_kit_factories()?
            .into_iter()
            .find(|kit| kit.kit() == name)
            .ok_or_else(|| BunsenError::invariant(format!("no TTS kit {name}")))
    }

    /// `model` loaded on `device` under `policy`, and its driver over it,
    /// configured by `driver`: the family's engine at the construct's
    /// settings (the release's, with the model's policy over them), with
    /// `flags`' family flags over its take: Qwen3-TTS's code predictor
    /// sampling, Caramel's flow solve and candidates.
    ///
    /// # Errors
    /// As [`TtsFamilyArgs::check`] and [`TtsFlowArgs::take`]; as the
    /// factory's, the tokenizer's, the engine's and the driver's.
    pub fn load(
        self,
        model: &str,
        cache: &ResourceCache,
        device: &Device,
        policy: LoadPolicy,
        driver: TtsDriverConfig,
        flags: &TtsFamilyArgs,
    ) -> BunsenResult<Arc<dyn TtsSynthesizer>> {
        flags.check(self)?;
        let TtsFamilyArgs { predictor, flow } = flags;
        match self {
            Self::Zonos3 => {
                let construct =
                    default_zonos3_factory().load_construct(model, cache, device, policy)?;
                let tokenizer = BunsenTokenizer::from_file(&construct.tokenizer)?;
                let config = construct.engine_config.clone();
                let engine = Zonos3Engine::try_new(construct, tokenizer, config)?;
                Ok(Arc::new(TtsDriver::try_new(engine, driver)?))
            }
            Self::Qwen3Tts => {
                let construct =
                    default_qwen3_tts_factory().load_construct(model, cache, device, policy)?;
                let tokenizer = construct.tokenizer.load()?;
                let mut take = construct.take.clone();
                let sampler = &mut take.code_predictor;
                if let Some(t) = predictor.predictor_temperature {
                    sampler.temperature = t;
                    sampler.sample = t > 0.0;
                }
                if let Some(k) = predictor.predictor_top_k {
                    sampler.top_k = k;
                }
                if let Some(p) = predictor.predictor_top_p {
                    sampler.top_p = p;
                }
                let config = construct.engine_config().with_take(Some(take));
                let engine = Qwen3TtsEngine::try_new(construct, tokenizer, config)?;
                Ok(Arc::new(TtsDriver::try_new(engine, driver)?))
            }
            Self::Caramel => {
                let construct =
                    default_caramel_factory().load_construct(model, cache, device, policy)?;
                let tokenizer = BunsenTokenizer::from_file(&construct.tokenizer)?;
                let config = construct
                    .engine_config()
                    .with_take(flow.take(&construct.take)?);
                let engine = VoxCpmEngine::try_new(construct, tokenizer, config)?;
                Ok(Arc::new(TtsDriver::try_new(engine, driver)?))
            }
        }
    }
}

/// The flags one family alone takes: Qwen3-TTS's code predictor sampling
/// ([`TtsPredictorArgs`]) and Caramel's tone and flow solve
/// ([`TtsFlowArgs`]). Read when the checkpoint loads; each refused for
/// another family, never ignored. For `#[command(flatten)]`.
#[derive(clap::Args, Clone, Debug, Default)]
pub struct TtsFamilyArgs {
    /// Qwen3-TTS's code predictor sampling.
    #[clap(flatten)]
    pub predictor: TtsPredictorArgs,

    /// Caramel's tone, flow solve and candidates.
    #[clap(flatten)]
    pub flow: TtsFlowArgs,
}

impl TtsFamilyArgs {
    /// Checks that each flag given is `family`'s.
    ///
    /// # Errors
    /// As [`TtsPredictorArgs::check`] and [`TtsFlowArgs::check`].
    pub fn check(
        &self,
        family: TtsFamily,
    ) -> BunsenResult<()> {
        self.predictor.check(family)?;
        self.flow.check(family)
    }
}

/// Qwen3-TTS's code predictor sampling: the sampling of the codes after
/// each frame's first, beside the talker's (`--temperature`, `--top-k`,
/// `--top-p`). Read when the checkpoint loads; refused for another family.
#[derive(clap::Args, Clone, Debug, Default)]
pub struct TtsPredictorArgs {
    /// Qwen3-TTS: the code predictor's temperature (the release's 0.9).
    #[arg(long)]
    pub predictor_temperature: Option<f64>,

    /// Qwen3-TTS: the code predictor's top-k (the release's 50).
    ///
    /// The codes kept per choice, the most probable.
    #[arg(long)]
    pub predictor_top_k: Option<usize>,

    /// Qwen3-TTS: the code predictor's top-p (the release's 1.0).
    ///
    /// The probability mass kept per choice.
    #[arg(long)]
    pub predictor_top_p: Option<f64>,
}

impl TtsPredictorArgs {
    /// The flags given.
    fn given(&self) -> Vec<&'static str> {
        [
            (
                "--predictor-temperature",
                self.predictor_temperature.is_some(),
            ),
            ("--predictor-top-k", self.predictor_top_k.is_some()),
            ("--predictor-top-p", self.predictor_top_p.is_some()),
        ]
        .into_iter()
        .filter(|(_, given)| *given)
        .map(|(flag, _)| flag)
        .collect()
    }

    /// Checks that a flag given is `family`'s: Qwen3-TTS's.
    ///
    /// # Errors
    /// [`Constraint`](bunsen::errors::BunsenErrorCategory::Constraint)/[`User`](bunsen::errors::BunsenBlame::User)
    /// for a flag given with a family that has no code predictor, naming
    /// both.
    pub fn check(
        &self,
        family: TtsFamily,
    ) -> BunsenResult<()> {
        match self.given().first() {
            Some(flag) if family != TtsFamily::Qwen3Tts => Err(BunsenError::constraint(format!(
                "{flag} is a {} flag; the checkpoint is a {}",
                TtsFamily::Qwen3Tts.name(),
                family.name()
            ))
            .with_blame(BunsenBlame::User)),
            _ => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use bunsen::errors::BunsenErrorCategory;
    use clap::Parser;

    use super::*;

    #[derive(Parser, Debug)]
    struct Cli {
        #[command(flatten)]
        flags: TtsPredictorArgs,
    }

    fn flags(argv: &[&str]) -> TtsPredictorArgs {
        Cli::try_parse_from([&["tts"], argv].concat())
            .unwrap()
            .flags
    }

    /// The predictor's flags pass for Qwen3-TTS and are refused for ZONOS3
    /// and Caramel, naming both; none pass for any.
    #[test]
    fn test_check() {
        let qwen = flags(&["--predictor-top-k", "20"]);
        qwen.check(TtsFamily::Qwen3Tts).unwrap();
        for family in [TtsFamily::Zonos3, TtsFamily::Caramel] {
            let error = qwen.check(family).unwrap_err();
            assert_eq!(error.category(), BunsenErrorCategory::Constraint);
            let want = format!(
                "--predictor-top-k is a qwen3-tts flag; the checkpoint is a {}",
                family.name()
            );
            assert!(error.to_string().contains(&want), "{error}");
        }
        for family in TtsFamily::ALL {
            TtsPredictorArgs::default().check(family).unwrap();
        }
    }

    /// Both families' flags are checked: each family refuses the other's.
    #[test]
    fn test_family_args_check() {
        #[derive(Parser, Debug)]
        struct FamilyCli {
            #[command(flatten)]
            flags: TtsFamilyArgs,
        }
        let parse = |argv: &[&str]| {
            FamilyCli::try_parse_from([&["tts"], argv].concat())
                .unwrap()
                .flags
        };
        let qwen = parse(&["--predictor-top-p", "0.9"]);
        let caramel = parse(&["--flow-steps", "7"]);
        qwen.check(TtsFamily::Qwen3Tts).unwrap();
        caramel.check(TtsFamily::Caramel).unwrap();
        assert!(qwen.check(TtsFamily::Caramel).is_err());
        assert!(caramel.check(TtsFamily::Qwen3Tts).is_err());
        for family in TtsFamily::ALL {
            TtsFamilyArgs::default().check(family).unwrap();
        }
    }

    /// The family table: each family's name is its `--family` value, its
    /// kit is in bunsen's table with its default checkpoint among the kit's
    /// rows, and its release's normalization and mastering.
    #[test]
    fn test_family_table() {
        use clap::ValueEnum;

        assert_eq!(
            TtsFamily::ALL.map(TtsFamily::name),
            ["zonos3", "qwen3-tts", "caramel"]
        );
        assert_eq!(TtsFamily::value_variants(), TtsFamily::ALL);
        for family in TtsFamily::ALL {
            assert_eq!(TtsFamily::from_str(family.name(), false).unwrap(), family);
            let kit = family.kit().unwrap();
            let rows: Vec<String> = kit
                .rows()
                .unwrap()
                .into_iter()
                .map(|(_, row)| row.name.to_string())
                .collect();
            assert!(
                rows.iter().any(|row| row.ends_with(family.default_model())),
                "{}: {} among {rows:?}",
                family.name(),
                family.default_model()
            );
        }
        assert_eq!(TtsFamily::Caramel.kit().unwrap().kit(), "voxcpm");
        assert_eq!(
            TtsFamily::Caramel.default_model(),
            "cloudy/caramel/caramel-2"
        );
        assert_eq!(
            TtsFamily::Caramel.release_normalization(),
            TextNormalizationConfig::None
        );
        assert_eq!(
            TtsFamily::Caramel.release_master(),
            Some(caramel_release_master())
        );
        for family in [TtsFamily::Zonos3, TtsFamily::Qwen3Tts] {
            assert_eq!(family.release_master(), None, "{}", family.name());
        }
    }
}
