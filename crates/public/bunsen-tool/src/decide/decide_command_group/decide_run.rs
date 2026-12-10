//! `decide run`.

use std::{
    io::Read,
    path::{
        Path,
        PathBuf,
    },
};

use bunsen::{
    errors::{
        BunsenError,
        BunsenResult,
        sys_at,
    },
    kits::{
        language::decision::laya::{
            LayaAnswer,
            LayaConstruct,
            LayaRequest,
            LayaSpecials,
            pretrained::default_laya_factory,
        },
        support::tokens::BunsenTokenizer,
    },
};
use bunsen_app::{
    cache::WeightsCacheArgs,
    device::BackendArgs,
    logging::{
        LogArgs,
        LogPolicy,
    },
    precision::MinPrecisionArgs,
};
use burn::tensor::Device;
use log::LevelFilter;

use crate::{
    decide::{
        choose_decide_model,
        decide_menu,
    },
    support::{
        ChooseArgs,
        Format,
        with_patch,
        with_presets,
    },
};

/// Answers a request's questions.
#[derive(clap::Args, Debug)]
pub struct DecideRunCommand {
    #[clap(flatten)]
    logging: LogArgs,

    #[clap(flatten)]
    cache: WeightsCacheArgs,

    /// The device. The checkpoint loads at the precision it ships in (f16)
    /// where the device accelerates it, else in f32
    /// (`LoadPolicy::performance`); `--min-precision` puts a floor under that.
    #[clap(flatten)]
    device: BackendArgs,

    /// The narrowest float the checkpoint's weights are placed in.
    #[clap(flatten)]
    precision: MinPrecisionArgs,

    /// The checkpoint, chosen among Laya's builds by `--model` and
    /// `--select`; the default checkpoint when nothing is named.
    #[clap(flatten)]
    choose: ChooseArgs,

    /// The results' format: YAML, or JSON on one line.
    #[arg(long, value_enum, default_value_t = Format::Yml)]
    format: Format,

    /// The request; stdin when omitted.
    input: Option<PathBuf>,
}

impl DecideRunCommand {
    /// Answers the request; first, `--select-help` and `--model list`
    /// ([`ChooseArgs::answer_early`]).
    pub fn run(&self) -> BunsenResult<()> {
        self.logging
            .init(LogPolicy::new(LevelFilter::Warn, LevelFilter::Warn))?;
        let fit = || {
            self.choose
                .open_fit(&self.device, self.precision.load_policy())
        };
        if self.choose.answer_early(decide_menu, fit, &[])? {
            return Ok(());
        }
        let request = read_request(self.input.as_deref())?;
        let cache = self.cache.init()?;
        let device = self.device.open()?;
        let flags = self.choose.flags(&[])?;
        let fit = self.choose.fit(&device, self.precision.load_policy());
        let mut model = choose_decide_model(&self.choose.model, &flags, fit)?;
        if !flags.presets.presets.is_empty() {
            let presets: Vec<&str> = flags.presets.presets.iter().map(String::as_str).collect();
            model = with_presets(&model, &presets)?;
        }
        if let Some(patch) = self.choose.patch()? {
            model = with_patch(&model, &patch)?;
        }
        let construct = default_laya_factory()?.load_construct(
            &model,
            &cache,
            &device,
            self.precision.load_policy(),
        )?;
        let answers = decide(&construct, &request, &device)?;
        print!("{}", self.format.render(&answers, "the results")?);
        Ok(())
    }
}

/// A request, from `path` or stdin, as YAML (JSON among it).
///
/// # Errors
/// [`InvalidResource`](bunsen::errors::BunsenErrorKind::InvalidResource) for
/// a document that is not a request; a read's failure.
fn read_request(path: Option<&Path>) -> BunsenResult<LayaRequest> {
    let (text, source) = match path {
        Some(path) => (
            std::fs::read_to_string(path).map_err(sys_at("read", path))?,
            path.display().to_string(),
        ),
        None => {
            let mut text = String::new();
            std::io::stdin()
                .read_to_string(&mut text)
                .map_err(sys_at("read", "stdin"))?;
            (text, "stdin".to_string())
        }
    };
    parse_request(&text).map_err(|e| e.context(source))
}

/// A request, parsed from YAML (JSON among it).
///
/// # Errors
/// [`InvalidResource`](bunsen::errors::BunsenErrorKind::InvalidResource) for
/// a document that is not a request.
fn parse_request(text: &str) -> BunsenResult<LayaRequest> {
    serde_saphyr::from_str(text)
        .map_err(|e| BunsenError::invalid_resource(format!("a decision request: {e}")))
}

/// The request's questions answered by `construct`'s model, its tokenizer
/// and specials read from its files.
///
/// # Errors
/// As the tokenizer's files, and
/// [`LayaModel::decide`](bunsen::kits::language::decision::laya::LayaModel::decide).
fn decide(
    construct: &LayaConstruct,
    request: &LayaRequest,
    device: &Device,
) -> BunsenResult<Vec<LayaAnswer>> {
    let missing =
        |what: &str| BunsenError::invalid_resource(format!("a Laya checkpoint without its {what}"));
    let tokenizer = BunsenTokenizer::from_file(
        construct
            .tokenizer()
            .ok_or_else(|| missing("tokenizer.json"))?,
    )?;
    let config_path = construct
        .tokenizer_config()
        .ok_or_else(|| missing("tokenizer_config.json"))?;
    let config = std::fs::read_to_string(config_path).map_err(sys_at("read", config_path))?;
    let specials = LayaSpecials::from_tokenizer_config(&config, &tokenizer)?;
    construct.model.decide(
        &tokenizer,
        &specials,
        &construct.agent,
        &request.context,
        &request.choices,
        device,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const REQUEST: &str = r#"
context: "the call failed twice"
choices:
  - type: choice
    question: "which next?"
    options: [retry, {escalate: "hand it to a person"}, close]
  - type: noul
    question: "is the user satisfied?"
  - type: score
    question: "how urgent?"
    options: [low, high]
"#;

    /// A YAML request reads into the kit's own types; a JSON one too.
    #[test]
    fn test_parse_request() {
        let request = parse_request(REQUEST).unwrap();
        assert_eq!(request.context, "the call failed twice");
        assert_eq!(request.choices.len(), 3);
        assert_eq!(
            request.choices[0].rendered_options(),
            ["retry", "escalate: hand it to a person", "close"]
        );
        let json = serde_json::to_string(&request).unwrap();
        assert_eq!(parse_request(&json).unwrap(), request);
        assert!(
            parse_request("choices: []").is_err(),
            "a request has a context"
        );
    }

    /// The results render with each option's probability by its key, in
    /// order.
    #[test]
    fn test_render() {
        let request = parse_request(REQUEST).unwrap();
        let answers = vec![LayaAnswer::new(
            &request.choices[0],
            vec![0.25, 0.5, 0.25],
            0.1,
        )];
        let yaml = Format::Yml.render(&answers, "the results").unwrap();
        assert!(yaml.contains("answer: escalate"), "{yaml}");
        let retry = yaml.find("retry").unwrap();
        let close = yaml.find("close").unwrap();
        assert!(retry < close, "in order: {yaml}");
        let json = Format::Json.render(&answers, "the results").unwrap();
        assert!(
            json.contains(r#""probabilities":{"retry":0.25,"escalate":0.5,"close":0.25}"#),
            "{json}"
        );
    }
}
