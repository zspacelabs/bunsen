//! `speech transcribe fetch`.

use bunsen::{
    data::builds::LookupExpr,
    errors::{
        BunsenError,
        BunsenResult,
    },
};

use crate::{
    asr::{
        AsrFamily,
        AsrKit,
    },
    support::FetchArgs,
};

/// Brings every file of the named models into the weights cache, fetching
/// what is not local, and prints where each one is: a deployment that
/// runs offline fills its cache this way ahead of time.
#[derive(clap::Args, Debug)]
pub struct AsrTranscribeFetchCommand {
    #[clap(flatten)]
    fetch: FetchArgs,

    /// The family the names are models of.
    ///
    /// The family that lists each name, when omitted. Needed for a name no
    /// family lists (`hf:org/repo`, a Whisper checkpoint's path).
    #[arg(long, value_enum)]
    family: Option<AsrFamily>,

    /// Model names, as `--model` takes them (`list` shows them).
    #[arg(required = true)]
    names: Vec<String>,
}

impl AsrTranscribeFetchCommand {
    pub fn run(&self) -> BunsenResult<()> {
        self.fetch.run(&self.names, |name, fit, cache| {
            let family = match self.family {
                Some(family) => family,
                None => listing_family(name)?,
            };
            AsrKit::Asr(family).fetch(name, fit, cache)
        })
    }
}

/// The one family that lists `name`.
///
/// # Errors
/// As [`LookupExpr::parse`] and [`AsrFamily::listing`];
/// [`Policy`](bunsen::errors::BunsenErrorKind::Policy) when no family, or more
/// than one, lists it: `--family` names one.
fn listing_family(name: &str) -> BunsenResult<AsrFamily> {
    let bare = LookupExpr::parse(name)?.name;
    match AsrFamily::listing(&bare)?.as_slice() {
        [family] => Ok(*family),
        [] => Err(BunsenError::policy(format!(
            "{name}: no family lists it; `--family` names its family"
        ))),
        many => {
            let names: Vec<&str> = many.iter().map(|f| f.name()).collect();
            Err(BunsenError::policy(format!(
                "{name}: {} each list it; `--family` names one",
                names.join(" and ")
            )))
        }
    }
}
