//! `language generate fetch`.

use bunsen::errors::BunsenResult;

use crate::{
    chat::LmFamily,
    generate::generate_menu,
    support::FetchArgs,
};

/// Fetches checkpoints into the weights cache.
///
/// Each name chooses as `generate run --model` does, held to the device a run
/// would load it on: a name of several builds the one that fits, a build too
/// large for it refused (`--ignore-fit` fetches it anyway).
#[derive(clap::Args, Debug)]
pub struct GenerateFetchCommand {
    #[clap(flatten)]
    fetch: FetchArgs,

    /// The family the names are chosen among; every text family's when
    /// omitted.
    ///
    /// Names an `hf:org/repo`'s family, which its `config.json` says
    /// otherwise.
    #[arg(long, value_enum)]
    family: Option<LmFamily>,

    /// Checkpoint names, as `--model` takes them (`list` shows them).
    #[arg(required = true)]
    names: Vec<String>,
}

impl GenerateFetchCommand {
    pub fn run(&self) -> BunsenResult<()> {
        self.fetch.run(&self.names, |name, fit, cache| {
            let choice = generate_menu(self.family)?
                .with_fit(fit)
                .choose(&[name.to_string()], &Default::default())?;
            let name = choice.spec();
            let family = LmFamily::of_choice(self.family, &choice);
            LmFamily::or_of_ref(family, &name, cache)?.fetch(&name, cache)
        })
    }
}
