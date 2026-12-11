//! `speech transcribe presets fetch`.

use bunsen::{
    errors::BunsenResult,
    kits::speech::vad::silero_vad::pretrained::default_silero_factory,
};

use crate::{
    asr::{
        AsrFamily,
        AsrKit,
        Emission,
        Mode,
        construct_config,
        lookup,
    },
    support::{
        FetchArgs,
        fetch_fitting,
        print_fetched,
    },
};

/// Brings every file the named presets run into the weights cache, and
/// prints where each one is: a deployment that runs offline fills its cache
/// this way ahead of time. The models are the ones the presets choose on the
/// device, as `transcribe` and `live` choose them.
#[derive(clap::Args, Debug)]
pub struct AsrPresetsFetchCommand {
    #[clap(flatten)]
    fetch: FetchArgs,

    /// Presets, by name or alias (`presets` lists them).
    #[arg(required = true)]
    names: Vec<String>,
}

impl AsrPresetsFetchCommand {
    pub fn run(&self) -> BunsenResult<()> {
        let (cache, fit) = self.fetch.open()?;
        let mut models: Vec<(AsrFamily, String)> = Vec::new();
        let mut vad = false;
        for name in &self.names {
            let preset = lookup(name)?;
            for mode in [Mode::Offline, Mode::Live] {
                let recipe = preset.recipe(mode, fit)?;
                let model = (recipe.engine.family, recipe.engine.model);
                if !models.contains(&model) {
                    models.push(model);
                }
                vad |= recipe.emission != Emission::Offline;
            }
        }
        // The presets chose the models, held to the fit already.
        let mut out = std::io::stdout().lock();
        for (family, model) in models {
            let (id, loaded) = AsrKit::Asr(family).fetch(&model, None, &cache)?;
            print_fetched(&mut out, &id, &loaded, self.fetch.verify)?;
        }
        if vad {
            let vad_model = &construct_config().vad;
            let (id, loaded) = fetch_fitting(&default_silero_factory()?, vad_model, None, &cache)?;
            print_fetched(&mut out, &id, &loaded, self.fetch.verify)?;
        }
        Ok(())
    }
}
