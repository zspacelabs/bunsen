//! `language generate run`.

use std::io::Write;

use bunsen::errors::{
    BunsenResult,
    sys_at,
};
use bunsen_app::{
    logging::{
        LevelFilter,
        LogPolicy,
    },
    run::{
        ModelRun,
        ModelRunArgs,
    },
};

use crate::{
    chat::{
        ChatSessionConfig,
        LmFamily,
        SamplingArgs,
        search_config,
    },
    generate::{
        generate_menu,
        text_model,
    },
    support::{
        ChooseArgs,
        log_build,
        text_or_stdin,
    },
};

/// Continues a text with a language model, from the command line or stdin.
#[derive(clap::Args, Debug)]
pub struct GenerateRunCommand {
    #[clap(flatten)]
    run: ModelRunArgs,

    /// The family `--model` chooses among; every text family when omitted.
    ///
    /// Its default checkpoint when nothing is named (`olmo`'s, Olmicro's
    /// 275M); names an `hf:org/repo`'s family, which its `config.json` says
    /// otherwise.
    #[arg(long, value_enum)]
    family: Option<LmFamily>,

    /// The checkpoint, chosen among the text families' builds by `--model`
    /// and `--select`: a row, or a row's training checkpoint as
    /// `row@revision` (`olmicro-275m-base@stage1-step0161186`). Olmicro's
    /// 275M when nothing is named.
    #[clap(flatten)]
    choose: ChooseArgs,

    /// The most tokens the continuation has.
    #[arg(long, default_value_t = 128)]
    max_new_tokens: usize,

    #[clap(flatten)]
    sampling: SamplingArgs,

    /// The text to continue; stdin when omitted.
    prompt: Option<String>,
}

impl GenerateRunCommand {
    /// Continues the prompt with the checkpoint `--model` names, streaming the
    /// continuation to stdout; first, `--select-help` and `--model list`
    /// ([`ChooseArgs::answer_early`]).
    ///
    /// # Errors
    /// As choosing, loading and decoding.
    pub fn run(&self) -> BunsenResult<()> {
        self.run
            .init_logging(LogPolicy::new(LevelFilter::Warn, LevelFilter::Warn))?;
        if self.choose.answer_early_on(
            || generate_menu(self.family),
            &self.run.device,
            self.run.load_policy(),
            &[],
        )? {
            return Ok(());
        }
        let prompt = text_or_stdin(self.prompt.as_deref())?;
        let ModelRun {
            cache,
            device,
            policy,
        } = self.run.open()?;
        self.sampling.seed_device(&device);
        let chosen = self.choose.choose(
            generate_menu(self.family)?,
            &[],
            self.choose.fit(&device, policy),
        )?;
        // The family is the chosen row's, asked of its bare name: a lookup
        // checks the presets and the patch, and a preset the row lacks would
        // read as no family at all.
        let family = LmFamily::of_choice(self.family, &chosen.choice);
        let family = LmFamily::or_of_ref(family, &chosen.choice.spec(), &cache)?;
        let name = chosen.spec;
        let (model, build) = family.load(&name, &cache, &device, policy)?;
        log_build(&name, &build);
        let model = text_model(model)?;

        let defaults = search_config(model.generation());
        let search = self.sampling.search(defaults);
        let config = ChatSessionConfig::new()
            .with_max_new_tokens(self.max_new_tokens)
            .with_search(Some(search));
        let mut session = model.session(config, &device);
        let mut out = std::io::stdout().lock();
        let mut failed = None;
        let reply = session.send(&prompt, &mut |delta| {
            if let Err(e) = out.write_all(delta.as_bytes()).and_then(|()| out.flush()) {
                failed.get_or_insert(e);
            }
        })?;
        writeln!(out).map_err(sys_at("write to", "stdout"))?;
        if let Some(e) = failed {
            return Err(sys_at("write to", "stdout")(e));
        }
        self.sampling
            .print_stats(&name, model.backend().float_dtype(), &reply, "continuation");
        drop(session);
        drop(model);
        device.close()
    }
}
