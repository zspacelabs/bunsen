//! `generate`.

use std::io::Write;

use bunsen::{
    errors::{
        BunsenError,
        BunsenResult,
        sys_at,
    },
    kits::support::decoding::SearchConfig,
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
        ChatBackend,
        ChatSessionConfig,
        search_config,
    },
    generate::{
        GenerateFamily,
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
pub struct GenerateCommand {
    #[clap(flatten)]
    run: ModelRunArgs,

    /// The checkpoint, chosen among every text family's builds by `--model`
    /// and `--select`: a row, or a row's training checkpoint as
    /// `row@revision` (`olmicro-275m-base@stage1-step0161186`). Olmicro's
    /// 275M when nothing is named; an `hf:org/repo` is an Olmicro.
    #[clap(flatten)]
    choose: ChooseArgs,

    /// The most tokens the continuation has.
    #[arg(long, default_value_t = 128)]
    max_new_tokens: usize,

    /// Decode greedily, whatever the checkpoint's generation defaults say.
    #[arg(long)]
    greedy: bool,

    /// The sampling temperature, over the checkpoint's.
    #[arg(long)]
    temperature: Option<f64>,

    /// Sample from the top-k tokens only, over the checkpoint's.
    #[arg(long)]
    top_k: Option<usize>,

    /// Sample from the top-p nucleus only, over the checkpoint's.
    #[arg(long)]
    top_p: Option<f64>,

    /// Seed the device's random numbers, for a repeatable sampled
    /// continuation.
    #[arg(long)]
    seed: Option<u64>,

    /// Print the model and the continuation's token counts and speeds, to
    /// stderr.
    #[arg(long)]
    stats: bool,

    /// The text to continue; stdin when omitted.
    prompt: Option<String>,
}

impl GenerateCommand {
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
            generate_menu,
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
        if let Some(seed) = self.seed {
            device.seed(seed);
        }
        let chosen = self
            .choose
            .choose(generate_menu()?, &[], self.choose.fit(&device, policy))?;
        // The family is the chosen row's, asked of its bare name: a lookup
        // checks the presets and the patch, and a preset the row lacks would
        // read as no family at all.
        let row = chosen.choice.spec();
        let family = GenerateFamily::of(&row)?
            .ok_or_else(|| BunsenError::policy(format!("{row}: no text family's checkpoint")))?;
        let name = chosen.spec;
        let (bundle, build) = family.load(&name, &cache, &device, policy)?;
        log_build(&name, &build);
        let model = text_model(bundle)?;

        let defaults = search_config(model.generation());
        let search = if self.greedy {
            SearchConfig::new()
        } else {
            SearchConfig {
                temperature: self.temperature.unwrap_or(defaults.temperature),
                top_k: self.top_k.or(defaults.top_k),
                top_p: self.top_p.or(defaults.top_p),
                ..defaults
            }
        };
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
        if self.stats {
            let rate = |n: usize, t: std::time::Duration| n as f64 / t.as_secs_f64().max(1e-9);
            eprintln!("[model {name}]");
            eprintln!(
                "[{:?}; prompt {} tokens in {:.2} s ({:.0} tok/s); continuation {} tokens in {:.2} s ({:.1} tok/s); {:?}]",
                model.backend().float_dtype(),
                reply.prompt_tokens,
                reply.prefill_time.as_secs_f64(),
                rate(reply.prefilled_tokens, reply.prefill_time),
                reply.ids.len(),
                reply.decode_time.as_secs_f64(),
                rate(reply.ids.len(), reply.decode_time),
                reply.stop,
            );
        }
        drop(session);
        drop(model);
        device.close()
    }
}
