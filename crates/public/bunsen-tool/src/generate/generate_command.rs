//! `generate`.

use std::io::{
    Read,
    Write,
};

use bunsen::{
    errors::{
        BunsenError,
        BunsenResult,
        sys_at,
    },
    kits::support::decoding::SearchConfig,
};
use bunsen_app::{
    cache::WeightsCacheArgs,
    device::BackendArgs,
    logging::{
        LevelFilter,
        LogArgs,
        LogPolicy,
    },
    precision::MinPrecisionArgs,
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
        with_patch,
        with_presets,
    },
};

/// Continues a text with a language model, from the command line or stdin.
#[derive(clap::Args, Debug)]
pub struct GenerateCommand {
    #[clap(flatten)]
    logging: LogArgs,

    #[clap(flatten)]
    cache: WeightsCacheArgs,

    /// The device. The checkpoint loads at the precision it ships in where
    /// the device accelerates it, else in f32: bf16 on cuda and metal, f32 on
    /// vulkan, wgpu and the CPU (`LoadPolicy::performance`); `--min-precision`
    /// puts a floor under that.
    #[clap(flatten)]
    device: BackendArgs,

    /// The narrowest float the checkpoint's weights are placed in.
    #[clap(flatten)]
    precision: MinPrecisionArgs,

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
        self.logging
            .init(LogPolicy::new(LevelFilter::Warn, LevelFilter::Warn))?;
        let fit = || {
            self.choose
                .open_fit(&self.device, self.precision.load_policy())
        };
        if self.choose.answer_early(generate_menu, fit, &[])? {
            return Ok(());
        }
        let prompt = match &self.prompt {
            Some(prompt) => prompt.clone(),
            None => {
                let mut text = String::new();
                std::io::stdin()
                    .read_to_string(&mut text)
                    .map_err(sys_at("read", "stdin"))?;
                text
            }
        };
        let cache = self.cache.init()?;
        let device = self.device.open()?;
        if let Some(seed) = self.seed {
            device.seed(seed);
        }
        let policy = self.precision.load_policy();
        let flags = self.choose.flags(&[])?;
        let fit = self.choose.fit(&device, policy);
        let mut name = generate_menu()?
            .with_fit(fit)
            .choose(&self.choose.model, &flags)?
            .spec();
        // The family is the chosen row's, asked before presets and a patch
        // join the name: a lookup checks them, and a preset the row lacks
        // would read as no family at all.
        let family = GenerateFamily::of(&name)?
            .ok_or_else(|| BunsenError::policy(format!("{name}: no text family's checkpoint")))?;
        let presets: Vec<&str> = flags.presets.presets.iter().map(String::as_str).collect();
        if !presets.is_empty() {
            name = with_presets(&name, &presets)?;
        }
        if let Some(patch) = self.choose.patch()? {
            name = with_patch(&name, &patch)?;
        }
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
