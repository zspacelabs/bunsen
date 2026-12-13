//! [`SamplingArgs`]: how a reply is decoded, and `--stats`.

use std::time::Duration;

use bunsen::kits::support::decoding::SearchConfig;
use burn::tensor::{
    DType,
    Device,
};

use crate::language::chat::ChatReply;

/// How a reply or a continuation is decoded, over the checkpoint's
/// generation defaults, and whether its numbers are printed: for
/// `#[command(flatten)]`.
#[derive(clap::Args, Debug, Clone, Default)]
pub struct SamplingArgs {
    /// Decode greedily, whatever the checkpoint's generation defaults say.
    #[arg(long)]
    pub greedy: bool,

    /// The sampling temperature, over the checkpoint's.
    #[arg(long)]
    pub temperature: Option<f64>,

    /// Sample from the top-k tokens only, over the checkpoint's.
    #[arg(long)]
    pub top_k: Option<usize>,

    /// Sample from the top-p nucleus only, over the checkpoint's.
    #[arg(long)]
    pub top_p: Option<f64>,

    /// Seed the device's random numbers, for a repeatable sampled output.
    #[arg(long)]
    pub seed: Option<u64>,

    /// Print the model and the output's token counts and speeds, to stderr.
    ///
    /// After each output: the model's lookup expression (its name and
    /// presets) on a line of its own, then the counts and speeds.
    #[arg(long)]
    pub stats: bool,
}

impl SamplingArgs {
    /// The search these flags ask for over `defaults` (the checkpoint's,
    /// [`search_config`](crate::language::chat::search_config)): greedy, or sampled
    /// with each flag given over its default.
    pub fn search(
        &self,
        defaults: SearchConfig,
    ) -> SearchConfig {
        if self.greedy {
            SearchConfig::new()
        } else {
            SearchConfig {
                temperature: self.temperature.unwrap_or(defaults.temperature),
                top_k: self.top_k.or(defaults.top_k),
                top_p: self.top_p.or(defaults.top_p),
                ..defaults
            }
        }
    }

    /// Seeds `device`'s random numbers with `--seed`, if given.
    pub fn seed_device(
        &self,
        device: &Device,
    ) {
        if let Some(seed) = self.seed {
            device.seed(seed);
        }
    }

    /// With `--stats`, prints `model` (the lookup expression loaded) and
    /// `reply`'s numbers to stderr: the float dtype it ran in, its prompt
    /// and prefill, and its `output` (`reply`, `continuation`).
    pub fn print_stats(
        &self,
        model: &str,
        dtype: DType,
        reply: &ChatReply,
        output: &str,
    ) {
        if !self.stats {
            return;
        }
        let rate = |n: usize, t: Duration| n as f64 / t.as_secs_f64().max(1e-9);
        eprintln!("[model {model}]");
        eprintln!(
            "[{dtype:?}; prompt {} tokens, {} prefilled in {:.2} s ({:.0} tok/s); {output} {} tokens in {:.2} s ({:.1} tok/s); {:?}]",
            reply.prompt_tokens,
            reply.prefilled_tokens,
            reply.prefill_time.as_secs_f64(),
            rate(reply.prefilled_tokens, reply.prefill_time),
            reply.ids.len(),
            reply.decode_time.as_secs_f64(),
            rate(reply.ids.len(), reply.decode_time),
            reply.stop,
        );
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;

    #[derive(Parser, Debug)]
    struct Args {
        #[command(flatten)]
        sampling: SamplingArgs,
    }

    fn sampling(argv: &[&str]) -> SamplingArgs {
        Args::try_parse_from(std::iter::once("x").chain(argv.iter().copied()))
            .unwrap()
            .sampling
    }

    /// `--greedy` is greedy whatever the defaults; otherwise each flag given
    /// is over its default, and the rest are the defaults'.
    #[test]
    fn test_search() {
        let defaults = SearchConfig::new()
            .with_temperature(0.6)
            .with_top_k(Some(20))
            .with_top_p(Some(0.95));
        assert_eq!(sampling(&[]).search(defaults.clone()), defaults);
        assert_eq!(
            sampling(&["--greedy", "--temperature", "0.9"]).search(defaults.clone()),
            SearchConfig::new()
        );
        assert_eq!(
            sampling(&["--temperature", "0.9", "--top-k", "5"]).search(defaults.clone()),
            defaults.with_temperature(0.9).with_top_k(Some(5))
        );
    }
}
