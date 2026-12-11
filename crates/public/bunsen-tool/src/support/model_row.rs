//! A checkpoint's row, as the `list` commands print it.

use std::sync::Arc;

use bunsen::data::{
    builds::BuildProvider,
    catalog::ResolvedBuild,
    resources::ResourceCache,
};
use bunsen_app::cache::human_bytes;

use crate::support::preset_lines;

/// A `list`'s providers, each by its name and description, in search order:
///
/// ```text
/// providers:
///   catalog: A Qwen3-architecture causal LM, as transformers lays it out.
///   hf: Hugging Face repos by ref: `hf:org/repo` is its safetensors checkpoint ...
/// ```
pub fn print_providers(providers: &[Arc<dyn BuildProvider>]) {
    println!("providers:");
    for provider in providers {
        println!("  {}: {}", provider.name(), provider.description());
    }
}

/// One row of a checkpoint `list`: its id, aliases, description, size,
/// dtypes, license and origin, its presets, and each file as its path in its
/// repo, its format and its state in `cache`; under `urls`, its first source
/// too.
///
/// ```text
/// catalog:nanochat-students/rl-d20 (default)
///   aliases: nanochat-d20-rl
///   nanochat-students' d20 after its RL stage (step 650): upstream's 2025 model, 561M, chat
///   license: MIT
///   origin: https://huggingface.co/nanochat-students/rl-d20
///   checkpoint: model_000650.pt (pytorch) [cached]
///     url: https://huggingface.co/nanochat-students/rl-d20/resolve/22fbb6a8.../model_000650.pt
/// ```
pub fn print_model_row(
    cache: &ResourceCache,
    id: &str,
    row: &ResolvedBuild,
    default: &str,
    urls: bool,
) {
    let default = if row.name == default {
        " (default)"
    } else {
        ""
    };
    println!();
    println!("{id}{default}");
    if !row.aliases.is_empty() {
        let aliases: Vec<&str> = row.aliases.iter().map(|a| a.leaf()).collect();
        println!("  aliases: {}", aliases.join(", "));
    }
    println!("  {}", row.description);
    let resources = row.resource_set();
    if let Some(size) = resources.size() {
        println!("  size: {}", human_bytes(size));
    }
    let dtypes = resources.dtypes();
    if !dtypes.is_empty() {
        println!("  dtype: {}", dtypes.join(", "));
    }
    println!("  license: {}", row.license.as_deref().unwrap_or("unknown"));
    if let Some(origin) = &row.origin {
        println!("  origin: {origin}");
    }
    for line in preset_lines(&row.presets) {
        println!("{line}");
    }
    for (key, r) in &resources.resources {
        println!(
            "  {key}: {} ({}) [{}]",
            r.file,
            r.format.as_deref().unwrap_or("unlabeled"),
            cache.status(r)
        );
        if urls && !r.sources.is_empty() {
            println!("    {}", r.sources[0]);
        }
    }
}
