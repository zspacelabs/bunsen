//! [`DecodeArgs`]: how a chat's replies or a text's continuation are decoded.

use bunsen::{
    kits::support::model_config::GenerationPolicy,
    ops::transformers::attention::KVCacheStorage,
};

use crate::language::chat::{
    ChatSessionConfig,
    SamplingArgs,
    search_config,
};

/// How each output is decoded: its sampling (and `--stats`), and the KV
/// cache it is decoded on. `language chat` and `language generate` flatten
/// it (`#[command(flatten)]`); each states its own `--max-new-tokens`, whose
/// default is its own.
#[derive(clap::Args, Debug, Clone)]
pub struct DecodeArgs {
    #[clap(flatten)]
    pub sampling: SamplingArgs,

    /// The positions the KV cache holds; the checkpoint's trained length by
    /// default.
    #[arg(long)]
    pub context: Option<usize>,

    /// How the KV cache stores its history.
    #[arg(long, value_enum, default_value_t = KvStorageArg::Auto)]
    kv_storage: KvStorageArg,
}

/// `--kv-storage`: a [`KVCacheStorage`], by name.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
enum KvStorageArg {
    Auto,
    Concat,
    PerLayer,
    MultiLayer,
}

impl KvStorageArg {
    /// The storage it names.
    fn storage(self) -> KVCacheStorage {
        match self {
            Self::Auto => KVCacheStorage::Auto,
            Self::Concat => KVCacheStorage::Concat,
            Self::PerLayer => KVCacheStorage::PerLayer,
            Self::MultiLayer => KVCacheStorage::MultiLayer,
        }
    }
}

impl DecodeArgs {
    /// The session config these flags give over `generation`, the
    /// checkpoint's generation policy, each output at most `max_new_tokens`
    /// long: its search ([`SamplingArgs::search`] over [`search_config`]),
    /// the context and the cache's storage.
    pub fn config(
        &self,
        generation: &GenerationPolicy,
        max_new_tokens: usize,
    ) -> ChatSessionConfig {
        ChatSessionConfig::new()
            .with_max_new_tokens(max_new_tokens)
            .with_search(Some(self.sampling.search(search_config(generation))))
            .with_context(self.context)
            .with_storage(self.kv_storage.storage())
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;

    /// The KV cache flags reach the session's config, beside the length.
    #[test]
    fn test_config() {
        #[derive(clap::Parser, Debug)]
        struct Args {
            #[clap(flatten)]
            decode: DecodeArgs,
        }
        let decode = Args::try_parse_from(["run"]).unwrap().decode;
        assert_eq!(decode.kv_storage, KvStorageArg::Auto);
        let config = decode.config(&GenerationPolicy::default(), 128);
        assert_eq!(
            (config.max_new_tokens, config.context, config.storage),
            (128, None, KVCacheStorage::Auto)
        );

        let decode = Args::try_parse_from(["run", "--context", "512", "--kv-storage", "per-layer"])
            .unwrap()
            .decode;
        let config = decode.config(&GenerationPolicy::default(), 1024);
        assert_eq!(
            (config.max_new_tokens, config.context, config.storage),
            (1024, Some(512), KVCacheStorage::PerLayer)
        );
    }
}
