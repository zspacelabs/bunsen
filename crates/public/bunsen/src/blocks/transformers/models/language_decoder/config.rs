//! The configs of an [`LmDecoderModel`].
use alloc::string::ToString;

use burn::{
    config::Config,
    tensor::Device,
};

use super::{
    LmDecoderMeta,
    LmDecoderModel,
    LmStackDecoderConfig,
    LmStackDecoderMeta,
};
use crate::{
    blocks::transformers::{
        decoders::stack::{
            DecoderStackMeta,
            DecoderStackVariantConfig,
        },
        embedding::TokenEmbeddingConfig,
        head::LmHeadConfig,
    },
    burner::module::{
        ModuleInit,
        ToStructureConfig,
    },
    errors::{
        BunsenResult,
        ConstraintError,
        ResultContext,
        Rule,
    },
    ops::transformers::attention::{
        KVCacheConfig,
        KVCacheModel,
    },
};

/// The positions an [`LmDecoderModel`]'s KV cache allocates up front by
/// default: one growth chunk. A caller that knows a decode's length sizes
/// the cache to it.
pub const LM_DECODER_KV_CACHE_PRE_SIZE: usize = 1024;

/// Config for [`LmDecoderModel`], its stack in any of its configs' shapes:
/// what a named model's config lowers to
/// ([`ToStructureConfig`], `Structure = LmDecoderVariantConfig`), so it
/// builds the kit's [`LmDecoderHolder`](super::LmDecoderHolder) through the
/// blanket `ModuleInit`s.
///
/// Lowers to [`LmDecoderStructureConfig`], and builds the model through it.
#[derive(Config, Debug)]
pub struct LmDecoderVariantConfig {
    /// The token embedding.
    pub embedding: TokenEmbeddingConfig,

    /// The output head: tied to the embedding, or a projection of its own.
    pub head: LmHeadConfig,

    /// The decoder stack.
    pub stack: DecoderStackVariantConfig,

    /// The positions a KV cache allocates up front by default.
    #[config(default = "LM_DECODER_KV_CACHE_PRE_SIZE")]
    pub kv_cache_pre_size: usize,
}

impl ToStructureConfig for LmDecoderVariantConfig {
    type Structure = LmDecoderStructureConfig;

    /// # Errors
    /// As the stack's lowering, with a frame naming it.
    fn try_to_structure(&self) -> BunsenResult<LmDecoderStructureConfig> {
        Ok(LmDecoderStructureConfig::new(
            self.embedding.clone(),
            LmStackDecoderConfig::new(
                self.head.clone(),
                self.stack
                    .try_to_structure()
                    .context("lowering an LmDecoderVariantConfig's stack")?,
            )
            .with_kv_cache_pre_size(self.kv_cache_pre_size),
        ))
    }
}

/// The cache the built [`LmDecoderModel`] hands out: its structure's.
///
/// # Panics
/// If the config does not lower ([`try_to_structure`](ToStructureConfig::try_to_structure)'s
/// errors).
impl KVCacheModel for LmDecoderVariantConfig {
    fn kv_cache_config(&self) -> KVCacheConfig {
        self.to_structure().kv_cache_config()
    }
}

/// Structure config for [`LmDecoderModel`]: the embedding, and the
/// decoder's (the head, and the stack unrolled).
///
/// Implements [`LmDecoderMeta`] (once its stack has a layer that attends).
#[derive(Config, Debug)]
pub struct LmDecoderStructureConfig {
    /// The token embedding.
    pub embedding: TokenEmbeddingConfig,

    /// The decoder: the head (tied to the embedding, or a projection of its
    /// own), the stack, and the KV cache's pre-size.
    pub decoder: LmStackDecoderConfig,
}

impl LmDecoderMeta for LmDecoderStructureConfig {
    fn n_vocab(&self) -> usize {
        self.embedding.n_vocab
    }

    fn n_logits(&self) -> usize {
        self.decoder.n_logits()
    }

    fn d_model(&self) -> usize {
        self.embedding.d_model
    }

    fn n_layers(&self) -> usize {
        self.decoder.n_layers()
    }

    fn n_kv_heads(&self) -> usize {
        self.decoder.n_kv_heads()
    }

    fn head_dim(&self) -> usize {
        self.decoder.head_dim()
    }
}

/// The cache the built [`LmDecoderModel`] hands out: its decoder's.
impl KVCacheModel for LmDecoderStructureConfig {
    fn kv_cache_config(&self) -> KVCacheConfig {
        self.decoder.kv_cache_config()
    }
}

impl ModuleInit<LmDecoderModel> for LmDecoderStructureConfig {
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause, for an embedding or head whose width is not
    /// the stack's, or for a tied head whose rows are not the embedding's; and
    /// as the embedding's, head's and stack's builds.
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<LmDecoderModel> {
        self.check_agreement()?;
        Ok(LmDecoderModel {
            embedding: self.embedding.try_init(device)?,
            decoder: self.decoder.try_init(device)?,
        })
    }
}

impl LmDecoderStructureConfig {
    /// The parts agree: the embedding's and the head's widths are the
    /// stack's, and a tied head reads as many rows as the embedding holds.
    /// A stack of no layers has no width; its own build refuses it.
    fn check_agreement(&self) -> BunsenResult<()> {
        let mismatch = |field: &'static str, lhs: (&str, usize), rhs: (&str, usize)| {
            Err(ConstraintError::new(
                "LmDecoderStructureConfig",
                field,
                Rule::Relation {
                    lhs: (lhs.0.into(), lhs.1.to_string()),
                    op: "==",
                    rhs: (rhs.0.into(), rhs.1.to_string()),
                },
            )
            .into())
        };
        if !self.decoder.stack.layers.is_empty() {
            let width = ("stack.d_model", self.decoder.stack.d_model());
            if self.embedding.d_model != width.1 {
                return mismatch(
                    "embedding",
                    ("embedding.d_model", self.embedding.d_model),
                    width,
                );
            }
            if self.decoder.head.d_model != width.1 {
                return mismatch("head", ("head.d_model", self.decoder.head.d_model), width);
            }
        }
        if self.decoder.head.tied && self.decoder.head.n_rows != self.embedding.n_vocab {
            return mismatch(
                "head",
                ("head.n_rows", self.decoder.head.n_rows),
                ("embedding.n_vocab", self.embedding.n_vocab),
            );
        }
        Ok(())
    }
}

/// A holder is built around the model the config builds
/// ([`LmDecoderHolder::from_lm`](super::LmDecoderHolder::from_lm)).
impl<W: super::LmDecoderHolder + burn::module::Module> ModuleInit<W> for LmDecoderStructureConfig {
    /// # Errors
    /// As the model's build.
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<W> {
        Ok(W::from_lm(ModuleInit::<LmDecoderModel>::try_init(
            self, device,
        )?))
    }
}
