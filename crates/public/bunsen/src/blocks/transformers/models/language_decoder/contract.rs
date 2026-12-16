//! [`LmContractMeta`], a kit's contract config's meta.
use alloc::string::ToString;

use burn::tensor::FloatDType;

use super::LmDecoderMeta;
use crate::{
    blocks::transformers::{
        embedding::TokenEmbeddingConfig,
        head::LmHeadConfig,
    },
    errors::{
        BunsenResult,
        ConstraintError,
        Rule,
        WithOkOrPanic,
    },
};

/// Common meta for a kit's contract config: a named model's config that
/// lowers to an [`LmDecoderModel`](super::LmDecoderModel), through
/// [`LmDecoderVariantConfig`](super::LmDecoderVariantConfig).
///
/// Beside [`LmDecoderMeta`]'s geometry, it answers the head's tying and
/// logits dtype and the KV cache's pre-size, and gives the parts such a
/// config builds alike: the head ([`lm_head`](Self::lm_head)), a plain token
/// table ([`plain_embedding`](Self::plain_embedding)), and the config of the
/// model's first layers alone ([`try_first_layers`](Self::try_first_layers)).
///
/// A contract config's
/// [`KVCacheModel`](crate::ops::transformers::attention::KVCacheModel) is its
/// structure's (`self.to_structure().kv_cache_config()`): the cache the built
/// model hands out.
pub trait LmContractMeta: LmDecoderMeta {
    /// Whether the output head is the token embedding's table; otherwise it
    /// is a linear map of its own.
    fn tied_head(&self) -> bool;

    /// The dtype the logits leave the model in; `None`, the model's.
    fn logits_dtype(&self) -> Option<FloatDType>;

    /// The positions the model's KV cache allocates up front by default.
    fn kv_cache_pre_size(&self) -> usize;

    /// This config cut to its first `n` layers, `n` at most
    /// [`n_layers`](LmDecoderMeta::n_layers): what
    /// [`try_first_layers`](Self::try_first_layers) returns once it has
    /// checked `n`. A config whose layers differ by kind keeps the first `n`
    /// kinds.
    fn truncate_layers(
        self,
        n: usize,
    ) -> Self
    where
        Self: Sized;

    /// The output head the model is built with. By default, tied to the
    /// embedding or a projection of its own ([`tied_head`](Self::tied_head)),
    /// with no bias, its logits in [`logits_dtype`](Self::logits_dtype); a
    /// config whose head does more (a soft-cap) gives its own.
    fn lm_head(&self) -> LmHeadConfig {
        LmHeadConfig::new(self.d_model(), self.n_vocab())
            .with_tied(self.tied_head())
            .with_logits_dtype(self.logits_dtype())
    }

    /// A plain token embedding: `n_vocab` rows of `d_model`, unscaled and
    /// unnormalized.
    fn plain_embedding(&self) -> TokenEmbeddingConfig {
        TokenEmbeddingConfig::new(self.n_vocab(), self.d_model())
    }

    /// This config's first `n` layers alone: a slice of the model, which
    /// loads from the whole checkpoint (the later layers' tensors are never
    /// read). What checks a model too large for a device on one: its first
    /// layers' hidden states against a reference's.
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause, if `n` is more than the layers.
    fn try_first_layers(
        self,
        n: usize,
    ) -> BunsenResult<Self>
    where
        Self: Sized,
    {
        let n_layers = self.n_layers();
        if n > n_layers {
            return Err(ConstraintError::new(
                "LmContractMeta::try_first_layers",
                "n",
                Rule::Relation {
                    lhs: ("n".into(), n.to_string()),
                    op: "<=",
                    rhs: ("n_layers".into(), n_layers.to_string()),
                },
            )
            .into());
        }
        Ok(self.truncate_layers(n))
    }

    /// [`try_first_layers`](Self::try_first_layers), panicking on its error.
    ///
    /// # Panics
    /// If `n` is more than the layers.
    #[track_caller]
    fn first_layers(
        self,
        n: usize,
    ) -> Self
    where
        Self: Sized,
    {
        self.try_first_layers(n).ok_or_panic()
    }
}
