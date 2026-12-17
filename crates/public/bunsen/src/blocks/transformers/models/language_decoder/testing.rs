//! Testing support for the language decoder: [`LmToy`], a toy
//! [`LmDecoderModel`] and its reference answers, checked through
//! [`assert_decoder_toy`](crate::ops::transformers::attention::testing::assert_decoder_toy)
//! and [`LmToy::bf16_logits`].
//!
//! ## Discussion
//!
//! A `transformers` language-model kit's toy loads through [`LmToy::load`],
//! and the checks every such toy shares are
//! [`assert_lm_toys`](crate::kits::support::pretrained::testing::assert_lm_toys),
//! both in
//! [`kits::support::pretrained::testing`](crate::kits::support::pretrained::testing),
//! beside the kit trait they read the toy through.

use alloc::string::String;
use core::ops::Range;

use burn::{
    module::Module,
    prelude::*,
    tensor::DType,
};

use crate::{
    blocks::transformers::models::language_decoder::{
        LmDecoderModel,
        LmKvForwardHidden,
    },
    burner::module::DTypeMapper,
    ops::transformers::attention::{
        KVCache,
        KVCacheConfig,
        KVCacheModel,
        testing::DecoderToy,
    },
    support::testing::ToyFixture,
};

/// A toy language decoder: a tiny [`LmDecoderModel`] a kit built from its
/// toy's config, its weights loaded from the fixture, and the fixture's
/// answers (`input_ids`, `logits`, a kit's intermediates).
pub struct LmToy {
    /// The toy's name: the label of every failure.
    pub name: String,

    /// The model, its weights loaded.
    pub model: LmDecoderModel,

    /// The fixture, its weights taken.
    pub fixture: ToyFixture,

    /// The device the model is on.
    pub device: Device,
}

impl LmToy {
    /// The fixture's `input_ids`.
    pub fn ids(&self) -> Tensor<2, Int> {
        self.fixture.ids()
    }

    /// The uncached logits of the model mapped to bf16 on its device: the
    /// stream runs in bf16, and the logits leave in `f32`.
    ///
    /// # Panics
    /// When the stream is not bf16 or the logits are not `f32`.
    #[track_caller]
    pub fn bf16_logits(&self) -> Tensor<3> {
        let half = self.model.clone().map(&mut DTypeMapper::new(DType::BF16));
        let embeds = half.embed(self.ids());
        assert_eq!(
            embeds.dtype(),
            DType::BF16,
            "{}: the stream is bf16",
            self.name
        );
        let r_emb = half.rotary(embeds.dims()[1], &self.device);
        let logits = half.logits(half.forward_hidden(embeds, &r_emb, None));
        assert_eq!(
            logits.dtype(),
            DType::F32,
            "{}: the logits leave in f32",
            self.name
        );
        logits
    }
}

/// A toy whose decoder caches attention only: the uncached pass, then a cached
/// decode through every KV cache storage.
impl DecoderToy for LmToy {
    fn positions(&self) -> usize {
        self.ids().dims()[1]
    }

    fn kv_cache_config(&self) -> KVCacheConfig {
        self.model.kv_cache_config()
    }

    fn logits(
        &self,
        range: Range<usize>,
        cache: Option<&mut KVCache>,
    ) -> Tensor<3> {
        let embeds = self.model.embed(self.ids().slice_dim(1, range));
        let r_emb = self.model.rotary(self.positions(), &self.device);
        self.model
            .logits(self.model.forward_hidden(embeds, &r_emb, cache))
    }
}
