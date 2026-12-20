//! [`DynCachedLm`]: a loaded language model a driver decodes, type-erased.

use alloc::boxed::Box;
use core::{
    any::Any,
    fmt::{
        self,
        Debug,
    },
};
use std::path::Path;

use burn::{
    Tensor,
    prelude::Int,
    tensor::{
        DType,
        Device,
    },
};

use super::{
    CachedHistory,
    CachedLm,
};
use crate::{
    blocks::transformers::models::language_decoder::{
        LmDecoderMeta,
        LmDecoderOps,
    },
    kits::support::{
        construct::{
            LmConstruct,
            LmPolicy,
        },
        decoding::CachedStep,
    },
    ops::transformers::attention::KVCacheStorage,
};

/// A decode state of a [`DynCachedLm`], whatever its model's: boxed, and
/// taken back by the model that made it.
pub struct DynLmState(Box<dyn Any + Send>);

impl DynLmState {
    /// `state`, boxed.
    pub fn new<S: Send + 'static>(state: S) -> Self {
        Self(Box::new(state))
    }

    /// The state as its model's own.
    ///
    /// # Panics
    /// When it is another model's: a state goes back to the model that made
    /// it.
    pub fn state_mut<S: 'static>(&mut self) -> &mut S {
        self.0
            .downcast_mut()
            .expect("a decode state goes back to the model that made it")
    }
}

impl Debug for DynLmState {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        f.write_str("DynLmState")
    }
}

/// A loaded language model a driver decodes by token ids, whatever its
/// model: [`CachedLm`] with its decode state boxed ([`DynLmState`]), so one
/// driver holds any kit's model as an `Arc<dyn DynCachedLm>`, at one
/// dynamic call (and one downcast) per step. With the model's meta a chat
/// reads: its logits' width, its float dtype, its trained length.
///
/// Every [`LmConstruct`] of a [`CachedLm`] is one: `Arc<LmConstruct<M>>`
/// coerces to `Arc<dyn DynCachedLm>`. `dyn DynCachedLm` is a [`CachedStep`],
/// which [`decode_cached`](crate::kits::support::decoding::decode_cached)
/// steps.
pub trait DynCachedLm: Debug + Send + Sync {
    /// A decode state for `rows` rows of at most `positions` positions each,
    /// under `storage` ([`CachedLm::decode_state`]).
    fn decode_state(
        &self,
        rows: usize,
        positions: usize,
        storage: KVCacheStorage,
        device: &Device,
    ) -> DynLmState;

    /// Runs `ids`, `[rows, seq]`, into `state` ([`CachedLm::prefill_ids`]).
    ///
    /// # Returns
    /// `[rows, n_logits]`, the logits that follow the last position.
    fn prefill_ids(
        &self,
        ids: Tensor<2, Int>,
        state: &mut DynLmState,
    ) -> Tensor<2>;

    /// One token per row through the model ([`CachedStep::step`]).
    fn step(
        &self,
        ids: Tensor<2, Int>,
        state: &mut DynLmState,
    ) -> Tensor<2>;

    /// Permutes the state's rows ([`CachedStep::reorder`]).
    fn reorder(
        &self,
        state: &mut DynLmState,
        sources: &[usize],
    );

    /// Rewinds `state` to the prefix it shares with `next`, and returns the
    /// rest ([`CachedLm::rewind`]).
    fn rewind<'a>(
        &self,
        history: &mut CachedHistory,
        state: &mut DynLmState,
        next: &'a [i64],
        device: &Device,
    ) -> &'a [i64];

    /// Whether the state rewinds to any position it holds
    /// ([`CachedLm::rewinds_anywhere`]).
    fn rewinds_anywhere(&self) -> bool;

    /// Keeps `state` as it is now, for a later rewind
    /// ([`CachedLm::snapshot`]).
    fn snapshot(
        &self,
        state: &mut DynLmState,
    );

    /// The width of the logits a step returns: the head's rows.
    fn n_logits(&self) -> usize;

    /// The float dtype the weights are held, and computed, in.
    fn float_dtype(&self) -> DType;

    /// The positions the checkpoint was trained on, when it says.
    fn trained_context(&self) -> Option<usize>;

    /// The checkpoint's file under `key`, local, when it has it
    /// ([`LmConstruct::file`]): its tokenizer's, its template's.
    fn file(
        &self,
        key: &str,
    ) -> Option<&Path>;

    /// How it is run: what its presets resolved to.
    fn policy(&self) -> &LmPolicy;
}

impl<M> DynCachedLm for LmConstruct<M>
where
    M: CachedLm + LmDecoderMeta + LmDecoderOps + Debug + Send + Sync + 'static,
    M::State: Send + 'static,
{
    fn decode_state(
        &self,
        rows: usize,
        positions: usize,
        storage: KVCacheStorage,
        device: &Device,
    ) -> DynLmState {
        DynLmState::new(self.model.decode_state(rows, positions, storage, device))
    }

    fn prefill_ids(
        &self,
        ids: Tensor<2, Int>,
        state: &mut DynLmState,
    ) -> Tensor<2> {
        self.model.prefill_ids(ids, state.state_mut())
    }

    fn step(
        &self,
        ids: Tensor<2, Int>,
        state: &mut DynLmState,
    ) -> Tensor<2> {
        self.model.step(ids, state.state_mut())
    }

    fn reorder(
        &self,
        state: &mut DynLmState,
        sources: &[usize],
    ) {
        self.model.reorder(state.state_mut(), sources);
    }

    fn rewind<'a>(
        &self,
        history: &mut CachedHistory,
        state: &mut DynLmState,
        next: &'a [i64],
        device: &Device,
    ) -> &'a [i64] {
        self.model.rewind(history, state.state_mut(), next, device)
    }

    fn rewinds_anywhere(&self) -> bool {
        self.model.rewinds_anywhere()
    }

    fn snapshot(
        &self,
        state: &mut DynLmState,
    ) {
        CachedLm::snapshot(&self.model, state.state_mut());
    }

    fn n_logits(&self) -> usize {
        self.model.n_logits()
    }

    fn float_dtype(&self) -> DType {
        LmDecoderOps::float_dtype(&self.model)
    }

    fn trained_context(&self) -> Option<usize> {
        self.max_positions
    }

    fn file(
        &self,
        key: &str,
    ) -> Option<&Path> {
        LmConstruct::file(self, key)
    }

    fn policy(&self) -> &LmPolicy {
        &self.policy
    }
}

impl CachedStep for dyn DynCachedLm + '_ {
    type State = DynLmState;

    fn step(
        &self,
        ids: Tensor<2, Int>,
        state: &mut DynLmState,
    ) -> Tensor<2> {
        DynCachedLm::step(self, ids, state)
    }

    fn reorder(
        &self,
        state: &mut DynLmState,
        sources: &[usize],
    ) {
        DynCachedLm::reorder(self, state, sources);
    }
}
