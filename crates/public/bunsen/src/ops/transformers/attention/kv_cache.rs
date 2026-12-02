//! A multi-layer key/value cache, stored as its config's policy says.

use alloc::{
    string::ToString,
    vec::Vec,
};

use burn::{
    Tensor,
    config::Config,
    module::Module,
    prelude::s,
    tensor::{
        DType,
        Device,
        Int,
        TensorData,
    },
};

use crate::{
    burner::module::ModuleInit,
    contracts::unpack_shape_contract,
    errors::{
        BunsenResult,
        ConstraintError,
        Rule,
    },
};

/// Common meta trait for [`KVCache`] and [`KVCacheConfig`].
pub trait KVCacheMeta {
    /// Batch size.
    fn batch_size(&self) -> usize;

    /// Number of attention heads.
    fn n_heads(&self) -> usize;

    /// Initial target sequence length.
    fn seq_len(&self) -> usize;

    /// Dimension of each head.
    fn head_dim(&self) -> usize;

    /// Number of layers.
    fn n_layers(&self) -> usize;

    /// The positions the storage grows by when a step runs past its end.
    fn chunk_size(&self) -> usize;

    /// The most positions the cache may hold, if it is capped.
    fn max_seq_len(&self) -> Option<usize>;
}

/// A model, or its config, that decodes through a [`KVCache`], and knows the
/// cache it needs.
///
/// The model gives the cache's geometry (layers, KV heads, head width) and
/// its sizing: a default pre-size, and a cap where the model has a hard
/// positional limit. A caller asks the model for a cache rather than
/// assembling one, and overrides what it knows better on the config:
///
/// ```rust,ignore
/// let mut cache = model.new_kv_cache(batch, &device);
/// // Or, knowing the decode's length:
/// let mut cache = model.kv_cache_config().with_batch_size(batch).with_seq_len(n).init(&device);
/// ```
///
/// A model's config implements it too, so a cache can be sized (or its
/// memory estimated) before the model is built.
pub trait KVCacheModel {
    /// The config of a cache for this model, at batch 1: its geometry, its
    /// default pre-size, and its cap.
    fn kv_cache_config(&self) -> KVCacheConfig;

    /// A cache on `device` for `batch_size` decodes, sized as
    /// [`kv_cache_config`](Self::kv_cache_config) says.
    fn new_kv_cache(
        &self,
        batch_size: usize,
        device: &Device,
    ) -> KVCache {
        self.kv_cache_config()
            .with_batch_size(batch_size)
            .init(device)
    }
}

/// How a [`KVCache`] stores each layer's history.
///
/// A policy, not a fixed design: which storage is fastest depends on the
/// backend, on whether burn's fusion is on, and on burn's version, and will
/// change as they do. [`Auto`](Self::Auto), the default, picks the best known
/// for the device; the others pin a storage, as a benchmark does
/// (`crates/dev/kv-cache-bench`, which is how [`auto_for`](Self::auto_for)'s
/// table is kept current). Every storage behaves the same through
/// [`KVCache`]'s API.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum KVCacheStorage {
    /// The best known storage for the cache's device, resolved when it is
    /// built: [`auto_for`](Self::auto_for).
    #[default]
    Auto,

    /// Each layer's history grows by concatenation, one `Tensor::cat` per
    /// step. It copies the history every step, but a fused backend keeps the
    /// growth in its graph, where it beats an in-place write.
    Concat,

    /// Each layer's keys and values in their own preallocated buffers,
    /// written in place: the buffer is taken out of the cache to be written,
    /// so nothing else references it, and the backend can reuse it.
    PerLayer,

    /// One preallocated `[layers, 2, batch, heads, seq, head_dim]` buffer for
    /// every layer. Its writes are in place, but each layer's history is a
    /// strided view of it, which the attention after it pays to read.
    MultiLayer,
}

impl KVCacheStorage {
    /// This storage, with [`Auto`](Self::Auto) resolved for `device`.
    pub fn resolve(
        self,
        device: &Device,
    ) -> Self {
        match self {
            Self::Auto => Self::auto_for(device),
            storage => storage,
        }
    }

    /// The best known storage for `device`: a best-shot default, aware of
    /// the backend and of fusion.
    ///
    /// From `kv-cache-bench` (2026-10-23, burn 0.22: an Apple M-series on
    /// Metal and its CPU; two RTX 3090s on Vulkan and CUDA), a decode over
    /// Whisper `base` and `large-v3` geometry:
    ///
    /// | Fusion | Runtime | Storage |
    /// |---|---|---|
    /// | off | any | [`PerLayer`](Self::PerLayer): 13% to 1.9x faster than concatenation, with up to half the memory |
    /// | on | wgpu (Vulkan, Metal, WebGPU) | [`Concat`](Self::Concat): fusion makes in-place writes 24-29% slower on Vulkan |
    /// | on | CUDA | [`PerLayer`](Self::PerLayer) |
    ///
    /// Metal and WebGPU are cubecl's wgpu runtime too, so they take Vulkan's
    /// row: fused Metal's own measurements varied more between runs than the
    /// storages differed. Anything else (another runtime, the CPU) gets
    /// [`PerLayer`](Self::PerLayer), the best across everything measured.
    ///
    /// Both facts come from the device, not from bunsen's build: whether
    /// fusion is on is burn's feature, which any crate in the build may
    /// enable, so it is read, with the runtime, from the device's backend
    /// name, which spells out the stack
    /// (`dispatch<fusion<cubecl<wgpu<msl>>>>`).
    pub fn auto_for(device: &Device) -> Self {
        let stack = BackendStack::of(device);
        match (stack.fused, stack.runtime) {
            (true, Runtime::Wgpu) => Self::Concat,
            _ => Self::PerLayer,
        }
    }
}

/// What a device runs on, read from its dispatch backend's name, which
/// spells out the backend stack: `dispatch<fusion<cubecl<wgpu<msl>>>>`,
/// `dispatch<cubecl<cuda...>>`, `dispatch<flex>`.
///
/// burn has no query for whether fusion is on: it is a compile-time feature
/// of burn's, unified across the build, which bunsen's own features can't
/// see. The name is the one runtime account of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BackendStack {
    /// burn's fusion wraps the backend.
    fused: bool,
    runtime: Runtime,
}

/// The runtime under a [`BackendStack`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Runtime {
    /// cubecl's wgpu runtime: Vulkan, Metal, WebGPU.
    Wgpu,
    /// cubecl's CUDA runtime.
    Cuda,
    /// Anything else: another cubecl runtime, the CPU.
    Other,
}

impl BackendStack {
    fn of(device: &Device) -> Self {
        use burn_backend::Backend;
        Self::parse(&burn_dispatch::Dispatch::name(device.as_dispatch()))
    }

    fn parse(name: &str) -> Self {
        let runtime = if name.contains("cubecl<wgpu") {
            Runtime::Wgpu
        } else if name.contains("cubecl<cuda") {
            Runtime::Cuda
        } else {
            Runtime::Other
        };
        Self {
            fused: name.contains("fusion<"),
            runtime,
        }
    }
}

/// Config for [`KVCache`].
///
/// Declares the cache geometry up front, and its sizing: `seq_len` positions
/// allocated on first use, grown by `chunk_size` positions as a decode runs
/// past them, up to `max_seq_len` when the cache is capped; and its
/// [`storage`](Self::storage) policy. Implements [`KVCacheMeta`]. A model
/// hands out its own, through [`KVCacheModel`].
#[derive(Config, Debug)]
pub struct KVCacheConfig {
    /// Configured batch size.
    pub batch_size: usize,

    /// Number of attention heads.
    pub n_heads: usize,

    /// Initial target sequence length.
    pub seq_len: usize,

    /// Dimension of each head.
    pub head_dim: usize,

    /// Number of layers.
    pub n_layers: usize,

    /// The positions the storage grows by when a step runs past its end.
    #[config(default = 1024)]
    pub chunk_size: usize,

    /// The most positions the cache may hold; uncapped when `None`.
    ///
    /// Growth stops at the cap, and a step past it panics: for a model with
    /// a hard positional limit, running past it is a bug, not a reason to
    /// reallocate.
    #[config(default = "None")]
    pub max_seq_len: Option<usize>,

    /// How the cache stores its history; [`KVCacheStorage::Auto`], the
    /// best-known storage for the device, by default.
    #[config(default = "KVCacheStorage::Auto")]
    pub storage: KVCacheStorage,

    /// Each layer's sliding attention window, if it has one: a query sees
    /// itself and the `window - 1` positions before it, so the cache keeps
    /// only that layer's last `window - 1` positions between steps (in a
    /// history of its own, whatever the storage). Empty, no layer has one.
    #[config(default = "Vec::new()")]
    pub layer_windows: Vec<Option<usize>>,

    /// The cross-attention slots ([`KVCache::set_cross_kv`]); `None`, one
    /// per layer (an encoder-decoder whose every layer attends both ways).
    /// A stack whose cross-attention layers are layers of their own (no
    /// self-attention of theirs in the cache) counts them here.
    #[config(default = "None")]
    pub cross_layers: Option<usize>,
}

impl KVCacheConfig {
    /// The config of one decode's cache: batch 1, `n_heads` key/value
    /// heads of `head_dim`, `seq_len` positions up front, over `n_layers`
    /// layers. What a model's [`KVCacheModel::kv_cache_config`] starts from.
    pub fn for_decode(
        n_heads: usize,
        seq_len: usize,
        head_dim: usize,
        n_layers: usize,
    ) -> Self {
        Self::new(1, n_heads, seq_len, head_dim, n_layers)
    }

    /// Sets the `batch_size`.
    pub fn with_batch_size(
        self,
        batch_size: usize,
    ) -> Self {
        Self { batch_size, ..self }
    }

    /// Sets the `seq_len`, the positions allocated up front.
    pub fn with_seq_len(
        self,
        seq_len: usize,
    ) -> Self {
        Self { seq_len, ..self }
    }
}

impl KVCacheMeta for KVCacheConfig {
    fn batch_size(&self) -> usize {
        self.batch_size
    }

    fn n_heads(&self) -> usize {
        self.n_heads
    }

    fn seq_len(&self) -> usize {
        self.seq_len
    }

    fn head_dim(&self) -> usize {
        self.head_dim
    }

    fn n_layers(&self) -> usize {
        self.n_layers
    }

    fn chunk_size(&self) -> usize {
        self.chunk_size
    }

    fn max_seq_len(&self) -> Option<usize> {
        self.max_seq_len
    }
}

/// A cache on `device`, empty: its storage is resolved for `device`
/// ([`KVCacheStorage::resolve`]), and its buffers are allocated on the
/// first write, in that write's dtype.
///
/// # Errors
/// [`Illegal`](crate::errors::BunsenErrorKind::Illegal) when `chunk_size`
/// is 0, `seq_len` exceeds `max_seq_len`, `layer_windows` is neither empty
/// nor one entry per layer, or a window is 0.
impl ModuleInit<KVCache> for KVCacheConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<KVCache> {
        if self.chunk_size == 0 {
            return Err(ConstraintError::zero_or_empty("KVCacheConfig", "chunk_size").into());
        }
        if let Some(max) = self.max_seq_len
            && self.seq_len > max
        {
            return Err(ConstraintError::new(
                "KVCacheConfig",
                "seq_len",
                Rule::Relation {
                    lhs: ("seq_len".into(), self.seq_len.to_string()),
                    op: "<=",
                    rhs: ("max_seq_len".into(), max.to_string()),
                },
            )
            .into());
        }
        if !self.layer_windows.is_empty() && self.layer_windows.len() != self.n_layers {
            return Err(ConstraintError::new(
                "KVCacheConfig",
                "layer_windows",
                Rule::Relation {
                    lhs: (
                        "layer_windows.len()".into(),
                        self.layer_windows.len().to_string(),
                    ),
                    op: "==",
                    rhs: ("n_layers".into(), self.n_layers.to_string()),
                },
            )
            .into());
        }
        if self.layer_windows.iter().flatten().any(|&w| w == 0) {
            return Err(ConstraintError::zero_or_empty("KVCacheConfig", "layer_windows").into());
        }
        let layer_windows = if self.layer_windows.is_empty() {
            vec![None; self.n_layers]
        } else {
            self.layer_windows.clone()
        };
        Ok(KVCache {
            batch_size: self.batch_size,
            n_heads: self.n_heads,
            seq_len: self.seq_len,
            head_dim: self.head_dim,
            n_layers: self.n_layers,
            pos: 0,
            cache: None,
            chunk_size: self.chunk_size,
            extra_chunks: 1,
            max_seq_len: self.max_seq_len,
            storage: self.storage.resolve(device),
            init_device: device.clone(),
            keys: vec![None; self.n_layers],
            values: vec![None; self.n_layers],
            cross_keys: vec![None; self.cross_layers.unwrap_or(self.n_layers)],
            cross_values: vec![None; self.cross_layers.unwrap_or(self.n_layers)],
            group: 1,
            window_start: vec![0; self.n_layers],
            layer_windows,
        })
    }
}

/// A multi-layer key/value cache for autoregressive decoding.
///
/// Each layer writes its step with [`insert_kv`](KVCache::insert_kv), which
/// returns that layer's whole `(k, v)` history. The shared position
/// ([`pos`](KVCache::pos)) advances once the last layer has written, so one
/// cache serves a whole stack of layers. [`reset`](KVCache::reset) rewinds the
/// position without freeing the storage, and [`prefill`](KVCache::prefill)
/// seeds an empty cache from another one, broadcasting a batch of 1.
/// [`reorder`](KVCache::reorder) picks the history's batch rows, as a beam
/// search does when it branches.
///
/// An encoder-decoder also keeps each layer's cross-attention keys and values
/// here: projected once from the encoder output, set by
/// [`set_cross_kv`](KVCache::set_cross_kv), and never grown. They may be
/// shared by a [`group`](KVCache::group) of decode rows per encoder row (a
/// beam search's beams, `row = encoder_row * group + member`), so the bulk of
/// the cache isn't repeated per beam. `reset` and `reorder` leave them alone.
///
/// It lives on one device, the one it is built on: a write of keys or
/// values from another panics, as no write moves data between devices
/// ([`device`](KVCache::device)). How it stores the history is its config's
/// [`KVCacheStorage`] policy, resolved for that device
/// ([`storage`](KVCache::storage) reports it); its buffers take the first
/// write's dtype. The preallocated storages
/// allocate `seq_len` positions, and grow in chunks (`chunk_size` positions,
/// 1024 by default) when a step runs past their end, up to `max_seq_len`
/// when the cache is capped.
///
/// The cache is injected state: the caller builds one per decode and passes
/// it to the model's forward, so one model can run several decodes at once.
/// It is a `Module` over bare tensors, not parameters.
/// [`CausalSelfAttention`] and the `MultiHeadAttention` functions
/// ([`self_attn_w_kv_cache`](super::self_attn_w_kv_cache),
/// [`cross_attn_w_kv_cache`](super::cross_attn_w_kv_cache))
/// are its consumers.
///
/// Built by [`KVCacheConfig`] ([`ModuleInit`]); a model hands out its own
/// through [`KVCacheModel`].
///
/// [`CausalSelfAttention`]: crate::blocks::transformers::attention::csa::CausalSelfAttention
#[derive(Module, Debug)]
pub struct KVCache {
    batch_size: usize,
    n_heads: usize,
    seq_len: usize,
    head_dim: usize,
    n_layers: usize,

    chunk_size: usize,
    extra_chunks: usize,
    max_seq_len: Option<usize>,

    /// The storage in use: the configured policy, resolved for the device.
    #[module(skip)]
    storage: KVCacheStorage,
    /// The device it was built on, which it keeps until it holds tensors.
    #[module(skip)]
    init_device: Device,

    pos: usize,
    /// [`KVCacheStorage::MultiLayer`]'s buffer.
    cache: Option<Tensor<6>>,
    /// [`KVCacheStorage::PerLayer`]'s buffers, or
    /// [`KVCacheStorage::Concat`]'s histories, one per layer.
    keys: Vec<Option<Tensor<4>>>,
    /// As `keys`, for the values.
    values: Vec<Option<Tensor<4>>>,

    /// Each layer's cross-attention keys, set once by
    /// [`set_cross_kv`](KVCache::set_cross_kv) and never grown:
    /// `[batch / group, heads, cross_len, head_dim]`.
    cross_keys: Vec<Option<Tensor<4>>>,
    /// As `cross_keys`, for the values.
    cross_values: Vec<Option<Tensor<4>>>,
    /// Decode rows per cross-attention row.
    group: usize,

    /// Each layer's sliding window, if any.
    #[module(skip)]
    layer_windows: Vec<Option<usize>>,
    /// Each windowed layer's first retained position.
    window_start: Vec<usize>,
}

impl KVCacheMeta for KVCache {
    fn batch_size(&self) -> usize {
        self.batch_size
    }

    fn n_heads(&self) -> usize {
        self.n_heads
    }

    fn seq_len(&self) -> usize {
        self.seq_len
    }

    fn head_dim(&self) -> usize {
        self.head_dim
    }

    fn n_layers(&self) -> usize {
        self.n_layers
    }

    fn chunk_size(&self) -> usize {
        self.chunk_size
    }

    fn max_seq_len(&self) -> Option<usize> {
        self.max_seq_len
    }
}

impl KVCache {
    /// Resets the current position.
    ///
    /// Does not drop/re-allocate the cache, and keeps the cross-attention
    /// keys and values, so a second sequence decodes against the same encoder
    /// output without projecting it again.
    pub fn reset(&mut self) {
        self.pos = 0;
        self.window_start.fill(0);
    }

    /// Rewinds to position `pos`: the history keeps its first `pos`
    /// positions, and the next step writes at `pos`, as though nothing past
    /// it had been written. A decode that changes its mind about a suffix
    /// (a conversation whose next turn re-renders the end of the last one)
    /// keeps the prefix it shares instead of running it again.
    ///
    /// [`reset`](Self::reset) is `truncate(0)`. As there, nothing is
    /// reallocated, and the cross-attention keys and values are kept.
    ///
    /// A layer with a sliding window keeps only its window's last positions,
    /// so the cache can rewind no further back than
    /// [`retained_from`](Self::retained_from)
    /// ([`can_truncate`](Self::can_truncate)); a decode that must go further
    /// resets and runs its prefix again.
    ///
    /// # Panics
    /// If `pos` is past the current position, or before what a windowed
    /// layer retains.
    pub fn truncate(
        &mut self,
        pos: usize,
    ) {
        assert!(
            pos <= self.pos,
            "cannot truncate a KV cache at {} to {pos}",
            self.pos
        );
        assert!(
            pos == 0 || pos >= self.retained_from(),
            "cannot truncate a KV cache to {pos}: a sliding window keeps positions from {} on",
            self.retained_from()
        );
        if pos == 0 {
            self.window_start.fill(0);
        }
        self.pos = pos;
    }

    /// The earliest position every layer still holds: 0, but for a layer
    /// with a sliding window, which drops what its window has passed.
    pub fn retained_from(&self) -> usize {
        self.window_start.iter().copied().max().unwrap_or(0)
    }

    /// Whether [`truncate`](Self::truncate) can rewind to `pos`: at or
    /// before the current position, and either 0 (a reset) or no earlier
    /// than [`retained_from`](Self::retained_from).
    pub fn can_truncate(
        &self,
        pos: usize,
    ) -> bool {
        pos <= self.pos && (pos == 0 || pos >= self.retained_from())
    }

    /// Each layer's sliding window, if it has one.
    pub fn layer_windows(&self) -> &[Option<usize>] {
        &self.layer_windows
    }

    /// Returns the current position.
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// The storage in use: the configured policy, with
    /// [`Auto`](KVCacheStorage::Auto) resolved for the cache's device.
    pub fn storage(&self) -> KVCacheStorage {
        self.storage
    }

    /// The cache's device: that of the tensors it holds, or, while it holds
    /// none, the device it was built on. A [`to_device`](Module::to_device)
    /// moves what it holds, and so the cache.
    pub fn device(&self) -> Device {
        self.cache
            .as_ref()
            .map(Tensor::device)
            .or_else(|| {
                self.keys
                    .iter()
                    .chain(&self.cross_keys)
                    .flatten()
                    .next()
                    .map(Tensor::device)
            })
            .unwrap_or_else(|| self.init_device.clone())
    }

    /// Panics unless `tensor` is on the cache's device: a write never moves
    /// data between devices.
    fn expect_device(
        &self,
        what: &str,
        tensor: &Tensor<4>,
    ) {
        let (got, want) = (tensor.device(), self.device());
        assert!(
            got == want,
            "a KV cache's {what} on {got:?}, the cache on {want:?}"
        );
    }

    /// Decode rows per cross-attention row: one, unless the cross-attention
    /// keys and values are shared by a group (as a beam search's beams share
    /// their audio's).
    pub fn group(&self) -> usize {
        self.group
    }

    /// Sets `layer`'s cross-attention keys and values, projected once from
    /// the encoder output: `[batch / group, heads, cross_len, head_dim]`,
    /// where `group` is how many decode rows share each encoder row. Every
    /// layer's must agree on it.
    ///
    /// # Panics
    /// When the heads or head width aren't the cache's, `k` and `v` differ in
    /// shape, the cache's batch isn't a whole multiple of `k`'s, or another
    /// layer was set with a different group.
    pub fn set_cross_kv(
        &mut self,
        layer: usize,
        k: Tensor<4>,
        v: Tensor<4>,
    ) {
        let heads = [("heads", self.n_heads), ("head_dim", self.head_dim)];
        let [rows, cross_len] = unpack_shape_contract!(
            ["rows", "heads", "cross_len", "head_dim"],
            &k.dims(),
            &["rows", "cross_len"],
            &heads
        );
        crate::contracts::assert_shape_contract!(
            ["rows", "heads", "cross_len", "head_dim"],
            &v.dims(),
            &[
                ("rows", rows),
                ("heads", self.n_heads),
                ("cross_len", cross_len),
                ("head_dim", self.head_dim)
            ]
        );
        self.expect_device("cross-attention keys", &k);
        self.expect_device("cross-attention values", &v);
        assert!(rows > 0, "cross-attention keys of no rows");
        // Each cross-attention row serves `group` decode rows.
        let [group] = unpack_shape_contract!(
            ["group" * "rows"],
            &[self.batch_size],
            &["group"],
            &[("rows", rows)]
        );
        let others_set = self
            .cross_keys
            .iter()
            .enumerate()
            .any(|(l, c)| l != layer && c.is_some());
        if others_set {
            assert_eq!(
                group, self.group,
                "every layer's cross-attention shares one group"
            );
        }
        self.group = group;
        self.cross_keys[layer] = Some(k);
        self.cross_values[layer] = Some(v);
    }

    /// Drops every layer's cross-attention keys and values: a decode whose
    /// source is gone (a conversation whose images were taken back), where
    /// the cross-attention layers then have none to read.
    pub fn clear_cross_kv(&mut self) {
        self.cross_keys.fill(None);
        self.cross_values.fill(None);
    }

    /// `layer`'s cross-attention keys and values, if set:
    /// `[batch / group, heads, cross_len, head_dim]`.
    pub fn cross_kv(
        &self,
        layer: usize,
    ) -> Option<(Tensor<4>, Tensor<4>)> {
        Some((
            self.cross_keys[layer].clone()?,
            self.cross_values[layer].clone()?,
        ))
    }

    /// The dtype the cache holds, once anything is in it.
    pub fn dtype(&self) -> Option<DType> {
        let tensor = self
            .cross_keys
            .iter()
            .chain(&self.keys)
            .flatten()
            .next()
            .map(Tensor::dtype);
        tensor.or_else(|| self.cache.as_ref().map(Tensor::dtype))
    }

    /// Picks the history's batch rows: row `r` becomes what row `sources[r]`
    /// was. A source may appear more than once, which duplicates its row;
    /// that is how a beam search branches.
    ///
    /// Only the written positions, `..pos`, move: a preallocated buffer's
    /// positions past them keep whatever they held, and are written before
    /// they are read.
    ///
    /// The cross-attention keys and values are left alone: they are shared
    /// within a group, so reordering within one is a no-op, and a reorder
    /// across groups is the caller's error.
    ///
    /// # Panics
    /// If `sources` is not one entry per batch row, or names a row past it.
    pub fn reorder(
        &mut self,
        sources: &[usize],
    ) {
        assert_eq!(
            sources.len(),
            self.batch_size,
            "one source row per batch row"
        );
        assert!(
            sources.iter().all(|&s| s < self.batch_size),
            "a source row past the batch"
        );
        if !self.is_allocated() || self.pos == 0 || sources.iter().enumerate().all(|(r, &s)| r == s)
        {
            return;
        }
        let device = self.device();
        let indices: Tensor<1, Int> = Tensor::from_data(
            TensorData::new(
                sources.iter().map(|&s| s as i64).collect::<Vec<_>>(),
                [sources.len()],
            ),
            &device,
        );
        // Only the written positions are permuted. A preallocated buffer's
        // positions past them are stale and never read before a write;
        // copying them would make each step's reorder scale with the cache's
        // capacity, not with what it holds.
        let pos = self.pos;
        if let Some(cache) = self.cache.take() {
            let held = cache.dims()[4];
            self.cache = Some(if pos < held {
                let head = cache
                    .clone()
                    .slice(s![.., .., .., .., ..pos])
                    .select(2, indices.clone());
                cache.slice_assign(s![.., .., .., .., ..pos], head)
            } else {
                cache.select(2, indices.clone())
            });
        }
        for slot in self.keys.iter_mut().chain(self.values.iter_mut()) {
            if let Some(history) = slot.take() {
                let held = history.dims()[2];
                *slot = Some(if pos < held {
                    let head = history
                        .clone()
                        .slice(s![.., .., ..pos])
                        .select(0, indices.clone());
                    history.slice_assign(s![.., .., ..pos], head)
                } else {
                    history.select(0, indices.clone())
                });
            }
        }
    }

    /// Whether any storage is allocated.
    fn is_allocated(&self) -> bool {
        self.cache.is_some() || self.keys.iter().any(Option::is_some)
    }

    /// Prefill given another `KVCache`.
    ///
    /// Copies the other cache's history (its first [`pos`](Self::pos)
    /// positions, whatever the length of its storage) into this one's own
    /// storage, and takes its position. A preallocated storage holds this
    /// cache's `seq_len`, grown in chunks if the history is longer. The two
    /// caches' storages need not match.
    ///
    /// - This cache must be empty.
    /// - The other cache must not be.
    /// - The `n_layers`, `n_heads`, and `head_dim` must match.
    /// - The `batch_size` must match, or `other.batch_size` must be 1.
    pub fn prefill(
        &mut self,
        other: &KVCache,
    ) {
        assert!(!self.is_allocated(), "Cannot prefill a non-empty KV cache.");
        assert!(other.is_allocated(), "Cannot prefill from a None KV cache.");

        assert_eq!(self.n_layers, other.n_layers);
        assert_eq!(self.n_heads, other.n_heads);
        assert_eq!(self.head_dim, other.head_dim);

        if self.batch_size != other.batch_size && other.batch_size != 1 {
            panic!(
                "Incompatible pre-fill batch size: {} vs {}",
                self.batch_size, other.batch_size
            );
        }
        assert!(self.seq_len >= other.seq_len);

        assert_eq!(
            self.layer_windows, other.layer_windows,
            "a KV cache prefills from one with the same windows"
        );
        let (from, to) = (other.device(), self.device());
        assert!(
            from == to,
            "a KV cache prefills from one on its own device: {from:?}, not {to:?}"
        );
        if other.pos > 0 {
            for layer in 0..self.n_layers {
                let (k, v) = other.history(layer);
                let start = other.window_start[layer];
                let shape = [
                    self.batch_size,
                    self.n_heads,
                    other.pos - start,
                    self.head_dim,
                ];
                self.window_start[layer] = start;
                self.write(layer, start, k.expand(shape), v.expand(shape));
            }
        }
        self.pos = other.pos;
    }

    /// `layer`'s `(k, v)` history, its first [`pos`](Self::pos) positions.
    fn history(
        &self,
        layer: usize,
    ) -> (Tensor<4>, Tensor<4>) {
        let t = self.pos;
        let (k, v, len) = if self.layer_windows[layer].is_some() {
            let held = t - self.window_start[layer];
            let retained = |slot: &Option<Tensor<4>>| {
                slot.clone()
                    .expect("an allocated cache holds every layer")
                    .slice(s![.., .., ..held])
            };
            (
                retained(&self.keys[layer]),
                retained(&self.values[layer]),
                held,
            )
        } else {
            let (k, v) = self.full_history(layer, t);
            (k, v, t)
        };
        // A windowed layer holds its window's tail; any other, every
        // position.
        #[cfg(any(debug_assertions, test))]
        for x in [&k, &v] {
            crate::contracts::assert_shape_contract_periodically!(
                ["B", "H_kv", "T", "D"],
                &x.dims(),
                &[
                    ("B", self.batch_size),
                    ("H_kv", self.n_heads),
                    ("T", len),
                    ("D", self.head_dim)
                ]
            );
        }
        #[cfg(not(any(debug_assertions, test)))]
        let _ = len;
        (k, v)
    }

    /// An unwindowed `layer`'s `(k, v)` through position `t`, from whichever
    /// storage holds it.
    fn full_history(
        &self,
        layer: usize,
        t: usize,
    ) -> (Tensor<4>, Tensor<4>) {
        match &self.cache {
            Some(cache) => (
                cache
                    .clone()
                    .slice(s![layer, 0, .., .., ..t])
                    .squeeze_dims::<4>(&[0, 1]),
                cache
                    .clone()
                    .slice(s![layer, 1, .., .., ..t])
                    .squeeze_dims::<4>(&[0, 1]),
            ),
            None => {
                let held = |slot: &Option<Tensor<4>>| {
                    slot.clone()
                        .expect("an allocated cache holds every layer")
                        .slice(s![.., .., ..t])
                };
                (held(&self.keys[layer]), held(&self.values[layer]))
            }
        }
    }

    /// Inserts and extends a `(k, v)` pair.
    ///
    /// # Arguments
    /// - `layer_idx`: the block layer index.
    /// - `k`: the `[B, H_kv, T, D]` key tensor.
    /// - `v`: the `[B, H_kv, T, D]` value tensor.
    ///
    /// # Returns
    /// - the extended (k, v) `[B, H_kv, T, D]` pair.
    ///
    /// # Panics
    /// When the step would take the cache past its `max_seq_len`.
    pub fn insert_kv(
        &mut self,
        layer_idx: usize,
        k: Tensor<4>,
        v: Tensor<4>,
    ) -> (Tensor<4>, Tensor<4>) {
        let [t_add] = unpack_shape_contract!(
            ["B", "H_kv", "T_add", "D"],
            &k.dims(),
            &["T_add"],
            &[
                ("B", self.batch_size),
                ("H_kv", self.n_heads),
                ("D", self.head_dim)
            ]
        );
        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            ["B", "H_kv", "T_add", "D"],
            &v.dims(),
            &[
                ("B", self.batch_size),
                ("H_kv", self.n_heads),
                ("T_add", t_add),
                ("D", self.head_dim)
            ]
        );

        self.expect_device("keys", &k);
        self.expect_device("values", &v);
        let t0 = self.pos;
        let t1 = t0 + t_add;
        if let Some(max) = self.max_seq_len {
            assert!(
                t1 <= max,
                "a KV cache step past its max_seq_len: {t0} + {t_add} > {max}"
            );
        }

        let history = self.write(layer_idx, t0, k, v);

        // Increment pos after the last layer.
        if layer_idx == self.n_layers - 1 {
            // TODO: consider reifying this as a public API, rather than layer
            // magic.
            self.pos = t1;
        }

        history
    }

    /// Writes `(k, v)` at `layer`'s positions `t0..`, in this cache's
    /// storage, and returns the layer's history through them. A write at
    /// `t0` drops anything the layer held past `t0` (after a
    /// [`reset`](Self::reset)).
    fn write(
        &mut self,
        layer: usize,
        t0: usize,
        k: Tensor<4>,
        v: Tensor<4>,
    ) -> (Tensor<4>, Tensor<4>) {
        if let Some(window) = self.layer_windows[layer] {
            return self.write_window(layer, window, t0, k, v);
        }
        let [t_add] = unpack_shape_contract!(["B", "H_kv", "T_add", "D"], &k.dims(), &["T_add"]);
        let t1 = t0 + t_add;
        match self.storage {
            KVCacheStorage::MultiLayer => self.write_multi_layer(layer, t0, t1, k, v),
            KVCacheStorage::PerLayer => {
                let key = self.keys[layer].take();
                let value = self.values[layer].take();
                let (key, k) = self.write_buffer(key, t0, t1, k);
                let (value, v) = self.write_buffer(value, t0, t1, v);
                self.keys[layer] = Some(key);
                self.values[layer] = Some(value);
                (k, v)
            }
            KVCacheStorage::Concat => {
                let k = Self::concat(self.keys[layer].take(), t0, k);
                let v = Self::concat(self.values[layer].take(), t0, v);
                self.keys[layer] = Some(k.clone());
                self.values[layer] = Some(v.clone());
                (k, v)
            }
            KVCacheStorage::Auto => unreachable!("resolved at init"),
        }
    }

    /// A windowed layer's write: its retained history (from its
    /// `window_start`, cut back to `t0`) with `(k, v)` appended, which the
    /// step attends over; then only the last `window - 1` positions kept.
    fn write_window(
        &mut self,
        layer: usize,
        window: usize,
        t0: usize,
        k: Tensor<4>,
        v: Tensor<4>,
    ) -> (Tensor<4>, Tensor<4>) {
        let start = self.window_start[layer];
        assert!(
            t0 >= start,
            "a KV cache layer's window starts at {start}, past a write at {t0}"
        );
        let held = t0 - start;
        let k = Self::concat(self.keys[layer].take(), held, k);
        let v = Self::concat(self.values[layer].take(), held, v);
        let [len] = unpack_shape_contract!(["B", "H_kv", "T", "D"], &k.dims(), &["T"]);
        let keep = len.min(window - 1);
        self.window_start[layer] = start + (len - keep);
        let tail = |x: &Tensor<4>| x.clone().slice(s![.., .., len - keep..]);
        self.keys[layer] = Some(tail(&k));
        self.values[layer] = Some(tail(&v));
        (k, v)
    }

    /// [`KVCacheStorage::PerLayer`]'s write: `x` into `buffer` (allocated,
    /// or grown, to hold `t1` positions) at `t0..t1`; the buffer, and its
    /// history through `t1`.
    ///
    /// The buffer is owned here, taken out of the cache, so the write sees
    /// no other reference to it and the backend can write it in place.
    fn write_buffer(
        &self,
        buffer: Option<Tensor<4>>,
        t0: usize,
        t1: usize,
        x: Tensor<4>,
    ) -> (Tensor<4>, Tensor<4>) {
        let [batch, heads, head_dim] = unpack_shape_contract!(
            ["B", "H_kv", "T_add", "D"],
            &x.dims(),
            &["B", "H_kv", "D"],
            &[("T_add", t1 - t0)]
        );
        let allocate = |len: usize| {
            Tensor::<4>::empty([batch, heads, len, head_dim], &x.device()).cast(x.dtype())
        };
        let buffer = match buffer {
            None if t1 <= self.seq_len => allocate(self.seq_len),
            None => allocate(self.allocation_size(t1)),
            Some(buffer) => {
                // The layer's buffer is the step's rows, heads and width.
                let [held] = unpack_shape_contract!(
                    ["B", "H_kv", "held", "D"],
                    &buffer.dims(),
                    &["held"],
                    &[("B", batch), ("H_kv", heads), ("D", head_dim)]
                );
                match held >= t1 {
                    true => buffer,
                    false => {
                        allocate(self.allocation_size(t1)).slice_assign(s![.., .., ..held], buffer)
                    }
                }
            }
        };
        let buffer = buffer.slice_assign(s![.., .., t0..t1], x);
        let history = buffer.clone().slice(s![.., .., ..t1]);
        (buffer, history)
    }

    /// [`KVCacheStorage::Concat`]'s write: `history`, cut back to `t0`, with
    /// `x` appended.
    fn concat(
        history: Option<Tensor<4>>,
        t0: usize,
        x: Tensor<4>,
    ) -> Tensor<4> {
        match history {
            Some(history) if t0 > 0 => {
                let [batch, heads, head_dim] = unpack_shape_contract!(
                    ["B", "H_kv", "T_add", "D"],
                    &x.dims(),
                    &["B", "H_kv", "D"]
                );
                let [held] = unpack_shape_contract!(
                    ["B", "H_kv", "held", "D"],
                    &history.dims(),
                    &["held"],
                    &[("B", batch), ("H_kv", heads), ("D", head_dim)]
                );
                let history = if held > t0 {
                    history.slice(s![.., .., ..t0])
                } else {
                    history
                };
                Tensor::cat(vec![history, x], 2)
            }
            None if t0 > 0 => panic!("a KV cache layer has no history to extend at {t0}"),
            _ => x,
        }
    }

    /// [`KVCacheStorage::MultiLayer`]'s write.
    fn write_multi_layer(
        &mut self,
        layer: usize,
        t0: usize,
        t1: usize,
        k: Tensor<4>,
        v: Tensor<4>,
    ) -> (Tensor<4>, Tensor<4>) {
        let dtype = k.dtype();
        let device = k.device();

        // Release or allocate the cache.
        let mut cache = match self.cache.take() {
            Some(cache) => cache,
            None if t1 <= self.seq_len => self.allocate(self.seq_len, dtype, &device),
            None => self.allocate(self.allocation_size(t1), dtype, &device),
        };

        // Grow the cache if needed.
        let [cached_size] = unpack_shape_contract!(
            ["layers", 2, "B", "H_kv", "T", "D"],
            &cache.dims(),
            &["T"],
            &[
                ("layers", self.n_layers),
                ("B", self.batch_size),
                ("H_kv", self.n_heads),
                ("D", self.head_dim)
            ]
        );
        if t1 > cached_size {
            let needed_t = self.allocation_size(t1);

            cache = self
                .allocate(needed_t, dtype, &device)
                .slice_assign(s![.., .., .., .., ..cached_size, ..], cache);
        }

        // Insert k, v into the cache.
        cache = cache
            .slice_assign(s![layer, 0, .., .., t0..t1], k.unsqueeze())
            .slice_assign(s![layer, 1, .., .., t0..t1], v.unsqueeze());

        // Get a full key/value slice view up to the current position.
        let k = cache
            .clone()
            .slice(s![layer, 0, .., .., ..t1])
            .squeeze_dims::<4>(&[0, 1]);
        let v = cache
            .clone()
            .slice(s![layer, 1, .., .., ..t1])
            .squeeze_dims::<4>(&[0, 1]);

        // Reattach the cache.
        self.cache = Some(cache);
        (k, v)
    }

    fn allocate(
        &self,
        seq_len: usize,
        dtype: DType,
        device: &Device,
    ) -> Tensor<6> {
        Tensor::<6>::empty(
            [
                self.n_layers,
                2,
                self.batch_size,
                self.n_heads,
                seq_len,
                self.head_dim,
            ],
            device,
        )
        .cast(dtype)
    }

    /// Computes the target allocation size for a given required size: whole
    /// chunks, with spare ones, but never past `max_seq_len`.
    pub fn allocation_size(
        &self,
        required_size: usize,
    ) -> usize {
        let size = (required_size.div_ceil(self.chunk_size) + self.extra_chunks) * self.chunk_size;
        match self.max_seq_len {
            Some(max) => size.min(max).max(required_size),
            None => size,
        }
    }

    /// The positions the storage holds (allocated, or concatenated); `None`
    /// before the first write.
    #[cfg(test)]
    fn held_len(&self) -> Option<usize> {
        match &self.cache {
            Some(cache) => Some(cache.dims()[4]),
            None => self.keys[0].as_ref().map(|k| k.dims()[2]),
        }
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::Distribution;
    use serial_test::serial;

    use super::*;
    use crate::{
        errors::testing::{
            ErrorMatcher,
            text,
        },
        support::testing::{
            DeviceMemoryGuard,
            cpu_device,
            guarded_performance_device,
            performance_device,
            seeded_tensor,
        },
    };

    /// The storages a cache can be pinned to.
    const STORAGES: [KVCacheStorage; 3] = [
        KVCacheStorage::Concat,
        KVCacheStorage::PerLayer,
        KVCacheStorage::MultiLayer,
    ];

    /// Writes `t_add` seeded positions to every layer of `cache`, and returns
    /// each layer's `(k, v)` step.
    fn fill(
        cache: &mut KVCache,
        t_add: usize,
        device: &Device,
    ) -> Vec<(Tensor<4>, Tensor<4>)> {
        let shape = [cache.batch_size(), cache.n_heads(), t_add, cache.head_dim()];
        (0..cache.n_layers())
            .map(|layer| {
                let seed = 2 * layer as u64;
                let k = seeded_tensor::<4>(seed, shape, Distribution::Default, device);
                let v = seeded_tensor::<4>(seed + 1, shape, Distribution::Default, device);
                cache.insert_kv(layer, k.clone(), v.clone());
                (k, v)
            })
            .collect()
    }

    /// Prefills a batch-3 cache from a batch-1 source holding `filled`
    /// positions, for every pair of storages, and checks that every layer
    /// reads the source's history back, broadcast over the batch.
    fn check_prefill(
        source_seq_len: usize,
        filled: usize,
    ) {
        for from in STORAGES {
            for to in STORAGES {
                check_prefill_between(source_seq_len, filled, from, to);
            }
        }
    }

    fn check_prefill_between(
        source_seq_len: usize,
        filled: usize,
        from: KVCacheStorage,
        to: KVCacheStorage,
    ) {
        let device = performance_device();
        let _memory = DeviceMemoryGuard::new(&device);

        let [n_heads, head_dim, n_layers] = [2, 4, 2];
        let mut source: KVCache =
            KVCacheConfig::new(1, n_heads, source_seq_len, head_dim, n_layers)
                .with_storage(from)
                .init(&device);
        let steps = fill(&mut source, filled, &device);
        assert_eq!(source.pos(), filled);

        let batch = 3;
        let mut cache: KVCache =
            KVCacheConfig::new(batch, n_heads, source_seq_len, head_dim, n_layers)
                .with_storage(to)
                .init(&device);
        cache.prefill(&source);
        assert_eq!(cache.storage(), to, "{from:?} into {to:?}");
        assert_eq!(cache.pos(), filled);

        // One more position on every layer returns the prefilled history.
        let step = [batch, n_heads, 1, head_dim];
        let history = [batch, n_heads, filled, head_dim];
        for (layer, (k, v)) in steps.into_iter().enumerate() {
            let (k_all, v_all) = cache.insert_kv(
                layer,
                Tensor::zeros(step, &device),
                Tensor::zeros(step, &device),
            );
            assert_eq!(k_all.dims(), [batch, n_heads, filled + 1, head_dim]);
            k_all
                .slice(s![.., .., ..filled])
                .into_data()
                .assert_eq(&k.expand(history).into_data(), true);
            v_all
                .slice(s![.., .., ..filled])
                .into_data()
                .assert_eq(&v.expand(history).into_data(), true);
        }
    }

    /// Under every storage, through growth: 6 positions written, truncated
    /// to 2, then 3 more written, read back as the first 2 and the 3, the
    /// 4 positions dropped gone.
    #[test]
    #[serial]
    fn test_truncate() {
        let (device, _memory) = guarded_performance_device();
        let [batch, n_heads, head_dim, n_layers] = [2, 2, 4, 2];
        for storage in STORAGES {
            let mut cache = KVCacheConfig::new(batch, n_heads, 4, head_dim, n_layers)
                .with_chunk_size(2)
                .with_storage(storage)
                .init(&device);
            let first = fill(&mut cache, 6, &device);
            cache.truncate(2);
            assert_eq!(cache.pos(), 2, "{storage:?}");

            let step = [batch, n_heads, 3, head_dim];
            for (layer, (k, v)) in first.into_iter().enumerate() {
                let k_new = Tensor::<4>::ones(step, &device) * (layer as f32 + 7.0);
                let v_new = Tensor::<4>::ones(step, &device) * (layer as f32 + 9.0);
                let (k_all, v_all) = cache.insert_kv(layer, k_new.clone(), v_new.clone());
                let expected_k = Tensor::cat(vec![k.slice(s![.., .., ..2]), k_new], 2);
                let expected_v = Tensor::cat(vec![v.slice(s![.., .., ..2]), v_new], 2);
                k_all.into_data().assert_eq(&expected_k.into_data(), true);
                v_all.into_data().assert_eq(&expected_v.into_data(), true);
            }
            assert_eq!(cache.pos(), 5, "{storage:?}");
        }
    }

    /// A windowed layer returns its retained window with the step, and keeps
    /// only its last `window - 1` positions, under every storage; a layer
    /// without a window keeps everything.
    #[test]
    #[serial]
    fn test_window_retention() {
        let device = cpu_device();
        let [batch, heads, head_dim] = [1, 1, 2];
        for storage in STORAGES {
            let mut cache = KVCacheConfig::new(batch, heads, 4, head_dim, 2)
                .with_storage(storage)
                .with_layer_windows(vec![Some(3), None])
                .init(&device);
            let step = |cache: &mut KVCache, at: usize, n: usize| {
                let x = |layer: usize| {
                    Tensor::<1, Int>::arange(at as i64..(at + n) as i64, &device)
                        .float()
                        .add_scalar(100.0 * layer as f32)
                        .reshape([1, 1, n, 1])
                        .repeat_dim(3, head_dim)
                };
                let out: Vec<Vec<f32>> = (0..2)
                    .map(|layer| {
                        let (k, _) = cache.insert_kv(layer, x(layer), x(layer));
                        k.slice(s![.., .., .., 0..1])
                            .into_data()
                            .convert::<f32>()
                            .try_into_vec::<f32>()
                            .unwrap()
                    })
                    .collect();
                out
            };
            let out = step(&mut cache, 0, 4);
            assert_eq!(out[0], [0.0, 1.0, 2.0, 3.0], "{storage:?}");
            assert_eq!(cache.retained_from(), 2, "{storage:?}: keeps 2, 3");
            let out = step(&mut cache, 4, 1);
            assert_eq!(out[0], [2.0, 3.0, 4.0], "{storage:?}: the window");
            assert_eq!(out[1], [100.0, 101.0, 102.0, 103.0, 104.0], "{storage:?}");
            assert_eq!(cache.retained_from(), 3, "{storage:?}");
            let out = step(&mut cache, 5, 2);
            assert_eq!(out[0], [3.0, 4.0, 5.0, 6.0], "{storage:?}");
            assert_eq!(cache.retained_from(), 5, "{storage:?}");
        }
    }

    /// A windowed cache rewinds within what it retains, or to 0, and refuses
    /// anything between; a reorder and a prefill carry the windows along.
    #[test]
    #[serial]
    fn test_window_truncate_reorder_prefill() {
        let device = cpu_device();
        let config = KVCacheConfig::new(2, 1, 4, 2, 1).with_layer_windows(vec![Some(3)]);
        let mut cache = config.clone().init(&device);
        let rows = |values: [f32; 2], n: usize| {
            Tensor::<1>::from_floats(values, &device)
                .reshape([2, 1, 1, 1])
                .repeat_dim(2, n)
                .repeat_dim(3, 2)
        };
        cache.insert_kv(0, rows([1.0, 2.0], 5), rows([1.0, 2.0], 5));
        assert_eq!((cache.pos(), cache.retained_from()), (5, 3));
        assert!(cache.can_truncate(4) && cache.can_truncate(3) && cache.can_truncate(0));
        assert!(!cache.can_truncate(2) && !cache.can_truncate(6));

        cache.reorder(&[1, 1]);
        let mut copy = config.clone().with_batch_size(2).init(&device);
        copy.prefill(&cache);
        assert_eq!((copy.pos(), copy.retained_from()), (5, 3));
        let (k, _) = copy.insert_kv(0, rows([7.0, 7.0], 1), rows([7.0, 7.0], 1));
        let firsts: Vec<f32> = k
            .slice(s![.., .., .., 0..1])
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .unwrap();
        assert_eq!(firsts, [2.0, 2.0, 7.0, 2.0, 2.0, 7.0], "row 1 in both");

        cache.truncate(4);
        assert_eq!(cache.pos(), 4);
        cache.truncate(0);
        assert_eq!((cache.pos(), cache.retained_from()), (0, 0));
    }

    /// A windowed cache panics on a rewind below the positions its window still
    /// keeps.
    #[test]
    #[serial]
    #[should_panic(expected = "a sliding window keeps positions from 3")]
    fn test_window_truncate_past_the_window_panics() {
        let device = cpu_device();
        let mut cache = KVCacheConfig::new(1, 1, 4, 2, 1)
            .with_layer_windows(vec![Some(3)])
            .init(&device);
        let x = Tensor::<4>::zeros([1, 1, 5, 2], &device);
        cache.insert_kv(0, x.clone(), x);
        cache.truncate(2);
    }

    /// `truncate` panics on a length past the cache's position.
    #[test]
    #[serial]
    #[should_panic(expected = "cannot truncate")]
    fn test_truncate_past_the_position_panics() {
        let mut cache = KVCacheConfig::new(1, 1, 4, 2, 1).init(&cpu_device());
        cache.truncate(1);
    }

    /// The source's storage is longer than its position: 3 of 8 filled.
    #[test]
    #[serial]
    fn test_prefill_from_partly_filled_cache() {
        let (_device, _memory) = guarded_performance_device();
        check_prefill(8, 3);
    }

    /// The source grew past its configured length: 6 positions in a cache
    /// configured for 4, so its storage was reallocated in chunks.
    #[test]
    #[serial]
    fn test_prefill_from_grown_cache() {
        let (_device, _memory) = guarded_performance_device();
        check_prefill(4, 6);
    }

    /// The source's storage is exactly its position.
    #[test]
    #[serial]
    fn test_prefill_from_full_cache() {
        let (_device, _memory) = guarded_performance_device();
        check_prefill(5, 5);
    }

    /// A decode's config is batch 1, the rest as given.
    #[test]
    fn test_for_decode() {
        let config = KVCacheConfig::for_decode(2, 16, 4, 3);
        let full = KVCacheConfig::new(1, 2, 16, 4, 3);
        assert_eq!(
            (
                config.batch_size,
                config.n_heads,
                config.seq_len,
                config.head_dim,
                config.n_layers
            ),
            (
                full.batch_size,
                full.n_heads,
                full.seq_len,
                full.head_dim,
                full.n_layers
            )
        );
    }

    /// `KVCacheConfig` defaults to 1024-position chunks and no cap;
    /// `allocation_size` rounds up to whole chunks plus a spare one, never past
    /// `max_seq_len`.
    #[test]
    #[serial]
    fn test_config_sizing() {
        let config = KVCacheConfig::new(1, 2, 16, 4, 3);
        assert_eq!(config.chunk_size(), 1024);
        assert_eq!(config.max_seq_len(), None);

        let config = config
            .with_batch_size(5)
            .with_seq_len(32)
            .with_chunk_size(8)
            .with_max_seq_len(Some(40));
        let cache = config.init(&cpu_device());
        assert_eq!(cache.batch_size(), 5);
        assert_eq!(cache.seq_len(), 32);
        assert_eq!(cache.chunk_size(), 8);
        assert_eq!(cache.max_seq_len(), Some(40));

        // Whole chunks, a spare one, and never past the cap.
        assert_eq!(cache.allocation_size(33), 40);
        assert_eq!(cache.allocation_size(17), 32);
        let uncapped = KVCacheConfig::new(1, 2, 16, 4, 3)
            .with_chunk_size(8)
            .init(&cpu_device());
        assert_eq!(uncapped.allocation_size(33), 48);
    }

    /// A config whose fields disagree is refused, naming what is wrong.
    #[test]
    #[serial]
    fn test_config_refuses_disagreeing_fields() {
        let device = cpu_device();
        let illegal = |config: KVCacheConfig, message: &str| {
            ErrorMatcher::illegal()
                .display(text::eq(message))
                .assert_err(&config.try_init(&device));
        };
        illegal(
            KVCacheConfig::new(1, 2, 16, 4, 3).with_max_seq_len(Some(8)),
            "KVCacheConfig.seq_len: seq_len (16) must be <= max_seq_len (8)",
        );
        illegal(
            KVCacheConfig::new(1, 2, 16, 4, 3).with_chunk_size(0),
            "KVCacheConfig.chunk_size: must not be zero or empty",
        );
        illegal(
            KVCacheConfig::new(1, 2, 16, 4, 3).with_layer_windows(vec![None]),
            "KVCacheConfig.layer_windows: layer_windows.len() (1) must be == n_layers (3)",
        );
        illegal(
            KVCacheConfig::new(1, 2, 16, 4, 1).with_layer_windows(vec![Some(0)]),
            "KVCacheConfig.layer_windows: must not be zero or empty",
        );
    }

    /// A new cache has its storage resolved for its device, never `Auto`.
    #[test]
    #[serial]
    fn test_storage_is_resolved_at_init() {
        let device = cpu_device();
        let cache = KVCacheConfig::new(1, 1, 4, 2, 1).init(&device);
        assert_eq!(cache.storage(), KVCacheStorage::Auto.resolve(&device));
        assert_ne!(cache.storage(), KVCacheStorage::Auto);
    }

    /// A new cache is on its device until it holds tensors, then on theirs.
    #[test]
    #[serial]
    fn test_device_at_init() {
        let device = cpu_device();
        let mut cache = KVCacheConfig::new(1, 1, 4, 2, 1).init(&device);
        assert!(cache.device() == device);
        let t = Tensor::<4>::zeros([1, 1, 2, 2], &device);
        cache.insert_kv(0, t.clone(), t);
        assert!(cache.device() == device);
    }

    /// A write from another device is refused, naming both: the cache never
    /// moves data between devices. Runs where the test devices differ.
    #[test]
    #[serial]
    fn test_a_write_from_another_device_panics() {
        let (cpu, other) = (cpu_device(), performance_device());
        if cpu == other {
            return;
        }
        let _memory = DeviceMemoryGuard::new(&other);
        let t = Tensor::<4>::zeros([1, 1, 2, 2], &other);
        let written = std::panic::catch_unwind(core::panic::AssertUnwindSafe(|| {
            let mut cache = KVCacheConfig::new(1, 1, 4, 2, 1).init(&cpu);
            cache.insert_kv(0, t.clone(), t.clone());
        }));
        let message = *written
            .expect_err("a write from another device")
            .downcast::<String>()
            .expect("a formatted panic");
        assert!(message.starts_with("a KV cache's keys on "), "{message}");
    }

    /// A capped cache grows to its cap, and no further: a decode may fill it
    /// exactly.
    #[test]
    #[serial]
    fn test_growth_stops_at_the_cap() {
        let (device, _memory) = guarded_performance_device();
        for storage in STORAGES {
            let mut cache = KVCacheConfig::new(1, 2, 2, 4, 2)
                .with_chunk_size(4)
                .with_max_seq_len(Some(6))
                .with_storage(storage)
                .init(&device);
            fill(&mut cache, 4, &device);
            fill(&mut cache, 2, &device);
            assert_eq!(cache.pos(), 6);
            assert_eq!(cache.held_len(), Some(6), "{storage:?}");
        }
    }

    /// A write that would take a capped cache past `max_seq_len` panics.
    #[test]
    #[serial]
    #[should_panic(expected = "past its max_seq_len")]
    fn test_a_step_past_the_cap_panics() {
        let (device, _memory) = guarded_performance_device();
        let mut cache = KVCacheConfig::new(1, 2, 2, 4, 2)
            .with_max_seq_len(Some(4))
            .init(&device);
        fill(&mut cache, 3, &device);
        fill(&mut cache, 2, &device);
    }

    /// `KVCacheModel::new_kv_cache` builds the model's config at the requested
    /// batch size, its storage auto-resolved for the device.
    #[test]
    fn test_a_model_hands_out_its_cache() {
        struct Model;
        impl KVCacheModel for Model {
            fn kv_cache_config(&self) -> KVCacheConfig {
                KVCacheConfig::new(1, 2, 16, 4, 3).with_max_seq_len(Some(64))
            }
        }
        let cache = Model.new_kv_cache(7, &cpu_device());
        assert_eq!(cache.batch_size(), 7);
        assert_eq!(cache.n_layers(), 3);
        assert_eq!(cache.seq_len(), 16);
        assert_eq!(cache.max_seq_len(), Some(64));
        assert_eq!(cache.storage(), KVCacheStorage::auto_for(&cpu_device()));
    }

    /// Every storage returns the same history through the same writes: a
    /// prompt, steps past the pre-size (growth), a reset and rewrite, and a
    /// step after it.
    #[test]
    #[serial]
    fn test_the_storages_agree() {
        let (device, _memory) = guarded_performance_device();
        let [batch, heads, head_dim, layers] = [2, 3, 4, 2];
        let step = |seed: u64, t: usize| {
            seeded_tensor::<4>(
                seed,
                [batch, heads, t, head_dim],
                Distribution::Default,
                &device,
            )
        };
        // (positions written, then whether to reset first).
        let script = [(3, false), (1, false), (4, false), (2, true), (1, false)];
        let run = |storage: KVCacheStorage| {
            let mut cache = KVCacheConfig::new(batch, heads, 4, head_dim, layers)
                .with_chunk_size(2)
                .with_storage(storage)
                .init(&device);
            let mut histories = Vec::new();
            for (i, &(t, reset)) in script.iter().enumerate() {
                if reset {
                    cache.reset();
                }
                for layer in 0..layers {
                    let seed = 10 * i as u64 + 2 * layer as u64;
                    let (k, v) = cache.insert_kv(layer, step(seed, t), step(seed + 1, t));
                    histories.push((k.into_data(), v.into_data()));
                }
            }
            assert_eq!(cache.storage(), storage);
            histories
        };
        let want = run(KVCacheStorage::MultiLayer);
        for storage in [KVCacheStorage::Concat, KVCacheStorage::PerLayer] {
            for ((k, v), (want_k, want_v)) in run(storage).iter().zip(&want) {
                k.assert_eq(want_k, true);
                v.assert_eq(want_v, true);
            }
        }
    }

    /// The cross-attention store: set per layer, its group taken from the
    /// batches, read back unchanged, kept through `reset` and `reorder`, and
    /// dropped by `clear_cross_kv`.
    #[test]
    #[serial]
    fn test_cross_kv_is_set_once_and_kept() {
        let (device, _memory) = guarded_performance_device();
        let [heads, head_dim, layers, cross_len] = [2, 4, 2, 5];
        for storage in STORAGES {
            let mut cache = KVCacheConfig::new(6, heads, 4, head_dim, layers)
                .with_storage(storage)
                .init(&device);
            assert_eq!(cache.group(), 1);
            assert!(cache.cross_kv(0).is_none());
            assert_eq!(cache.dtype(), None);

            let cross: Vec<(Tensor<4>, Tensor<4>)> = (0..layers)
                .map(|layer| {
                    let seed = 100 + 2 * layer as u64;
                    let shape = [2, heads, cross_len, head_dim];
                    (
                        seeded_tensor::<4>(seed, shape, Distribution::Default, &device),
                        seeded_tensor::<4>(seed + 1, shape, Distribution::Default, &device),
                    )
                })
                .collect();
            for (layer, (k, v)) in cross.iter().enumerate() {
                cache.set_cross_kv(layer, k.clone(), v.clone());
            }
            assert_eq!(cache.group(), 3, "6 decode rows over 2 encoder rows");
            assert!(cache.dtype().is_some());

            fill(&mut cache, 2, &device);
            cache.reorder(&[5, 4, 3, 2, 1, 0]);
            cache.reset();
            for (layer, (k, v)) in cross.iter().enumerate() {
                let (got_k, got_v) = cache.cross_kv(layer).expect("set");
                got_k.into_data().assert_eq(&k.clone().into_data(), true);
                got_v.into_data().assert_eq(&v.clone().into_data(), true);
            }
            cache.clear_cross_kv();
            assert!((0..layers).all(|layer| cache.cross_kv(layer).is_none()));
        }
    }

    /// `set_cross_kv` panics when the cross rows do not divide the batch.
    #[test]
    #[serial]
    #[should_panic(expected = "5 !~ (group*rows) :: No integer solution")]
    fn test_cross_kv_rows_must_divide_the_batch() {
        let device = cpu_device();
        let mut cache = KVCacheConfig::new(5, 2, 4, 4, 1).init(&device);
        cache.set_cross_kv(
            0,
            Tensor::zeros([2, 2, 3, 4], &device),
            Tensor::zeros([2, 2, 3, 4], &device),
        );
    }

    /// `set_cross_kv` panics when a later layer's rows imply a different group
    /// than the first layer's.
    #[test]
    #[serial]
    #[should_panic(expected = "shares one group")]
    fn test_cross_kv_layers_share_a_group() {
        let device = cpu_device();
        let mut cache = KVCacheConfig::new(4, 2, 4, 4, 2).init(&device);
        cache.set_cross_kv(
            0,
            Tensor::zeros([2, 2, 3, 4], &device),
            Tensor::zeros([2, 2, 3, 4], &device),
        );
        cache.set_cross_kv(
            1,
            Tensor::zeros([1, 2, 3, 4], &device),
            Tensor::zeros([1, 2, 3, 4], &device),
        );
    }

    /// `reorder` picks the history's rows, duplicates included, in every
    /// storage, and later steps append to the reordered rows: in buffers
    /// grown past their pre-size, and in buffers pre-sized well past what
    /// they hold (whose unwritten positions a reorder leaves alone).
    #[test]
    #[serial]
    fn test_reorder_picks_history_rows() {
        let (device, _memory) = guarded_performance_device();
        let [batch, heads, head_dim, layers] = [3, 2, 4, 2];
        let sources = [2, 0, 2];
        let indices = Tensor::<1, Int>::from_data([2i64, 0, 2], &device);
        for (storage, pre_size) in STORAGES.into_iter().flat_map(|s| [(s, 2), (s, 16)]) {
            let mut cache = KVCacheConfig::new(batch, heads, pre_size, head_dim, layers)
                .with_chunk_size(2)
                .with_storage(storage)
                .init(&device);
            // 3 positions: past the pre-size, so the buffers have grown.
            let before: Vec<(Tensor<4>, Tensor<4>)> = (0..layers)
                .map(|layer| {
                    let shape = [batch, heads, 3, head_dim];
                    let seed = 2 * layer as u64;
                    let k = seeded_tensor::<4>(seed, shape, Distribution::Default, &device);
                    let v = seeded_tensor::<4>(seed + 1, shape, Distribution::Default, &device);
                    cache.insert_kv(layer, k.clone(), v.clone());
                    (k, v)
                })
                .collect();

            cache.reorder(&sources);
            assert_eq!(cache.pos(), 3);

            for (layer, (k, v)) in before.into_iter().enumerate() {
                let step = [batch, heads, 1, head_dim];
                let (k_all, v_all) = cache.insert_kv(
                    layer,
                    Tensor::zeros(step, &device),
                    Tensor::zeros(step, &device),
                );
                assert_eq!(
                    k_all.dims(),
                    [batch, heads, 4, head_dim],
                    "{storage:?} pre-sized {pre_size}"
                );
                k_all
                    .slice(s![.., .., ..3])
                    .into_data()
                    .assert_eq(&k.select(0, indices.clone()).into_data(), true);
                v_all
                    .slice(s![.., .., ..3])
                    .into_data()
                    .assert_eq(&v.select(0, indices.clone()).into_data(), true);
            }
        }
    }

    /// `reorder` panics unless it gets exactly one source row per batch row.
    #[test]
    #[serial]
    #[should_panic(expected = "one source row per batch row")]
    fn test_reorder_takes_one_source_per_row() {
        let mut cache = KVCacheConfig::new(3, 2, 4, 4, 1).init(&cpu_device());
        cache.reorder(&[0, 1]);
    }

    /// The backend names burn 0.22's dispatch reports, as seen on the CPU,
    /// Metal, Vulkan and CUDA, with and without fusion.
    #[test]
    fn test_backend_stack_parses_backend_names() {
        let parse = BackendStack::parse;
        let stack = |fused, runtime| BackendStack { fused, runtime };
        assert_eq!(parse("dispatch<flex>"), stack(false, Runtime::Other));
        assert_eq!(
            parse("dispatch<cubecl<wgpu<spirv>>>"),
            stack(false, Runtime::Wgpu)
        );
        assert_eq!(
            parse("dispatch<fusion<cubecl<wgpu<spirv>>>>"),
            stack(true, Runtime::Wgpu)
        );
        assert_eq!(parse("dispatch<cubecl<cuda>>"), stack(false, Runtime::Cuda));
        assert_eq!(
            parse("dispatch<cubecl<wgpu<msl>>>"),
            stack(false, Runtime::Wgpu)
        );
        assert_eq!(
            parse("dispatch<fusion<cubecl<wgpu<msl>>>>"),
            stack(true, Runtime::Wgpu)
        );
        assert_eq!(
            parse("dispatch<fusion<cubecl<cuda>>>"),
            stack(true, Runtime::Cuda)
        );
        assert_eq!(
            parse("dispatch<autodiff<fusion<cubecl<wgpu<spirv>>>>>"),
            stack(true, Runtime::Wgpu)
        );
    }

    /// The device this test runs on reports a backend name the parser
    /// understands: a cubecl device's names its runtime.
    #[test]
    #[serial]
    fn test_backend_stack_reads_the_device() {
        use burn_backend::Backend;
        let (device, _memory) = guarded_performance_device();
        let name = burn_dispatch::Dispatch::name(device.as_dispatch());
        let stack = BackendStack::of(&device);
        println!(
            "backend {name}: {stack:?}, Auto is {:?}",
            KVCacheStorage::auto_for(&device)
        );
        assert_eq!(stack.fused, name.contains("fusion<"), "{name}");
        if name.contains("cubecl<") {
            assert!(
                name.contains("cubecl<wgpu")
                    || name.contains("cubecl<cuda")
                    || stack.runtime == Runtime::Other,
                "{name}"
            );
        }
    }

    /// `Auto` resolves when the cache is built, for its device: on the CPU,
    /// to `PerLayer`.
    #[test]
    #[serial]
    fn test_auto_resolves_at_init() {
        let device = cpu_device();
        assert_eq!(KVCacheStorage::auto_for(&device), KVCacheStorage::PerLayer);
        assert_eq!(
            KVCacheStorage::Concat.resolve(&device),
            KVCacheStorage::Concat
        );

        let mut cache = KVCacheConfig::new(1, 2, 4, 4, 1).init(&device);
        assert_eq!(cache.storage(), KVCacheStorage::PerLayer);
        cache.insert_kv(
            0,
            Tensor::zeros([1, 2, 1, 4], &device),
            Tensor::zeros([1, 2, 1, 4], &device),
        );
        assert_eq!(cache.storage(), KVCacheStorage::PerLayer);
    }
}
