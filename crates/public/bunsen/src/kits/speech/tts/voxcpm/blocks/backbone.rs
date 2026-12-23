//! [`VoxCpmBackbone`]: the language models over text and patches.

use burn::{
    Tensor,
    config::Config,
    module::Module,
    nn::{
        Linear,
        LinearConfig,
    },
    prelude::{
        Device,
        Int,
    },
    tensor::{
        DType,
        activation::silu,
    },
};

use crate::{
    blocks::{
        quantization::{
            ScalarQuantizationBottleneck,
            ScalarQuantizationBottleneckConfig,
            ScalarQuantizationBottleneckMeta,
        },
        transformers::{
            decoders::stack::{
                DecoderStack,
                DecoderStackCache,
                DecoderStackMeta,
                UniformStackConfig,
            },
            embedding::{
                RotaryEmbeddingConfig,
                TokenEmbedding,
                TokenEmbeddingConfig,
                TokenEmbeddingMeta,
            },
        },
    },
    burner::{
        module::{
            CanonicalKeys,
            ModuleInit,
            Rekey,
            module_float_dtype,
        },
        tensor::Widening,
    },
    errors::BunsenResult,
    kits::language::generation::attention_lm::AttentionLmContractConfig,
    ops::transformers::attention::{
        KVCache,
        KVCacheMeta,
        KVCacheStorage,
    },
};

/// Common meta for [`VoxCpmBackbone`] and its config.
pub trait VoxCpmBackboneMeta {
    /// The text vocabulary: the embedding's rows.
    fn n_vocab(&self) -> usize;

    /// The language models' width, `D`.
    fn d_model(&self) -> usize;

    /// The base language model's layers.
    fn base_layers(&self) -> usize;

    /// The residual language model's layers.
    fn residual_layers(&self) -> usize;

    /// The finite scalar quantization's latent width.
    fn fsq_dim(&self) -> usize;

    /// The local encoder's width, `H_enc`: the width of a patch's row.
    fn encoder_width(&self) -> usize;

    /// The local diffusion transformer's width, `H_dit`: the width of `mu`'s
    /// rows.
    fn dit_width(&self) -> usize;
}

/// Config for [`VoxCpmBackbone`].
#[derive(Config, Debug)]
pub struct VoxCpmBackboneConfig {
    /// The base language model's geometry: its vocabulary, width, layers,
    /// heads, feed-forward, norms and rotary embedding. Its embedding and
    /// dense stack are built from it; its head is unused.
    pub lm: AttentionLmContractConfig,

    /// The residual language model's layers: [`lm`](Self::lm)'s geometry
    /// otherwise ([`residual_lm`](Self::residual_lm)).
    pub residual_layers: usize,

    /// Whether the residual language model turns its queries and keys by
    /// the rotary embedding (`VoxCPM`'s `residual_lm_no_rope` false).
    #[config(default = false)]
    pub residual_rope: bool,

    /// The finite scalar quantization's latent width (`fsq_dim`).
    pub fsq_dim: usize,

    /// The finite scalar quantization's levels each side of zero
    /// (`fsq_scale`).
    pub fsq_scale: usize,

    /// The local encoder's width, `H_enc`.
    pub encoder_width: usize,

    /// The local diffusion transformer's width, `H_dit`.
    pub dit_width: usize,
}

impl VoxCpmBackboneConfig {
    /// The base language model's stack: [`lm`](Self::lm)'s
    /// [`dense_stack`](AttentionLmContractConfig::dense_stack), causal, its
    /// rotary embedding turned in f32 ([`Widening::F32`]).
    pub fn base_stack(&self) -> UniformStackConfig {
        let mut stack = self.lm.dense_stack();
        stack.rotary.widening = Widening::F32;
        stack
    }

    /// The residual language model's geometry: [`lm`](Self::lm) at
    /// [`residual_layers`](Self::residual_layers) layers.
    pub fn residual_lm(&self) -> AttentionLmContractConfig {
        let mut lm = self.lm.clone();
        lm.n_layers = self.residual_layers;
        lm
    }

    /// The residual language model's stack:
    /// [`residual_lm`](Self::residual_lm)'s dense stack, causal; turned by the
    /// rotary embedding in f32 if [`residual_rope`](Self::residual_rope), else
    /// unrotated.
    pub fn residual_stack(&self) -> UniformStackConfig {
        let mut stack = self.residual_lm().dense_stack();
        if self.residual_rope {
            stack.rotary.widening = Widening::F32;
        } else {
            stack.rotary = RotaryEmbeddingConfig::unrotated(self.lm.head_dim);
        }
        stack
    }

    /// The text embedding: a plain table, `n_vocab` by `D`.
    pub fn embedding(&self) -> TokenEmbeddingConfig {
        TokenEmbeddingConfig::new(self.lm.n_vocab, self.lm.d_model)
    }

    /// The finite scalar quantization of the base language model's output:
    /// `D` to [`fsq_dim`](Self::fsq_dim) levels and back.
    pub fn fsq(&self) -> ScalarQuantizationBottleneckConfig {
        ScalarQuantizationBottleneckConfig::new(self.lm.d_model, self.fsq_dim, self.fsq_scale)
    }
}

impl VoxCpmBackboneMeta for VoxCpmBackboneConfig {
    fn n_vocab(&self) -> usize {
        self.lm.n_vocab
    }

    fn d_model(&self) -> usize {
        self.lm.d_model
    }

    fn base_layers(&self) -> usize {
        self.lm.n_layers
    }

    fn residual_layers(&self) -> usize {
        self.residual_layers
    }

    fn fsq_dim(&self) -> usize {
        self.fsq_dim
    }

    fn encoder_width(&self) -> usize {
        self.encoder_width
    }

    fn dit_width(&self) -> usize {
        self.dit_width
    }
}

impl ModuleInit<VoxCpmBackbone> for VoxCpmBackboneConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<VoxCpmBackbone> {
        let d = self.d_model();
        Ok(VoxCpmBackbone {
            embedding: self.embedding().try_init(device)?,
            base_lm: self.base_stack().try_init(device)?,
            residual_lm: self.residual_stack().try_init(device)?,
            fsq: self.fsq().try_init(device)?,
            enc_to_lm_proj: LinearConfig::new(self.encoder_width, d).init(device),
            lm_to_dit_proj: LinearConfig::new(d, self.dit_width).init(device),
            res_to_dit_proj: LinearConfig::new(d, self.dit_width).init(device),
            fusion_concat_proj: LinearConfig::new(2 * d, d).init(device),
            stop_proj: LinearConfig::new(d, d).init(device),
            stop_head: LinearConfig::new(d, 2).with_bias(false).init(device),
        })
    }
}

/// One stack's stored key/value prefix: each layer's keys and values, the
/// keys turned by the rotary embedding at positions `0..T`, as the stack's
/// own attention caches them.
///
/// A `VoxCPM` voice is two of these, the base and the residual language
/// model's, over a reference recording.
#[derive(Module, Debug)]
pub struct VoxCpmKvPrefix {
    /// `[L, B, H_kv, T, D]`: each layer's keys.
    pub keys: Tensor<5>,

    /// `[L, B, H_kv, T, D]`: each layer's values.
    pub values: Tensor<5>,
}

impl VoxCpmKvPrefix {
    /// The prefix's positions, `T`.
    pub fn len(&self) -> usize {
        self.keys.dims()[3]
    }

    /// Whether the prefix holds no positions.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Writes the prefix into `cache` at its position, every layer in order
    /// ([`KVCache::insert_kv`]), so the cache advances by `T`; a one-row
    /// prefix fills every row of the cache. The tensors are cast to `dtype`
    /// first.
    ///
    /// # Panics
    /// If the prefix's layers, rows, heads or head width do not fit the
    /// cache's, or the cache cannot hold `T` more positions.
    pub fn write_to(
        &self,
        cache: &mut KVCache,
        dtype: DType,
    ) {
        let [t] = crate::contracts::unpack_shape_contract!(
            ["L", "B", "H_kv", "T", "D"],
            &self.keys.dims(),
            &["T"],
            &[
                ("L", cache.n_layers()),
                ("H_kv", cache.n_heads()),
                ("D", cache.head_dim())
            ]
        );
        crate::contracts::assert_shape_contract!(
            ["L", "B", "H_kv", "T", "D"],
            &self.values.dims(),
            &[
                ("L", cache.n_layers()),
                ("B", self.keys.dims()[1]),
                ("H_kv", cache.n_heads()),
                ("T", t),
                ("D", cache.head_dim())
            ]
        );
        let shape = [cache.batch_size(), cache.n_heads(), t, cache.head_dim()];
        let layer = |x: &Tensor<5>, l: usize| {
            x.clone()
                .narrow(0, l, 1)
                .squeeze_dim::<4>(0)
                .expand(shape)
                .cast(dtype)
        };
        for l in 0..cache.n_layers() {
            cache.insert_kv(l, layer(&self.keys, l), layer(&self.values, l));
        }
    }
}

/// What a [`VoxCpmBackbone`] decode carries between steps: each language
/// model's cache, and the hidden states that condition the next patch.
///
/// Made by [`VoxCpmBackbone::prefill`], advanced by
/// [`VoxCpmBackbone::step`].
#[derive(Module, Debug)]
pub struct VoxCpmBackboneState {
    /// The base language model's cache.
    pub base: DecoderStackCache,

    /// The residual language model's cache.
    pub residual: DecoderStackCache,

    /// `[B, D]`: the base language model's last hidden state (`lm_h`); after
    /// the prefill, the text's last position, unquantized; after a step,
    /// the step's output through the quantization.
    pub lm_hidden: Tensor<2>,

    /// `[B, D]`: the residual language model's last hidden state (`res_h`).
    pub residual_hidden: Tensor<2>,
}

/// A [`VoxCpmBackbone::prefill`]'s decode state, and the hidden states of
/// every text position.
#[derive(Module, Debug)]
pub struct VoxCpmBackbonePrefill {
    /// The decode's state after the text.
    pub state: VoxCpmBackboneState,

    /// `[B, N, D]`: the base language model's output at each text position,
    /// normalized.
    pub base_hidden: Tensor<3>,

    /// `[B, N, D]`: the residual language model's output at each text
    /// position, normalized.
    pub residual_hidden: Tensor<3>,
}

/// What a [`VoxCpmBackbone::step`] computed on the way, beside the state it
/// advanced.
#[derive(Module, Debug)]
pub struct VoxCpmBackboneStep {
    /// `[B, D]`: the patch's row as the language models read it
    /// (`enc_to_lm_proj` of its local encoder row).
    pub lm_input: Tensor<2>,

    /// `[B, D]`: the base language model's output, normalized, before the
    /// quantization.
    pub base_hidden: Tensor<2>,
}

/// `VoxCPM`'s language models, and what joins them to its local stacks.
///
/// - The **base language model** ([`base_lm`](Self::base_lm)) reads the text
///   through its [`embedding`](Self::embedding), then each generated patch as
///   the local encoder's row through [`enc_to_lm_proj`](Self::enc_to_lm_proj);
///   its output is quantized by [`fsq`](Self::fsq) at every patch.
/// - The **residual language model** ([`residual_lm`](Self::residual_lm)) reads
///   the base model's output fused with the same input ([`fuse`](Self::fuse)):
///   at a text position the base output and zeros, at a patch the quantized
///   output and the patch's row.
/// - The next patch's conditioning, `mu` ([`mu`](Self::mu)), is the two models'
///   last hidden states, each projected to the local diffusion transformer's
///   width as a row of its own.
/// - The stop head ([`stop_logits`](Self::stop_logits)) reads the base model's
///   last hidden state: `stop_head(SiLU(stop_proj(lm_h)))`, logit 1 to stop.
///
/// A decode starts from a voice, each model's stored key/value prefix
/// ([`VoxCpmKvPrefix`]), with the text after it
/// ([`prefill`](Self::prefill)), then takes one patch a step
/// ([`step`](Self::step)).
///
/// ## Discussion
///
/// The base model's last hidden state after the prefill is unquantized: the
/// quantization applies to the outputs at patches only, as `VoxCPM`'s
/// generation does.
#[derive(Module, Debug)]
pub struct VoxCpmBackbone {
    /// The text embedding.
    pub embedding: TokenEmbedding,

    /// The base language model: causal, rotary.
    pub base_lm: DecoderStack,

    /// The residual language model: causal.
    pub residual_lm: DecoderStack,

    /// The finite scalar quantization of the base model's output at a patch.
    pub fsq: ScalarQuantizationBottleneck,

    /// A patch's local encoder row to the language models' width, `[H_enc,
    /// D]`, with a bias.
    pub enc_to_lm_proj: Linear,

    /// The base model's state to a `mu` row, `[D, H_dit]`, with a bias.
    pub lm_to_dit_proj: Linear,

    /// The residual model's state to a `mu` row, `[D, H_dit]`, with a bias.
    pub res_to_dit_proj: Linear,

    /// The residual model's input from the base output and the input,
    /// concatenated, `[2 D, D]`, with a bias.
    pub fusion_concat_proj: Linear,

    /// The stop head's hidden projection, `[D, D]`, with a bias.
    pub stop_proj: Linear,

    /// The stop logits, `[D, 2]`, without a bias.
    pub stop_head: Linear,
}

impl VoxCpmBackboneMeta for VoxCpmBackbone {
    fn n_vocab(&self) -> usize {
        self.embedding.n_vocab()
    }

    fn d_model(&self) -> usize {
        self.base_lm.d_model()
    }

    fn base_layers(&self) -> usize {
        self.base_lm.n_layers()
    }

    fn residual_layers(&self) -> usize {
        self.residual_lm.n_layers()
    }

    fn fsq_dim(&self) -> usize {
        self.fsq.d_latent()
    }

    fn encoder_width(&self) -> usize {
        self.enc_to_lm_proj.weight.dims()[0]
    }

    fn dit_width(&self) -> usize {
        self.lm_to_dit_proj.weight.dims()[1]
    }
}

impl VoxCpmBackbone {
    /// The rows of [`mu`](Self::mu): the base model's and the residual
    /// model's.
    pub const MU_ROWS: usize = 2;

    /// The residual model's input: `fusion_concat_proj([base, input])`.
    ///
    /// # Arguments
    /// - `base` - `[B, N, D]`: the base model's output.
    /// - `input` - `[B, N, D]`: what the base model read (zeros at text
    ///   positions).
    ///
    /// # Returns
    /// `[B, N, D]`.
    pub fn fuse(
        &self,
        base: Tensor<3>,
        input: Tensor<3>,
    ) -> Tensor<3> {
        crate::contracts::assert_shape_contract!(
            ["B", "N", "D"],
            &input.dims(),
            &[
                ("B", base.dims()[0]),
                ("N", base.dims()[1]),
                ("D", self.d_model())
            ]
        );
        self.fusion_concat_proj
            .forward(Tensor::cat(vec![base, input], 2))
    }

    /// The decode's start: the voice's prefixes written into fresh caches
    /// of `positions` positions, then the text over them, at positions `T..`
    /// (`T` the prefix's), each text position seeing the prefix and the text
    /// before it.
    ///
    /// The base model reads the text's embedding; the residual model
    /// [fuses](Self::fuse) the base output with zeros.
    ///
    /// # Arguments
    /// - `ids` - `[B, N]`: the text's token ids.
    /// - `base_prefix`, `residual_prefix` - the voice: each model's prefix, of
    ///   one row or `B`, of one length.
    /// - `positions` - the caches' capacity: the prefix, the text and every
    ///   patch the decode will take.
    /// - `storage` - the caches' storage.
    ///
    /// # Panics
    /// If a prefix does not fit its model, or `positions` cannot hold the
    /// prefix and the text.
    pub fn prefill(
        &self,
        ids: Tensor<2, Int>,
        base_prefix: &VoxCpmKvPrefix,
        residual_prefix: &VoxCpmKvPrefix,
        positions: usize,
        storage: KVCacheStorage,
    ) -> VoxCpmBackbonePrefill {
        let [b, n] = ids.dims();
        crate::contracts::assert_shape_contract!(
            ["T"],
            &[residual_prefix.len()],
            &[("T", base_prefix.len())]
        );
        let device = ids.device();
        let dtype = self.dtype();
        let mut base = self.base_lm.decode_cache(b, positions, storage, &device);
        let mut residual = self
            .residual_lm
            .decode_cache(b, positions, storage, &device);
        base_prefix.write_to(&mut base.cache, dtype);
        residual_prefix.write_to(&mut residual.cache, dtype);

        let base_hidden = self
            .base_lm
            .forward_cached(self.embedding.forward(ids), &mut base);
        let input = self.fuse(base_hidden.clone(), base_hidden.zeros_like());
        let residual_hidden = self.residual_lm.forward_cached(input, &mut residual);
        let last = |x: &Tensor<3>| x.clone().narrow(1, n - 1, 1).squeeze_dim::<2>(1);
        VoxCpmBackbonePrefill {
            state: VoxCpmBackboneState {
                base,
                residual,
                lm_hidden: last(&base_hidden),
                residual_hidden: last(&residual_hidden),
            },
            base_hidden,
            residual_hidden,
        }
    }

    /// One patch through both models, at the caches' position: the patch's
    /// row to the models' width, the base model's step, its output quantized
    /// (the next `lm_h`), and the residual model's step over it fused with
    /// the row (the next `res_h`).
    ///
    /// # Arguments
    /// - `state` - the decode, advanced by one position.
    /// - `patch_row` - `[B, H_enc]`: the patch's local encoder row.
    ///
    /// # Returns
    /// The row as the models read it, and the base model's unquantized
    /// output.
    pub fn step(
        &self,
        state: &mut VoxCpmBackboneState,
        patch_row: Tensor<2>,
    ) -> VoxCpmBackboneStep {
        let [b] = crate::contracts::unpack_shape_contract!(
            ["B", "H_enc"],
            &patch_row.dims(),
            &["B"],
            &[("H_enc", self.encoder_width())]
        );
        crate::contracts::assert_shape_contract!(
            ["B", "D"],
            &state.lm_hidden.dims(),
            &[("B", b), ("D", self.d_model())]
        );
        let input = self.enc_to_lm_proj.forward(patch_row).unsqueeze_dim::<3>(1);
        let base_hidden = self.base_lm.forward_cached(input.clone(), &mut state.base);
        let quantized = self.fsq.forward(base_hidden.clone());
        let fused = self.fuse(quantized.clone(), input.clone());
        let residual_hidden = self.residual_lm.forward_cached(fused, &mut state.residual);
        state.lm_hidden = quantized.squeeze_dim(1);
        state.residual_hidden = residual_hidden.squeeze_dim(1);
        VoxCpmBackboneStep {
            lm_input: input.squeeze_dim(1),
            base_hidden: base_hidden.squeeze_dim(1),
        }
    }

    /// The next patch's conditioning: `lm_to_dit_proj(lm_h)` and
    /// `res_to_dit_proj(res_h)`, as two rows.
    ///
    /// # Returns
    /// `[B, MU_ROWS, H_dit]` ([`MU_ROWS`](Self::MU_ROWS)).
    pub fn mu(
        &self,
        state: &VoxCpmBackboneState,
    ) -> Tensor<3> {
        Tensor::stack(
            vec![
                self.lm_to_dit_proj.forward(state.lm_hidden.clone()),
                self.res_to_dit_proj.forward(state.residual_hidden.clone()),
            ],
            1,
        )
    }

    /// The stop logits from a base model hidden state,
    /// `stop_head(SiLU(stop_proj(lm_h)))`: logit 1 is the stop.
    ///
    /// # Arguments
    /// - `lm_hidden` - `[B, D]`.
    ///
    /// # Returns
    /// `[B, 2]`.
    pub fn stop_logits(
        &self,
        lm_hidden: Tensor<2>,
    ) -> Tensor<2> {
        self.stop_head
            .forward(silu(self.stop_proj.forward(lm_hidden)))
    }

    /// The models' float dtype, which the voice prefixes are cast to.
    fn dtype(&self) -> DType {
        module_float_dtype(&self.base_lm)
            .map(DType::from)
            .unwrap_or_else(|| self.stop_proj.weight.val().dtype())
    }
}

impl CanonicalKeys for VoxCpmBackbone {
    fn canonical_rekey(&self) -> Rekey {
        Rekey::keep_rest()
            .mount_canonical("base_lm.", &self.base_lm)
            .mount_canonical("residual_lm.", &self.residual_lm)
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::Distribution;
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::transformers::attention::csa::AttentionMask,
        support::testing::{
            REORDER,
            assert_meta,
            assert_tensors_close,
            guarded_performance_device,
            seeded_tensor,
        },
    };

    fn config() -> VoxCpmBackboneConfig {
        VoxCpmBackboneConfig::new(
            AttentionLmContractConfig::new(11, 16, 2, 4, 2, 8, 24).with_rms_eps(1e-5),
            3,
            4,
            2,
            12,
            10,
        )
    }

    /// Both stacks are causal and the contract's; the base turns its rotary
    /// in f32, the residual is unrotated unless asked; the config and the
    /// module answer the meta alike.
    #[test]
    #[serial]
    fn test_geometry() {
        let (device, _memory) = guarded_performance_device();
        let config = config();
        let base = config.base_stack();
        let residual = config.residual_stack();
        assert_eq!(base.layer.attn.attention().mask, AttentionMask::Causal);
        assert_eq!(residual.layer.attn.attention().mask, AttentionMask::Causal);
        assert_eq!(base.rotary.widening, Widening::F32);
        assert_eq!(residual.rotary.rotary_dim, Some(0));
        assert_eq!(residual.n_layers, 3);
        let rotated = config.clone().with_residual_rope(true).residual_stack();
        assert_eq!(rotated.rotary.rotary_dim, None);
        assert_eq!(rotated.rotary.widening, Widening::F32);

        let model = config.init(&device);
        assert_meta!([config, model] => {
            n_vocab: 11,
            d_model: 16,
            base_layers: 2,
            residual_layers: 3,
            fsq_dim: 4,
            encoder_width: 12,
            dit_width: 10,
        });
        assert!(model.stop_head.bias.is_none());
        assert_eq!(model.fsq.scale(), 2);
    }

    /// The prefix is written ahead of the text, so the text's positions come
    /// after it; a one-row prefix fills every row, and a prefill of two rows
    /// is each row's alone.
    #[test]
    #[serial]
    fn test_prefill_over_a_prefix() {
        let (device, _memory) = guarded_performance_device();
        let config = config();
        let model = config.init(&device);
        let prefix = |layers: usize, seed: u64| VoxCpmKvPrefix {
            keys: seeded_tensor(
                seed,
                [layers, 1, 2, 3, 8],
                Distribution::Normal(0.0, 1.0),
                &device,
            ),
            values: seeded_tensor(
                seed + 1,
                [layers, 1, 2, 3, 8],
                Distribution::Normal(0.0, 1.0),
                &device,
            ),
        };
        let (base, residual) = (prefix(2, 1), prefix(3, 3));
        let ids = Tensor::<2, Int>::from_ints([[1, 4, 7, 2], [3, 3, 9, 0]], &device);
        let both = model.prefill(ids.clone(), &base, &residual, 12, KVCacheStorage::Auto);
        assert_eq!(both.state.base.pos(), 7);
        assert_eq!(both.state.residual.pos(), 7);
        assert_eq!(both.base_hidden.dims(), [2, 4, 16]);
        assert_eq!(both.state.lm_hidden.dims(), [2, 16]);
        let (k, _) = both.state.base.cache.history(1);
        assert_tensors_close(
            &k.narrow(2, 0, 3).narrow(0, 1, 1),
            &base.keys.clone().narrow(0, 1, 1).squeeze_dim::<4>(0),
            REORDER,
        );
        for row in 0..2 {
            let one = model.prefill(
                ids.clone().narrow(0, row, 1),
                &base,
                &residual,
                12,
                KVCacheStorage::Auto,
            );
            assert_tensors_close(
                &one.residual_hidden,
                &both.residual_hidden.clone().narrow(0, row, 1),
                REORDER,
            );
        }
    }
}
