//! An encoder-decoder's decoder layer: self-attention, cross-attention over
//! the encoder output, and an MLP.

use burn::{
    Tensor,
    config::Config,
    module::Module,
    nn::attention::{
        MultiHeadAttention,
        MultiHeadAttentionConfig,
    },
    prelude::Bool,
    tensor::Device,
};

use crate::{
    blocks::{
        activation::BunsenActivationConfig,
        mlp::{
            BunsenMlp,
            BunsenMlpConfig,
        },
        norm::{
            BunsenLayerNormConfig,
            BunsenNormalizationConfig,
        },
        transformers::sublayer::{
            ResidualSublayer,
            ResidualSublayerConfig,
        },
    },
    burner::module::{
        CanonicalKeys,
        ModuleInit,
        Rekey,
    },
    errors::BunsenResult,
    ops::transformers::attention::{
        KVCache,
        cross_attn,
        cross_attn_w_kv_cache,
        project_kv,
        self_attn,
        self_attn_w_kv_cache,
    },
};

/// Common meta for [`CrossDecoderBlock`] and
/// [`CrossDecoderBlockConfig`].
pub trait CrossDecoderBlockMeta {
    /// Returns the embedding dimensionality.
    fn d_model(&self) -> usize;

    /// Returns the number of heads.
    fn n_heads(&self) -> usize;

    /// Returns the dropout.
    fn dropout(&self) -> f64;
}

/// Config for [`CrossDecoderBlock`].
#[derive(Config, Debug)]
pub struct CrossDecoderBlockConfig {
    /// Returns the embedding dimensionality.
    pub d_model: usize,

    /// Head width.
    #[config(default = 64)]
    pub d_head: usize,

    /// Dropout.
    #[config(default = 0.0)]
    pub dropout: f64,

    /// The normalization before each sublayer, sized to `d_model` whatever
    /// feature count it names: a `LayerNorm` by default.
    #[config(default = "BunsenNormalizationConfig::Layer(BunsenLayerNormConfig::new(0))")]
    pub norm: BunsenNormalizationConfig,
}

impl CrossDecoderBlockMeta for CrossDecoderBlockConfig {
    fn d_model(&self) -> usize {
        self.d_model
    }

    fn n_heads(&self) -> usize {
        self.d_model / self.d_head
    }

    fn dropout(&self) -> f64 {
        self.dropout
    }
}

impl ModuleInit<CrossDecoderBlock> for CrossDecoderBlockConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<CrossDecoderBlock> {
        // Whisper's attention has no key bias; nor, by default, does this.
        let mha_cfg = MultiHeadAttentionConfig::new(self.d_model, self.n_heads())
            .with_dropout(self.dropout)
            .with_key_bias(false);
        let sublayer = ResidualSublayerConfig::pre_norm(Some(self.norm.clone()));

        let attn = mha_cfg.init(device);
        let cross_attn = mha_cfg.init(device);

        // Whisper's MLP projections carry a bias, and it runs
        // `Linear -> GELU -> Linear`; the default activation is ReLU.
        let mlp: BunsenMlp = BunsenMlpConfig::expansion(self.d_model, 4)
            .with_act(BunsenActivationConfig::Gelu)
            .with_bias(true)
            .try_init(device)?;

        Ok(CrossDecoderBlock {
            attn: sublayer.try_init(attn, self.d_model, device)?,
            cross_attn: sublayer.try_init(cross_attn, self.d_model, device)?,
            mlp: sublayer.try_init(mlp, self.d_model, device)?,
        })
    }
}

/// An encoder-decoder's decoder layer: pre-norm masked self-attention,
/// pre-norm cross-attention over the encoder output, and a pre-norm MLP, each
/// wrapped in a residual connection.
///
/// The attention is burn's
/// [`MultiHeadAttention`] (without a key bias), and the norms are any
/// [`BunsenNormalization`](crate::blocks::norm::BunsenNormalization),
/// `LayerNorm`s by default: what the ported checkpoints hold. The fields are
/// named by role: `attn_norm`, `attn`, `cross_attn_norm`, `cross_attn`, and the
/// MLP sublayer, `mlp` (its norm `mlp.pre`, the MLP `mlp.branch`).
///
/// [`forward`](Self::forward) runs a whole sequence, and returns its
/// cross-attention weights too ([`CrossDecoderRecord`]), which alignment needs;
/// [`forward_w_kv_cache`](Self::forward_w_kv_cache) runs a decode's new tokens
/// against its [`KVCache`].
///
/// Built by [`CrossDecoderBlockConfig`].
///
/// ## Discussion
///
/// Whisper's text decoder is a stack of these, its norms `LayerNorm`s.
#[derive(Module, Debug)]
pub struct CrossDecoderBlock {
    /// The self-attention sublayer: its norm (`pre`) and the attention
    /// (`branch`).
    pub attn: ResidualSublayer<MultiHeadAttention>,

    /// The cross-attention sublayer: its norm (`pre`) and the attention
    /// (`branch`).
    pub cross_attn: ResidualSublayer<MultiHeadAttention>,

    /// The MLP sublayer: its norm (`pre`) and the MLP (`branch`).
    pub mlp: ResidualSublayer<BunsenMlp>,
}

impl CrossDecoderBlockMeta for CrossDecoderBlock {
    fn d_model(&self) -> usize {
        self.attn.branch.d_model
    }

    fn n_heads(&self) -> usize {
        self.attn.branch.n_heads
    }

    fn dropout(&self) -> f64 {
        self.attn.branch.dropout.prob
    }
}

/// What [`CrossDecoderBlock::forward`] returns: its output, and its
/// cross-attention weights.
#[derive(Debug, Clone)]
pub struct CrossDecoderRecord {
    /// Block Output: `[batch, seq_len, d_model]`.
    pub output: Tensor<3>,

    /// Cross-Attention Weights: `[batch, n_heads, seq_len, seq_len]`.
    pub ca_weights: Tensor<4>,
}

impl CrossDecoderRecord {
    /// Returns the batch size.
    pub fn batch_size(&self) -> usize {
        self.output.shape()[0]
    }

    /// Returns the embedding size.
    pub fn d_model(&self) -> usize {
        self.output.shape()[2]
    }

    /// Returns the sequence length.
    pub fn seq_len(&self) -> usize {
        self.output.shape()[1]
    }
}

impl CrossDecoderBlock {
    /// Forward pass over a whole sequence.
    ///
    /// # Arguments
    /// * `x` : `[batch, seq_len, d_model]` input.
    /// * `xa` : `[batch, seq_len, d_model]` cross-attention input.
    /// * `mask` : `[batch, seq_len, seq_len]` attention mask.
    ///
    /// # Returns
    /// `CrossDecoderRecord` - forward record.
    /// * `fr.output` : `[batch, seq_len, d_model]`.
    /// * `fr.ca_weights` : `[batch, n_heads, seq_len, seq_len]`.
    pub fn forward(
        &self,
        x: Tensor<3>,
        xa: Tensor<3>,
        mask: Option<Tensor<3, Bool>>,
    ) -> CrossDecoderRecord {
        #[cfg(any(debug_assertions, test))]
        let [batch, seq, frames] = {
            let d_model = self.attn.branch.d_model;
            let [batch, seq] = crate::contracts::unpack_shape_contract!(
                ["batch", "seq", "d_model"],
                &x.dims(),
                &["batch", "seq"],
                &[("d_model", d_model)]
            );
            let [frames] = crate::contracts::unpack_shape_contract!(
                ["batch", "frames", "d_model"],
                &xa.dims(),
                &["frames"],
                &[("batch", batch), ("d_model", d_model)]
            );
            [batch, seq, frames]
        };
        let x = self
            .attn
            .residual_update_with(x, |attn, z| self_attn(attn, z, mask).context);

        let (x, ca_weights) = self
            .cross_attn
            .residual_update_with(x, |attn, z| cross_attn(attn, z, xa));

        let x = self.mlp.residual_update_with(x, |mlp, z| mlp.forward(z));

        #[cfg(any(debug_assertions, test))]
        {
            crate::contracts::assert_shape_contract_periodically!(
                ["batch", "seq", "d_model"],
                &x.dims(),
                &[
                    ("batch", batch),
                    ("seq", seq),
                    ("d_model", self.attn.branch.d_model)
                ]
            );
            crate::contracts::assert_shape_contract_periodically!(
                ["batch", "heads", "seq", "frames"],
                &ca_weights.dims(),
                &[
                    ("batch", batch),
                    ("heads", self.cross_attn.branch.n_heads),
                    ("seq", seq),
                    ("frames", frames)
                ]
            );
        }
        CrossDecoderRecord {
            output: x,
            ca_weights,
        }
    }

    /// Forward pass against a decode's [`KVCache`].
    ///
    /// Unlike [`forward`](Self::forward), `x` is only the **new** token(s):
    /// the cache holds the projected keys and values for everything before,
    /// so this projects and scores only what is new.
    ///
    /// Cross-attention does no work beyond the query: its keys and values
    /// are projected once per decode from the encoder output
    /// ([`cross_kv`](Self::cross_kv), set in the cache), which over 1500
    /// encoder frames is the bulk of what caching saves. When the cache's
    /// [`group`](KVCache::group) is above one, `group` rows of `x` share each
    /// encoder row (`row = encoder_row * group + member`): a beam search's
    /// beams attend to their audio's one projection rather than a copy each.
    ///
    /// # Arguments
    /// * `x` : `[batch, seq_new, d_model]`, the new step(s) only.
    /// * `mask` : optional `[batch, seq_new, seq_past + seq_new]`. A single new
    ///   token needs none: it may attend to all of its history.
    /// * `cache`, `layer` : the decode's cache, and this block's layer in it.
    ///
    /// # Returns
    /// `[batch, seq_new, d_model]`.
    pub fn forward_w_kv_cache(
        &self,
        x: Tensor<3>,
        mask: Option<Tensor<3, Bool>>,
        cache: &mut KVCache,
        layer: usize,
    ) -> Tensor<3> {
        #[cfg(any(debug_assertions, test))]
        let [batch, seq_new] = crate::contracts::unpack_shape_contract!(
            ["batch", "seq_new", "d_model"],
            &x.dims(),
            &["batch", "seq_new"],
            &[("d_model", self.attn.branch.d_model)]
        );
        let x = self.attn.residual_update_with(x, |attn, z| {
            self_attn_w_kv_cache(attn, z, mask, cache, layer)
        });
        let x = self
            .cross_attn
            .residual_update_with(x, |attn, z| cross_attn_w_kv_cache(attn, z, cache, layer));

        let y = self.mlp.residual_update_with(x, |mlp, z| mlp.forward(z));
        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            ["batch", "seq_new", "d_model"],
            &y.dims(),
            &[
                ("batch", batch),
                ("seq_new", seq_new),
                ("d_model", self.attn.branch.d_model)
            ]
        );
        y
    }

    /// Projects the encoder output into this block's cross-attention keys and
    /// values, for the decode's cache
    /// ([`set_cross_kv`](KVCache::set_cross_kv)).
    ///
    /// Call once per decode; the result is valid for every step against the
    /// same `xa`.
    ///
    /// # Arguments
    /// * `xa` : `[batch, cross_len, d_model]` encoder output.
    ///
    /// # Returns
    /// The `[batch, heads, cross_len, d_k]` keys and values.
    pub fn cross_kv(
        &self,
        xa: Tensor<3>,
    ) -> (Tensor<4>, Tensor<4>) {
        project_kv(&self.cross_attn.branch, xa)
    }
}

impl CanonicalKeys for CrossDecoderBlock {
    fn canonical_rekey(&self) -> Rekey {
        // Each sublayer is a `ResidualSublayer`: its norm is its `pre`, its
        // module its `branch`.
        Rekey::keep_rest()
            .rename("attn_norm.", "attn.pre.")
            .rename("attn.", "attn.branch.")
            .rename("cross_attn_norm.", "cross_attn.pre.")
            .rename("cross_attn.", "cross_attn.branch.")
            .rename("mlp_norm.", "mlp.pre.")
            .rename("mlp.", "mlp.branch.")
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::Distribution;
    use serial_test::serial;

    use super::*;
    use crate::{
        contracts::assert_shape_contract,
        ops::transformers::attention::{
            cross_attn,
            self_attn,
        },
        support::testing::{
            guarded_performance_device,
            seeded_tensor,
        },
    };

    /// The config and the block answer the meta alike, and both attentions
    /// bias every projection but the key, as Whisper's do.
    #[test]
    #[serial]
    fn test_cross_decoder_meta() {
        let (device, _memory) = guarded_performance_device();

        let d_model = 128;

        let cfg = CrossDecoderBlockConfig::new(d_model);
        // `d_model` over the default `d_head` of 64.
        let n_heads = 2;

        assert_eq!(cfg.d_model(), d_model);
        assert_eq!(cfg.n_heads(), n_heads);

        let block: CrossDecoderBlock = cfg.init(&device);

        assert_eq!(block.d_model(), d_model);
        assert_eq!(block.n_heads(), n_heads);
        // Whisper's attention has no key bias; every other projection has one.
        for attn in [&block.attn.branch, &block.cross_attn.branch] {
            assert!(attn.key.bias.is_none());
            assert!(attn.query.bias.is_some());
            assert!(attn.value.bias.is_some());
            assert!(attn.output.bias.is_some());
        }
    }

    /// The forward is pre-norm masked self-attention, then cross-attention
    /// over `xa`, then the MLP, each added to the residual stream; it returns
    /// the cross-attention weights, and both outputs have their contracted
    /// shapes.
    #[test]
    #[serial]
    fn test_cross_decoder_forward() {
        let (device, _memory) = guarded_performance_device();

        let d_model = 128;
        let block: CrossDecoderBlock = CrossDecoderBlockConfig::new(d_model).init(&device);
        let n_heads = block.n_heads();

        let batch = 2;
        let seq_len = 10;

        let x: Tensor<3> = seeded_tensor(
            101,
            [batch, seq_len, d_model],
            Distribution::Default,
            &device,
        );
        let xa: Tensor<3> = seeded_tensor(
            102,
            [batch, seq_len, d_model],
            Distribution::Default,
            &device,
        );

        let mask: Tensor<3> = seeded_tensor(
            103,
            [1, seq_len, seq_len],
            Distribution::Bernoulli(0.5),
            &device,
        );
        let mask = mask.bool();

        let result = block.forward(x.clone(), xa.clone(), mask.clone().into());

        assert_eq!(result.batch_size(), batch);
        assert_eq!(result.d_model(), d_model);
        assert_eq!(result.seq_len(), seq_len);

        let expected = {
            let pre = |s: &ResidualSublayer<MultiHeadAttention>, x: Tensor<3>| {
                s.pre.as_ref().unwrap().forward(x)
            };
            let self_out = self_attn(
                &block.attn.branch,
                pre(&block.attn, x.clone()),
                mask.clone().into(),
            );
            let x = x + self_out.context;

            let cross_out = cross_attn(
                &block.cross_attn.branch,
                pre(&block.cross_attn, x.clone()),
                xa.clone(),
            );
            let x = x + cross_out.context;

            let x = x.clone()
                + block
                    .mlp
                    .branch
                    .forward(block.mlp.pre.as_ref().unwrap().forward(x));

            CrossDecoderRecord {
                output: x,
                ca_weights: cross_out.weights,
            }
        };

        result
            .output
            .clone()
            .into_data()
            .assert_approx_eq::<f64>(&expected.output.to_data(), Default::default());
        result
            .ca_weights
            .clone()
            .into_data()
            .assert_approx_eq::<f64>(&expected.ca_weights.to_data(), Default::default());

        assert_shape_contract!(
            ["batch", "seq_len", "d_model"],
            &result.output,
            &[("batch", batch), ("seq_len", seq_len), ("d_model", d_model),],
        );

        assert_shape_contract!(
            ["batch", "n_heads", "seq_len", "seq_len"],
            &result.ca_weights,
            &[("batch", batch), ("n_heads", n_heads), ("seq_len", seq_len)],
        );
    }
}
