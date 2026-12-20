//! Talking-heads attention: the heads' scores mixed across heads before the
//! softmax, and their weights after it.
//!
//! [`TalkingHeads`] is the two mixes, each a learnt `heads x heads` linear
//! map (with a bias) over the head axis, which a
//! [`CausalSelfAttention`](super::csa::CausalSelfAttention) applies around its
//! softmax ([`talking_heads`](super::csa::CausalSelfAttentionConfig::talking_heads)).
//!
//! ## Discussion
//!
//! This is `CaiT`'s `TalkingHeadAttn` (*Talking-Heads Attention*,
//! [Shazeer et al. 2020][ref:shazeer2020talking]): its
//! `proj_l` mixes the scaled scores, `proj_w` the softmax's weights.
//!
//! [ref:shazeer2020talking]: https://arxiv.org/abs/2003.02436

use burn::{
    module::Module,
    nn::{
        Linear,
        LinearConfig,
    },
    prelude::Tensor,
    tensor::{
        Device,
        activation::softmax,
    },
};

use crate::contracts::unpack_shape_contract;

/// The head mixes of talking-heads attention; built by [`TalkingHeads::init`].
///
/// ## Discussion
///
/// The fields keep timm's names, `proj_l` and `proj_w`.
#[derive(Module, Debug)]
pub struct TalkingHeads {
    /// The mix of the scaled scores, before the softmax.
    pub proj_l: Linear,

    /// The mix of the softmax's weights.
    pub proj_w: Linear,
}

impl TalkingHeads {
    /// The mixes of `heads` heads.
    pub fn init(
        heads: usize,
        device: &Device,
    ) -> Self {
        Self {
            proj_l: LinearConfig::new(heads, heads).init(device),
            proj_w: LinearConfig::new(heads, heads).init(device),
        }
    }

    /// `linear` over the head axis of `[B, H, T_q, T_k]` scores.
    fn mix(
        linear: &Linear,
        scores: Tensor<4>,
    ) -> Tensor<4> {
        linear
            .forward(scores.permute([0, 2, 3, 1]))
            .permute([0, 3, 1, 2])
    }

    /// The attention weights: `proj_w(softmax(proj_l(q kᵀ · scale)))`, every
    /// query over every key.
    ///
    /// # Arguments
    /// - `q`: `[B, H, T_q, D]`.
    /// - `k`: `[B, H, T_k, D]`.
    /// - `scale`: the scores' scale.
    ///
    /// # Returns
    /// - `[B, H, T_q, T_k]`.
    pub fn weights(
        &self,
        q: Tensor<4>,
        k: Tensor<4>,
        scale: f64,
    ) -> Tensor<4> {
        let [b, h, d] = unpack_shape_contract!(
            ["B", "H", "T_q", "D"],
            &q.dims(),
            &["B", "H", "D"],
            &[("H", self.proj_l.weight.dims()[0])]
        );
        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            ["B", "H", "T_k", "D"],
            &k.dims(),
            &[("B", b), ("H", h), ("D", d)]
        );
        #[cfg(not(any(debug_assertions, test)))]
        let _ = (b, h, d);
        let scores = (q * scale).matmul(k.swap_dims(2, 3));
        let weights = softmax(Self::mix(&self.proj_l, scores), 3);
        Self::mix(&self.proj_w, weights)
    }

    /// The attention: [`weights`](Self::weights) applied to `v`,
    /// `[B, H, T_k, D]`.
    ///
    /// # Returns
    /// - `[B, H, T_q, D]`.
    pub fn attend(
        &self,
        q: Tensor<4>,
        k: Tensor<4>,
        v: Tensor<4>,
        scale: f64,
    ) -> Tensor<4> {
        self.weights(q, k, scale).matmul(v)
    }
}

// The tests read seeded timm fixtures, which need `store`.
#[cfg(all(test, feature = "store"))]
mod timm_tests {
    use burn::tensor::s;

    use super::*;
    use crate::{
        blocks::transformers::{
            attention::csa::{
                AttentionMask,
                CausalSelfAttentionConfig,
            },
            embedding::{
                RotaryEmbedding,
                RotaryEmbeddingConfig,
            },
        },
        burner::module::ModuleInit,
        support::testing::{
            ToyFixture,
            assert_io_close,
            cpu_device,
            testdata,
            torch_linear,
        },
    };

    /// `CaiT`'s attention is timm's `TalkingHeadAttn`: the fused `qkv` split,
    /// the two head mixes.
    #[test]
    fn test_talking_heads_attention_is_timms() {
        let device = cpu_device();
        let fixture = ToyFixture::load_io(testdata!("cait/talking_heads.safetensors"), &device);
        let config = CausalSelfAttentionConfig::new(4, 4, 16)
            .with_norm(None)
            .with_qkv_bias(true)
            .with_output_bias(true)
            .with_mask(AttentionMask::Bidirectional)
            .with_talking_heads(true);
        let mut attn = config.try_init(0, &device).unwrap();
        let t2 = |k: &str| fixture.io::<2>(&format!("attn.{k}"));
        let t1 = |k: &str| fixture.io::<1>(&format!("attn.{k}"));
        let (qkv, qkv_bias) = (t2("qkv.weight"), t1("qkv.bias"));
        let rows = |i: usize| qkv.clone().slice(s![i * 16..(i + 1) * 16, ..]);
        let bias = |i: usize| Some(qkv_bias.clone().slice(s![i * 16..(i + 1) * 16]));
        attn.c_q = torch_linear(rows(0), bias(0));
        attn.c_k = torch_linear(rows(1), bias(1));
        attn.c_v = torch_linear(rows(2), bias(2));
        attn.c_proj = torch_linear(t2("proj.weight"), Some(t1("proj.bias")));
        attn.talking_heads = Some(TalkingHeads {
            proj_l: torch_linear(t2("proj_l.weight"), Some(t1("proj_l.bias"))),
            proj_w: torch_linear(t2("proj_w.weight"), Some(t1("proj_w.bias"))),
        });
        let x: Tensor<3> = fixture.io("x");
        let r_emb: RotaryEmbedding = RotaryEmbeddingConfig::new(x.dims()[1], 4)
            .with_rotary_dim(Some(0))
            .init(&device);
        let y = attn.forward(x, &r_emb, &mut None);
        assert_io_close("talking heads", y, fixture.io::<3>("y"));
    }
}
