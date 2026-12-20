//! Cross-covariance attention: attention over channels, not tokens.
//!
//! [`CrossCovarianceAttention`] splits the queries, keys and values into
//! heads as multi-head attention does, but each head's attention map is
//! `d_head × d_head`, between its channels: the queries and keys are
//! L2-normalised over the tokens, their cross-covariance `q̂ k̂ᵀ` scaled by a
//! learnt per-head temperature and softmaxed over the key channels, and each
//! output channel is that mix of the value channels. Its cost is linear in
//! the tokens.
//!
//! ## Discussion
//!
//! This is `XCiT`'s `XCA` ([El-Nouby et al. 2021][ref:elnouby2021xcit],
//! §3.2).
//!
//! [ref:elnouby2021xcit]: https://arxiv.org/abs/2106.09681

use burn::{
    config::Config,
    linalg::{
        Norm,
        vector_normalize,
    },
    module::{
        Module,
        Param,
    },
    nn::{
        Linear,
        LinearConfig,
    },
    prelude::Tensor,
    tensor::Device,
};

use crate::{
    burner::module::ModuleInit,
    contracts::unpack_shape_contract,
    errors::{
        BunsenResult,
        ConstraintError,
        Rule,
    },
    ops::transformers::attention::{
        ScaledDotProductAttentionOptions,
        scaled_dot_product_attention,
    },
};

/// [`CrossCovarianceAttention`]'s config: the width, the heads, the
/// projections' biases.
///
/// ## Discussion
///
/// [`try_init`](ModuleInit::try_init) sets the temperatures at one, as timm
/// does.
#[derive(Config, Debug)]
pub struct CrossCovarianceAttentionConfig {
    /// The token width.
    pub d_model: usize,

    /// The attention heads; they divide `d_model`.
    pub n_heads: usize,

    /// Whether the query, key and value projections have a bias; the output
    /// projection always does.
    #[config(default = true)]
    pub qkv_bias: bool,
}

impl ModuleInit<CrossCovarianceAttention> for CrossCovarianceAttentionConfig {
    /// Builds the attention, its temperatures at one.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for no heads, or
    /// heads that don't divide the width.
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<CrossCovarianceAttention> {
        let (d, heads) = (self.d_model, self.n_heads);
        if heads == 0 {
            return Err(ConstraintError::zero_or_empty(
                "CrossCovarianceAttentionConfig",
                "n_heads",
            )
            .into());
        }
        if !d.is_multiple_of(heads) {
            return Err(ConstraintError::new(
                "CrossCovarianceAttentionConfig",
                "d_model",
                Rule::NotMultiple {
                    value: d,
                    of: alloc::format!("n_heads ({heads})"),
                },
            )
            .into());
        }
        let linear = |bias: bool| LinearConfig::new(d, d).with_bias(bias).init(device);
        Ok(CrossCovarianceAttention {
            c_q: linear(self.qkv_bias),
            c_k: linear(self.qkv_bias),
            c_v: linear(self.qkv_bias),
            c_proj: linear(true),
            temperature: Param::from_tensor(Tensor::ones([heads, 1, 1], device)),
        })
    }
}

/// Cross-covariance attention: each head's channels attend to each other,
/// over every token.
///
/// Its projections are `c_q`, `c_k`, `c_v` and `c_proj`, and its per-head
/// `temperature` is `[n_heads, 1, 1]`. Built by
/// [`CrossCovarianceAttentionConfig`].
///
/// ## Discussion
///
/// This is timm's `XCA`: `c_q`, `c_k`, `c_v` are its fused `qkv`, split, and
/// `c_proj` its `proj`; `temperature` keeps its shape.
#[derive(Module, Debug)]
pub struct CrossCovarianceAttention {
    /// The query projection.
    pub c_q: Linear,

    /// The key projection.
    pub c_k: Linear,

    /// The value projection.
    pub c_v: Linear,

    /// The output projection.
    pub c_proj: Linear,

    /// Each head's scale of its normalised cross-covariance, `[n_heads, 1,
    /// 1]`.
    pub temperature: Param<Tensor<3>>,
}

impl CrossCovarianceAttention {
    /// The attention heads.
    pub fn n_heads(&self) -> usize {
        self.temperature.dims()[0]
    }

    /// The attention over `tokens`:
    /// `softmax(τ_h · q̂ k̂ᵀ) v`, per head, over channels, `q̂` and `k̂`
    /// L2-normalised over the tokens.
    ///
    /// # Arguments
    ///
    /// - `tokens`: `[batch, tokens, d_model]`.
    ///
    /// # Returns
    ///
    /// `[batch, tokens, d_model]`.
    pub fn forward(
        &self,
        tokens: Tensor<3>,
    ) -> Tensor<3> {
        let heads = self.n_heads();
        let [b, n, d] = unpack_shape_contract!(
            ["batch", "tokens", "d_model"],
            &tokens.dims(),
            &["batch", "tokens", "d_model"]
        );
        // `[batch, heads, d_head, tokens]`: the channels are the attention's
        // positions, the tokens its features.
        let split = |t: Tensor<3>| t.reshape([b, n, heads, d / heads]).permute([0, 2, 3, 1]);
        // `PyTorch`'s `F.normalize` over the tokens: the norm clamped at
        // `1e-12`.
        let unit = |t: Tensor<4>| vector_normalize(t, Norm::L2, 3, 1e-12);
        let q =
            unit(split(self.c_q.forward(tokens.clone()))) * self.temperature.val().unsqueeze::<4>();
        let k = unit(split(self.c_k.forward(tokens.clone())));
        let v = split(self.c_v.forward(tokens));
        let y = scaled_dot_product_attention(
            q,
            k,
            v,
            None,
            None,
            None,
            ScaledDotProductAttentionOptions::new().with_scale(Some(1.0)),
        );
        self.c_proj
            .forward(y.permute([0, 3, 1, 2]).reshape([b, n, d]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        errors::testing::ErrorMatcher,
        support::testing::cpu_device,
    };

    /// No heads, or heads that don't split the width, are `Constraint`; the
    /// output is the input's shape.
    #[test]
    fn test_cross_covariance_attention() {
        let device = cpu_device();
        for (config, field) in [
            (CrossCovarianceAttentionConfig::new(16, 0), "n_heads"),
            (CrossCovarianceAttentionConfig::new(16, 3), "d_model"),
        ] {
            ErrorMatcher::constraint()
                .message_contains(field)
                .assert_err(&config.try_init(&device));
        }
        let attn = CrossCovarianceAttentionConfig::new(16, 4).init(&device);
        assert_eq!(attn.n_heads(), 4);
        let tokens = Tensor::<3>::ones([2, 5, 16], &device);
        assert_eq!(attn.forward(tokens).dims(), [2, 5, 16]);
    }

    /// The attention is timm's `XCA`, on the fixture's seeded weights.
    #[cfg(feature = "store")]
    #[test]
    fn test_cross_covariance_attention_is_timms() {
        use crate::support::testing::{
            ToyFixture,
            assert_io_close,
            testdata,
            torch_linear,
        };

        let device = cpu_device();
        let fixture = ToyFixture::load_io(testdata!("xcit/xca.safetensors"), &device);
        let mut attn = CrossCovarianceAttentionConfig::new(16, 4).init(&device);
        let (qkv_w, qkv_b) = (
            fixture.io::<2>("attn.qkv.weight"),
            fixture.io::<1>("attn.qkv.bias"),
        );
        let part = |i: usize| {
            torch_linear(
                qkv_w.clone().narrow(0, 16 * i, 16),
                Some(qkv_b.clone().narrow(0, 16 * i, 16)),
            )
        };
        (attn.c_q, attn.c_k, attn.c_v) = (part(0), part(1), part(2));
        attn.c_proj = torch_linear(
            fixture.io("attn.proj.weight"),
            Some(fixture.io("attn.proj.bias")),
        );
        attn.temperature = Param::from_tensor(fixture.io("attn.temperature"));
        assert_io_close("xca", attn.forward(fixture.io("x")), fixture.io::<3>("y"));
    }
}
