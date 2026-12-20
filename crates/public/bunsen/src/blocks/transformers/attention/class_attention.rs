//! Class attention: the class token's query over every token.
//!
//! [`ClassAttention`] is multi-head attention whose one query is the first
//! token's (the class token's), over every token's keys and values: it
//! updates the class token alone. A
//! [`ClassAttentionTail`](crate::blocks::transformers::models::vision_encoder::ClassAttentionTail)
//! stacks it.
//!
//! ## Discussion
//!
//! This is `CaiT`'s `ClassAttn`, which `XCiT`'s class-attention blocks use
//! too.

use burn::{
    config::Config,
    module::Module,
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

/// [`ClassAttention`]'s config: the width, the heads, the projections'
/// biases.
#[derive(Config, Debug)]
pub struct ClassAttentionConfig {
    /// The token width.
    pub d_model: usize,

    /// The attention heads; they divide `d_model`.
    pub n_heads: usize,

    /// Whether the query, key and value projections have a bias; the output
    /// projection always does.
    #[config(default = true)]
    pub qkv_bias: bool,
}

impl ModuleInit<ClassAttention> for ClassAttentionConfig {
    /// Builds the attention.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for no heads, or
    /// heads that don't divide the width.
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<ClassAttention> {
        let (d, heads) = (self.d_model, self.n_heads);
        if heads == 0 {
            return Err(ConstraintError::zero_or_empty("ClassAttentionConfig", "n_heads").into());
        }
        if !d.is_multiple_of(heads) {
            return Err(ConstraintError::new(
                "ClassAttentionConfig",
                "d_model",
                Rule::NotMultiple {
                    value: d,
                    of: alloc::format!("n_heads ({heads})"),
                },
            )
            .into());
        }
        let linear = |bias: bool| LinearConfig::new(d, d).with_bias(bias).init(device);
        Ok(ClassAttention {
            n_heads: heads,
            c_q: linear(self.qkv_bias),
            c_k: linear(self.qkv_bias),
            c_v: linear(self.qkv_bias),
            c_proj: linear(true),
        })
    }
}

/// The class token's attention over every token: its one query is the first
/// token's; its keys and values every token's.
///
/// Its projections are `c_q`, `c_k`, `c_v` and `c_proj`. Built by
/// [`ClassAttentionConfig`].
///
/// ## Discussion
///
/// This is timm's `ClassAttn`; it names the projections `q`, `k`, `v` and
/// `proj`.
#[derive(Module, Debug)]
pub struct ClassAttention {
    /// The attention heads.
    pub n_heads: usize,

    /// The query projection, of the class token.
    pub c_q: Linear,

    /// The key projection.
    pub c_k: Linear,

    /// The value projection.
    pub c_v: Linear,

    /// The output projection.
    pub c_proj: Linear,
}

impl ClassAttention {
    /// The class token's attention.
    ///
    /// # Arguments
    ///
    /// - `tokens`: `[batch, tokens, d_model]`, the class token first.
    ///
    /// # Returns
    ///
    /// `[batch, 1, d_model]`: the class token's update.
    pub fn forward(
        &self,
        tokens: Tensor<3>,
    ) -> Tensor<3> {
        let heads = self.n_heads;
        let [b, n, d] = unpack_shape_contract!(
            ["batch", "tokens", "d_model"],
            &tokens.dims(),
            &["batch", "tokens", "d_model"]
        );
        let split = |t: Tensor<3>, n: usize| t.reshape([b, n, heads, d / heads]).swap_dims(1, 2);
        let q = split(self.c_q.forward(tokens.clone().narrow(1, 0, 1)), 1);
        let k = split(self.c_k.forward(tokens.clone()), n);
        let v = split(self.c_v.forward(tokens), n);
        let y = scaled_dot_product_attention(
            q,
            k,
            v,
            None,
            None,
            None,
            ScaledDotProductAttentionOptions::new(),
        );
        self.c_proj.forward(y.swap_dims(1, 2).reshape([b, 1, d]))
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
    /// class token's update is one token wide.
    #[test]
    fn test_class_attention() {
        let device = cpu_device();
        for (config, field) in [
            (ClassAttentionConfig::new(16, 0), "n_heads"),
            (ClassAttentionConfig::new(16, 3), "d_model"),
        ] {
            ErrorMatcher::constraint()
                .message_contains(field)
                .assert_err(&config.try_init(&device));
        }
        let attn = ClassAttentionConfig::new(16, 4).init(&device);
        let tokens = Tensor::<3>::ones([2, 5, 16], &device);
        assert_eq!(attn.forward(tokens).dims(), [2, 1, 16]);
    }
}
