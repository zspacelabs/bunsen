//! The state-dict names.

use crate::{
    blocks::transformers::decoders::causal::CausalDecoderBlock,
    burner::module::Rekey,
    kits::support::transformers::interop::llama_layer_keys,
};

/// `transformers`' `LlamaForCausalLM` state-dict names onto the module paths
/// of a [`LmDecoderModel`](crate::blocks::transformers::models::language_decoder::LmDecoderModel):
/// under `model.`, each layer's (`input_layernorm` the attention's norm,
/// `post_attention_layernorm` the feed-forward's, `self_attn`'s
/// `{q,k,v,o}_proj` the attention's projections, the `SwiGLU`'s projections
/// as they are), the embedding (`embed_tokens`, the model's `embedding`) and
/// the final norm; and `lm_head.weight`, the head's projection. Anything
/// else is dropped.
///
/// A tied model has no `lm_head` to load: a checkpoint's `lm_head.weight` is
/// then unused, as `transformers` ties over it under `tie_word_embeddings`.
///
/// Normalization parameters keep their `weight` spelling, which
/// [`Rekey::load`](crate::burner::module::Rekey::load) resolves to `gamma`.
pub fn llama_rekey() -> Rekey {
    Rekey::drop_rest()
        .mount(
            "model.",
            "",
            Rekey::keep_rest()
                .mount_indexed(
                    "layers.",
                    "stack.layers.",
                    CausalDecoderBlock::layer_rekey(&llama_layer_keys(
                        "input_layernorm",
                        "post_attention_layernorm",
                    )),
                )
                .rename("embed_tokens.", "embedding.")
                .rename("norm.", "stack.norm."),
        )
        .exact("lm_head.weight", "head.proj.weight")
}
