//! The state-dict names.

use crate::{
    blocks::transformers::{
        decoders::causal::CausalDecoderBlock,
        moe::sparse::SparseMoe,
    },
    burner::module::Rekey,
    kits::support::transformers::interop::llama_layer_keys,
};

/// `transformers`' Olmicro gated `DeltaNet` names onto a
/// [`GatedDeltaNet`](crate::blocks::transformers::mixers::GatedDeltaNet)'s,
/// relative to it: the separate `q_proj`, `k_proj` and `v_proj` joined into
/// `in_proj_qkv`, and their three convolutions into `conv1d`, in that order
/// ([`Rekey::join`]); `g_proj` (the output gate), `a_proj` and `b_proj` the
/// `in_proj_z`, `in_proj_a` and `in_proj_b`; `o_proj` the `out_proj`;
/// `o_norm`, the gated norm's norm; `A_log`, `a_log`; `dt_bias` as it is.
pub fn olmicro_delta_net_rekey() -> Rekey {
    Rekey::keep_rest()
        .join(
            "in_proj_qkv.weight",
            &["q_proj.weight", "k_proj.weight", "v_proj.weight"],
        )
        .join(
            "conv1d.weight",
            &["q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight"],
        )
        .rename("g_proj.", "in_proj_z.")
        .rename("a_proj.", "in_proj_a.")
        .rename("b_proj.", "in_proj_b.")
        .rename("o_proj.", "out_proj.")
        .rename("o_norm.", "norm.norm.")
        .rename("A_log", "a_log")
}

/// `transformers`' Olmicro decoder layer names onto a [`CausalDecoderBlock`]'s,
/// relative to it: peri-norm, Llama's names for the attention and the
/// sublayers' input norms (`input_layernorm`, `ffn_layernorm`) beside their
/// output norms (`post_attention_layernorm`, `post_feedforward_layernorm`),
/// as [`CausalDecoderBlock::layer_rekey`] maps them; a full layer's
/// `attn_gate`, the attention's `c_gate`; a linear layer's `linear_attn` by
/// [`olmicro_delta_net_rekey`]; the `SwiGLU`'s projections as they are.
pub fn olmicro_layer_rekey() -> Rekey {
    Rekey::keep_rest()
        .rename("self_attn.attn_gate.", "attn.c_gate.")
        .mount("linear_attn.", "attn.", olmicro_delta_net_rekey())
        .mount(
            "",
            "",
            CausalDecoderBlock::layer_rekey(
                &llama_layer_keys("input_layernorm", "ffn_layernorm")
                    .with_post_norms("post_attention_layernorm", "post_feedforward_layernorm"),
            ),
        )
}

/// `transformers`' Olmicro state-dict names onto the module paths of a
/// [`LmDecoderModel`](crate::blocks::transformers::models::language_decoder::LmDecoderModel):
/// under `model.`, the layers by [`olmicro_layer_rekey`], the embedding's
/// table (`embed_tokens`) and its norm (`embed_norm`), and the final norm;
/// `lm_head.weight`, the head's projection. Anything else is dropped.
pub fn olmicro_rekey() -> Rekey {
    let text = Rekey::keep_rest()
        .mount_indexed("layers.", "stack.layers.", olmicro_layer_rekey())
        .rename("embed_tokens.", "embedding.")
        .rename("embed_norm.", "embedding.norm.")
        .rename("norm.", "stack.norm.");
    Rekey::drop_rest()
        .mount("model.", "", text)
        .exact("lm_head.weight", "head.proj.weight")
}

/// `transformers`' `OLMoE` decoder layer names onto a [`CausalDecoderBlock`]'s,
/// relative to it: pre-norm, Llama's names for the attention and the
/// sublayers' norms (`input_layernorm`, `post_attention_layernorm`), the
/// attention's `{q,k}_norm` its QK-norms (each a projection's width); the
/// sparse `mlp` by [`SparseMoe::expert_rekey`] (its router `gate`, its
/// experts stored one tensor per expert and stacked at load).
pub fn olmoe_layer_rekey() -> Rekey {
    CausalDecoderBlock::layer_rekey(&llama_layer_keys(
        "input_layernorm",
        "post_attention_layernorm",
    ))
    .mount("mlp.", "mlp.", SparseMoe::expert_rekey())
}

/// `transformers`' `OlmoeForCausalLM` state-dict names onto the module
/// paths of a
/// [`LmDecoderModel`](crate::blocks::transformers::models::language_decoder::LmDecoderModel):
/// under `model.`, the layers by [`olmoe_layer_rekey`], the embedding's
/// table (`embed_tokens`) and the final norm; `lm_head.weight`, the head's
/// projection. Anything else is dropped.
///
/// A tied model has no `lm_head` to load: a checkpoint's `lm_head.weight`
/// is then unused, as `transformers` ties over it under
/// `tie_word_embeddings`.
pub fn olmoe_rekey() -> Rekey {
    let text = Rekey::keep_rest()
        .mount_indexed("layers.", "stack.layers.", olmoe_layer_rekey())
        .rename("embed_tokens.", "embedding.")
        .rename("norm.", "stack.norm.");
    Rekey::drop_rest()
        .mount("model.", "", text)
        .exact("lm_head.weight", "head.proj.weight")
}
