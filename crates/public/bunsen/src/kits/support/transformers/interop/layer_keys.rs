//! The layer key sets and state-dict stems `transformers` models share.

use crate::{
    blocks::transformers::{
        decoders::causal::{
            CausalDecoderBlock,
            DecoderLayerKeys,
        },
        moe::sparse::SparseMoe,
    },
    burner::module::Rekey,
};

/// Llama's line (Qwen3, Mistral, Gemma): `self_attn` with `{q,k,v,o}_proj`,
/// under the layer's names for its two norms, the attention's and the
/// feed-forward's (`input_layernorm` and `post_attention_layernorm` in
/// Llama's own; `self_attn_layer_norm` and `final_layer_norm` in Voxtral's
/// audio tower).
pub fn llama_layer_keys(
    attn_norm: impl Into<String>,
    mlp_norm: impl Into<String>,
) -> DecoderLayerKeys {
    DecoderLayerKeys {
        attn_norm: attn_norm.into(),
        mlp_norm: mlp_norm.into(),
        post_norms: None,
        attn: "self_attn".to_string(),
        attn_projs: ["q_proj", "k_proj", "v_proj", "o_proj"].map(String::from),
    }
}

/// The Llama line's decoder layer names onto a [`CausalDecoderBlock`]'s,
/// relative to it: `input_layernorm` the attention's norm,
/// `post_attention_layernorm` the feed-forward's, `self_attn`'s
/// `{q,k,v,o}_proj` the attention's projections and its `{q,k}_norm` its
/// QK-norms ([`llama_layer_keys`]), and the `SwiGLU`'s projections as they
/// are; a sparse `mlp` by [`SparseMoe::expert_rekey`] (its router `gate`, its
/// experts stored one tensor per expert and stacked at load), which passes a
/// dense layer's names through.
///
/// One value serves Llama, Qwen3 and Qwen3-MoE, `OLMoE`, and the text layers
/// of the kits that mount a Qwen3 text model (Qwen3-ASR, Qwen3-TTS, Voxtral's).
pub fn llama_layer_rekey() -> Rekey {
    CausalDecoderBlock::layer_rekey(&llama_layer_keys(
        "input_layernorm",
        "post_attention_layernorm",
    ))
    .mount("mlp.", "mlp.", SparseMoe::expert_rekey())
}

/// A `transformers` text model's names onto an
/// [`LmDecoderModel`](crate::blocks::transformers::models::language_decoder::LmDecoderModel)'s,
/// relative to the text model (`model.` in a causal LM's state dict): each of
/// `layers.{i}` by `layer` onto `stack.layers.{i}`, the embedding
/// (`embed_tokens`, the model's `embedding`), and the final norm (`norm`,
/// `stack.norm`); anything else as it is.
///
/// A kit whose text model sits under its own prefix mounts this there; a
/// kit with more parts in the stem (an embedding norm, say) adds its rules
/// after.
pub fn text_stem_rekey(layer: Rekey) -> Rekey {
    Rekey::keep_rest()
        .mount_indexed("layers.", "stack.layers.", layer)
        .rename("embed_tokens.", "embedding.")
        .rename("norm.", "stack.norm.")
}

/// A `transformers` `*ForCausalLM`'s state-dict names onto an
/// [`LmDecoderModel`](crate::blocks::transformers::models::language_decoder::LmDecoderModel)'s
/// module paths: under `model.`, the text model by
/// [`text_stem_rekey`] with its layers by `layer`; and `lm_head.weight`, the
/// head's projection. Anything else is dropped.
///
/// A tied model has no `lm_head` to load: a checkpoint's `lm_head.weight` is
/// then unused, as `transformers` ties over it under `tie_word_embeddings`.
///
/// Normalization parameters keep their `weight` spelling, which
/// [`Rekey::load`] resolves to `gamma`.
pub fn causal_lm_rekey(layer: Rekey) -> Rekey {
    Rekey::drop_rest()
        .mount("model.", "", text_stem_rekey(layer))
        .exact("lm_head.weight", "head.proj.weight")
}

/// `transformers`' Whisper encoder layer names (Whisper's own, and
/// Qwen3-ASR's audio tower's) onto a [`CausalDecoderBlock`]'s, relative to
/// it: `self_attn`'s `{q,k,v,out}_proj` the attention's `c_{q,k,v,proj}`,
/// and the norms and the MLP as [`whisper_layer_rest_rekey`] has them.
pub fn whisper_encoder_layer_rekey() -> Rekey {
    Rekey::keep_rest()
        .rename("self_attn.q_proj.", "attn.c_q.")
        .rename("self_attn.k_proj.", "attn.c_k.")
        .rename("self_attn.v_proj.", "attn.c_v.")
        .rename("self_attn.out_proj.", "attn.c_proj.")
        .mount("", "", whisper_layer_rest_rekey())
}

/// The names a Whisper encoder and decoder layer share, but the
/// attention's projections: `self_attn_layer_norm` and `final_layer_norm`
/// the norms, `fc{1,2}` the MLP; everything else as it is.
pub fn whisper_layer_rest_rekey() -> Rekey {
    Rekey::keep_rest()
        .rename("self_attn_layer_norm.", "attn_norm.")
        .rename("final_layer_norm.", "mlp_norm.")
        .rename("fc1.", "mlp.linear1.")
        .rename("fc2.", "mlp.linear2.")
}

/// `transformers`' Whisper decoder layer names onto a cross-attention
/// decoder block's, relative to it: `self_attn`'s and `encoder_attn`'s
/// `{q,k,v,out}_proj` the self- and cross-attention's
/// `{query,key,value,output}`, `encoder_attn_layer_norm` the
/// cross-attention's norm; the rest as [`whisper_layer_rest_rekey`] has
/// them.
pub fn whisper_decoder_layer_rekey() -> Rekey {
    Rekey::keep_rest()
        .rename("encoder_attn.q_proj.", "cross_attn.query.")
        .rename("encoder_attn.k_proj.", "cross_attn.key.")
        .rename("encoder_attn.v_proj.", "cross_attn.value.")
        .rename("encoder_attn.out_proj.", "cross_attn.output.")
        .rename("encoder_attn_layer_norm.", "cross_attn_norm.")
        .rename("self_attn.q_proj.", "attn.query.")
        .rename("self_attn.k_proj.", "attn.key.")
        .rename("self_attn.v_proj.", "attn.value.")
        .rename("self_attn.out_proj.", "attn.output.")
        .mount("", "", whisper_layer_rest_rekey())
}
