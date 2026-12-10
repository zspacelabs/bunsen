//! The state-dict names.

use crate::{
    blocks::transformers::decoders::causal::CausalDecoderBlock,
    burner::module::Rekey,
    kits::support::transformers::interop::llama_layer_keys,
};

/// `transformers`' `MllamaVisionEncoderLayer` names onto a
/// [`CausalDecoderBlock`]'s canonical ones, relative to it: Llama's
/// attention and norm names ([`llama_layer_keys`]), `mlp.fc{1,2}` the MLP's
/// `linear{1,2}`, and a global layer's `gate_attn` and `gate_ffn` the
/// sublayers' gates (`attn_gate`, `mlp_gate`), the checkpoint's scalars as
/// they are.
pub fn mllama_vision_layer_rekey() -> Rekey {
    Rekey::keep_rest()
        .exact("gate_attn", "attn_gate")
        .exact("gate_ffn", "mlp_gate")
        .rename("mlp.fc1.", "mlp.linear1.")
        .rename("mlp.fc2.", "mlp.linear2.")
        .mount(
            "",
            "",
            CausalDecoderBlock::layer_rekey(&llama_layer_keys(
                "input_layernorm",
                "post_attention_layernorm",
            )),
        )
}

/// A Mllama text decoder layer's names, a self-attention layer's or a
/// cross-attention layer's, onto a [`CausalDecoderBlock`]'s canonical ones,
/// relative to it: a cross-attention layer's `cross_attn`'s
/// `{q,k,v,o}_proj` the attention's `c_{q,k,v,proj}` and its `q_norm` /
/// `k_norm` as they are, its `cross_attn_attn_gate` and `cross_attn_mlp_gate`
/// the sublayers' gates (`attn_gate`, `mlp_gate`); the rest by Llama's
/// names ([`llama_layer_keys`]).
pub fn mllama_text_layer_rekey() -> Rekey {
    Rekey::keep_rest()
        .exact("cross_attn_attn_gate", "attn_gate")
        .exact("cross_attn_mlp_gate", "mlp_gate")
        .rename("cross_attn.q_proj.", "attn.c_q.")
        .rename("cross_attn.k_proj.", "attn.c_k.")
        .rename("cross_attn.v_proj.", "attn.c_v.")
        .rename("cross_attn.o_proj.", "attn.c_proj.")
        .rename("cross_attn.", "attn.")
        .mount(
            "",
            "",
            CausalDecoderBlock::layer_rekey(&llama_layer_keys(
                "input_layernorm",
                "post_attention_layernorm",
            )),
        )
}

/// The Hub's `MllamaForConditionalGeneration` names (`transformers` 4's
/// layout) onto an [`Mllama`](crate::kits::language::generation::mllama::blocks::Mllama)'s
/// canonical ones: `vision_model.*` by [`mllama_vision_rekey`];
/// `multi_modal_projector.*` as it is; under `language_model.model.`, each
/// layer by [`mllama_text_layer_rekey`], the embedding and the final norm;
/// and `language_model.lm_head.weight`, the head's projection. Anything else
/// is dropped.
pub fn mllama_rekey() -> Rekey {
    Rekey::drop_rest()
        .mount("vision_model.", "vision_model.", mllama_vision_rekey())
        .mount(
            "multi_modal_projector.",
            "multi_modal_projector.",
            Rekey::keep_rest(),
        )
        .mount(
            "language_model.model.",
            "language_model.",
            Rekey::keep_rest()
                .mount_indexed("layers.", "stack.layers.", mllama_text_layer_rekey())
                .rename("embed_tokens.", "embedding.")
                .rename("norm.", "stack.norm."),
        )
        .exact(
            "language_model.lm_head.weight",
            "language_model.head.proj.weight",
        )
}

/// `transformers`' `MllamaVisionModel` names onto an
/// [`MllamaVisionModel`](crate::kits::language::generation::mllama::blocks::MllamaVisionModel)'s,
/// relative to it: the local (`transformer`) and global
/// (`global_transformer`) layers by [`mllama_vision_layer_rekey`]; the patch
/// projection's `patch_embedding.weight` as its
/// [`PatchEmbed`](crate::blocks::images::patching::patch_embed::PatchEmbed)'s
/// `projection`; the embeddings and the norms as they are, which the model
/// names as `transformers` does.
///
/// Normalization parameters keep their `weight` / `bias` spellings, which
/// [`Rekey::load`] resolves to `gamma` / `beta`.
pub fn mllama_vision_rekey() -> Rekey {
    Rekey::keep_rest()
        .exact(
            "patch_embedding.weight",
            "patch_embedding.projection.weight",
        )
        .mount_indexed(
            "transformer.layers.",
            "transformer.layers.",
            mllama_vision_layer_rekey(),
        )
        .mount_indexed(
            "global_transformer.layers.",
            "global_transformer.layers.",
            mllama_vision_layer_rekey(),
        )
}
