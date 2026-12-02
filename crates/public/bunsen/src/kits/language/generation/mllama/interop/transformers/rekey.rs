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

/// `transformers`' `MllamaVisionModel` names onto an
/// [`MllamaVisionModel`](crate::kits::language::generation::mllama::blocks::MllamaVisionModel)'s,
/// relative to it: the local (`transformer`) and global
/// (`global_transformer`) layers by [`mllama_vision_layer_rekey`]; the
/// embeddings, the norms and the patch projection as they are, which the
/// model names as `transformers` does.
///
/// Normalization parameters keep their `weight` / `bias` spellings, which
/// [`Rekey::load`] resolves to `gamma` / `beta`.
pub fn mllama_vision_rekey() -> Rekey {
    Rekey::keep_rest()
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
