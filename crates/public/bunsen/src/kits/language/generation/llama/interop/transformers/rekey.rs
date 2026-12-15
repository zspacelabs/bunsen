//! The state-dict names.

use crate::{
    burner::module::Rekey,
    kits::support::transformers::interop::{
        causal_lm_rekey,
        llama_layer_rekey,
    },
};

/// `transformers`' `LlamaForCausalLM` state-dict names onto the module paths
/// of a
/// [`LmDecoderModel`](crate::blocks::transformers::models::language_decoder::LmDecoderModel):
/// [`causal_lm_rekey`] over the Llama line's layers ([`llama_layer_rekey`]),
/// whose sparse `mlp` mount a dense Llama's names pass through. Qwen3's and
/// `OLMoE`'s rekeys are the same value.
pub fn llama_rekey() -> Rekey {
    causal_lm_rekey(llama_layer_rekey())
}
