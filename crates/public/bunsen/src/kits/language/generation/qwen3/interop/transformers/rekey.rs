//! The state-dict names.

use crate::{
    burner::module::Rekey,
    kits::support::transformers::interop::{
        causal_lm_rekey,
        llama_layer_rekey,
    },
};

/// `transformers`' `Qwen3ForCausalLM` and `Qwen3MoeForCausalLM` state-dict
/// names onto the module paths of a
/// [`LmDecoderModel`](crate::blocks::transformers::models::language_decoder::LmDecoderModel):
/// [`causal_lm_rekey`] over the Llama line's layers ([`llama_layer_rekey`]:
/// the attention's QK-norms, and a Qwen3-MoE's sparse `mlp`). Llama's and
/// `OLMoE`'s rekeys are the same value.
///
/// A tied model's `lm_head.weight` (`Qwen3-0.6B` carries a copy of the
/// embedding there) is unused, as `transformers` ties over it.
pub fn qwen3_rekey() -> Rekey {
    causal_lm_rekey(llama_layer_rekey())
}
