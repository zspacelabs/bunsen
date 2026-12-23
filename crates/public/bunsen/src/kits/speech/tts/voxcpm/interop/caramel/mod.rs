//! # `caramel`: Caramel-2's release, as caramel.py reads it
//!
//! Caramel-2 ships its acoustic model as one `model.safetensors`, under
//! `VoxCPM`'s own names: each stack's layers in the Llama line's names
//! (`self_attn.{q,k,v,o}_proj`, `mlp.{gate,up,down}_proj`, the two layer
//! norms), the local encoder under `feat_encoder.` and the local diffusion
//! transformer under `feat_decoder.estimator.`.
//!
//! - **Names:** [`caramel_stack_rekey`] (a stack's layers and final norm),
//!   [`caramel_local_encoder_rekey`] (below [`CARAMEL_LOCAL_ENCODER_PREFIX`],
//!   its learned token stored `[1, 1, 1, H]`), [`caramel_local_dit_rekey`]
//!   (below [`CARAMEL_LOCAL_DIT_PREFIX`]). Each maps onto its block's canonical
//!   names ([`CanonicalKeys`](crate::burner::module::CanonicalKeys)).

mod local;

pub use local::*;
