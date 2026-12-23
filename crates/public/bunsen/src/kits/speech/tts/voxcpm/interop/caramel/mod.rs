//! # `caramel`: Caramel-2's release, as caramel.py reads it
//!
//! Caramel-2 ships a `config.json` in its own schema (not `VoxCPM`'s), its
//! acoustic model as one `model.safetensors`, its vocoder as
//! `vocoder.safetensors` and its stock voices as `voices.safetensors`. The
//! model is under `VoxCPM`'s own names: each stack's layers in the Llama
//! line's names (`self_attn.{q,k,v,o}_proj`, `mlp.{gate,up,down}_proj`, the
//! two layer norms); the language models under `base_lm.` and
//! `residual_lm.`, the local encoder under `feat_encoder.` and the local
//! diffusion transformer under `feat_decoder.estimator.`. The vocoder is
//! under caramel.py's short names (`in0`, `b{i}.r{j}.w1`, `out.a`) in MLX's
//! layouts.
//!
//! - **Mirror:** [`CaramelConfigMirror`] (its sections
//!   [`CaramelBackboneMirror`] and [`CaramelLocalStackMirror`]), lowered to the
//!   model's config ([`model_config`](CaramelConfigMirror::model_config)) and
//!   the vocoder's ([`vocoder_config`](CaramelConfigMirror::vocoder_config), at
//!   a width the vocoder file gives).
//! - **Names:** [`caramel_model_rekey`], the whole model file, assembled from
//!   [`caramel_stack_rekey`] (a stack's layers and final norm),
//!   [`caramel_backbone_rekey`] (the language models and their joins, at the
//!   file's root), [`caramel_local_encoder_rekey`] (below
//!   [`CARAMEL_LOCAL_ENCODER_PREFIX`], its learned token stored `[1, 1, 1, H]`)
//!   and [`caramel_local_dit_rekey`] (below [`CARAMEL_LOCAL_DIT_PREFIX`]); each
//!   maps onto its block's canonical names
//!   ([`CanonicalKeys`](crate::burner::module::CanonicalKeys)).
//!   [`caramel_vocoder_rekey`], the vocoder file onto a
//!   [`DacDecoder`](crate::blocks::signals::DacDecoder)'s record paths, its MLX
//!   layouts changed as they load.
//! - **Loading** (feature `store`): `load_caramel_model_tensors` and
//!   `load_caramel_vocoder_tensors`, each refusing a file not consumed whole;
//!   `check_caramel_model_tensors` and `check_caramel_vocoder_tensors`, the
//!   same held to a model from a file's header alone; `caramel_vocoder_config`;
//!   `read_caramel_voices`, each voice a
//!   [`VoxCpmVoice`](crate::kits::speech::tts::voxcpm::VoxCpmVoice).

mod backbone;
mod config;
mod local;
mod model;
mod vocoder;
#[cfg(feature = "store")]
mod voices;
#[cfg(feature = "store")]
mod weights;

pub use backbone::*;
pub use config::*;
pub use local::*;
pub use model::*;
pub use vocoder::*;
#[cfg(feature = "store")]
pub use voices::*;
#[cfg(feature = "store")]
pub use weights::*;
