//! # Mllama in `transformers`' names
//!
//! A `MllamaForConditionalGeneration` checkpoint, as the Hub stores it
//! (`transformers` 4's layout: `vision_model.*`, `multi_modal_projector.*`,
//! `language_model.model.*`, `language_model.lm_head.weight`):
//!
//! - **Config:** [`mllama_config`] (a `config.json`, or a section of one), and
//!   [`mllama_config_from_str`] / [`mllama_config_from_path`] for a whole file;
//!   [`mllama_vision_config`] and [`mllama_text_config`], its sections; and
//!   [`mllama_image_processor_config`] (or
//!   [`mllama_image_processor_config_from_path`]), a
//!   `preprocessor_config.json`'s.
//! - **Names:** [`mllama_rekey`], the whole state dict's;
//!   [`mllama_vision_rekey`], the vision encoder's;
//!   [`mllama_vision_layer_rekey`] and [`mllama_text_layer_rekey`], one
//!   layer's.
//! - **Loading** (feature `store`): the kit's construct config's
//!   [`TransformersLmKit`](crate::kits::support::pretrained::TransformersLmKit)
//!   ([`MllamaConstructConfig`](crate::kits::language::generation::mllama::pretrained::MllamaConstructConfig)),
//!   under [`mllama_rekey`]; and [`load_mllama_vision_tensors`] for the
//!   vision encoder alone.

#[cfg(feature = "store")]
mod weights;
#[cfg(feature = "store")]
pub use weights::*;

mod config;
mod rekey;

pub use config::*;
pub use rekey::*;
