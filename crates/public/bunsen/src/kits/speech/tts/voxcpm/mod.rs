//! # `VoxCPM`
//!
//! `OpenBMB`'s `VoxCPM` text-to-speech line, tokenizer-free: a language model
//! over text and patches of continuous audio latents, each patch generated
//! by a flow-matching diffusion transformer and fed back through a local
//! encoder; Cloudy's Caramel-2, a distilled `VoxCPM2`, is its first
//! checkpoint.
//!
//! - [`blocks`]: the Modules it is built from, each with its config.
//!   - The local encoder, [`VoxCpmLocalEncoder`](blocks::VoxCpmLocalEncoder)
//!     (`LocEnc`): each patch of latents to one row for the language model, the
//!     output of a bidirectional stack at a learned token put before the patch.
//!   - The local diffusion transformer,
//!     [`VoxCpmLocalDit`](blocks::VoxCpmLocalDit) (`LocDiT`): a patch's flow
//!     velocity from a bidirectional stack over the language models' state
//!     (`mu`), a time condition, the previous patch and the state; solved from
//!     noise by [`ops::flow`](crate::ops::flow), guided by classifier-free
//!     guidance, through [`VoxCpmLocalDitField`](blocks::VoxCpmLocalDitField).
//! - [`interop`]: its checkpoints' ecosystems. [`interop::caramel`] maps
//!   Caramel-2's `model.safetensors` names onto the blocks'.
//!
//! ## Discussion
//!
//! `VoxCPM` is `OpenBMB`'s (`OpenBMB/VoxCPM`, Apache-2.0), its stacks
//! `MiniCPM` 4's layer. Caramel-2 is Cloudy's (`naklecha/caramel-2`,
//! Apache-2.0), run by its own MLX reference, caramel.py.

pub mod blocks;
pub mod interop;

#[cfg(all(test, feature = "store"))]
mod local_toy_tests;
