//! [`VoxCpmVoice`]: a stored voice.

use burn::{
    module::Module,
    tensor::Tensor,
};

use crate::kits::speech::tts::voxcpm::blocks::VoxCpmKvPrefix;

/// The Caramel releases' stock voices, as each release names them (its
/// caramel.py's `VOICES`), each with its gender (the one its name says, or
/// its release card's): Caramel-2's two, which its Hindi + Marathi fine-tune
/// keeps, then Caramel-2 TR's four. A release's first is its default
/// ([`VoxCpmConstruct::default_voice`](crate::kits::speech::tts::voxcpm::VoxCpmConstruct::default_voice)).
pub const CARAMEL_VOICES: [(&str, &str); 6] = [
    ("caramel-2-female", "female"),
    ("caramel-2-male", "male"),
    ("caramel-2-tr-female-2", "female"),
    ("caramel-2-tr-male", "male"),
    ("caramel-2-tr-narrator", "male"),
    ("caramel-2-tr-assistant-m", "male"),
];

/// A stored voice: the base and the residual language model's key/value
/// prefixes over a reference recording, which a decode starts from
/// ([`VoxCpmBackbone::prefill`](crate::kits::speech::tts::voxcpm::blocks::VoxCpmBackbone::prefill)),
/// and the recording's reference latent.
///
/// Read from a release's voices file by
/// [`interop::caramel`](crate::kits::speech::tts::voxcpm::interop::caramel)
/// (`read_caramel_voices`, feature `store`).
#[derive(Module, Debug)]
pub struct VoxCpmVoice {
    /// The base language model's prefix, `[L, 1, H_kv, T, D]`.
    pub base: VoxCpmKvPrefix,

    /// The residual language model's prefix, `[L_res, 1, H_kv, T, D]`, over
    /// the same positions.
    pub residual: VoxCpmKvPrefix,

    /// `[F]`: the reference latent, a feature vector of the recording's
    /// latents, which a best-of-N take's speaker match compares a candidate
    /// with.
    pub latent: Tensor<1>,
}

impl VoxCpmVoice {
    /// The prefixes' positions, `T`.
    pub fn len(&self) -> usize {
        self.base.len()
    }

    /// Whether the prefixes hold no positions.
    pub fn is_empty(&self) -> bool {
        self.base.is_empty()
    }
}
