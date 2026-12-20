//! [`TokenMixer`], a decoder layer's token mixer.

use burn::{
    config::Config,
    module::Module,
    tensor::{
        Device,
        FloatDType,
    },
};

use crate::{
    blocks::transformers::{
        attention::{
            cross_attention::{
                CrossAttention,
                CrossAttentionConfig,
                CrossAttentionMeta,
            },
            csa::{
                CausalSelfAttention,
                CausalSelfAttentionConfig,
                CausalSelfAttentionMeta,
            },
            window::{
                WindowAttention,
                WindowAttentionConfig,
            },
        },
        mixers::{
            GatedDeltaNet,
            GatedDeltaNetConfig,
            GatedDeltaNetMeta,
        },
    },
    burner::module::{
        InputDTypes,
        ResultDType,
    },
    errors::{
        BunsenResult,
        WithOkOrPanic,
    },
};

/// Config for [`TokenMixer`].
#[derive(Config, Debug)]
pub enum TokenMixerConfig {
    /// Causal self-attention.
    Attention(CausalSelfAttentionConfig),

    /// A gated `DeltaNet`, linear attention.
    GatedDeltaNet(GatedDeltaNetConfig),

    /// Shifted-window attention over a stage's grid.
    Window(WindowAttentionConfig),

    /// Cross attention onto a source sequence.
    Cross(CrossAttentionConfig),
}

/// The cache a [`TokenMixer`] decodes through, which numbers its slot
/// ([`TokenMixerConfig::try_init`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixerSlotKind {
    /// A [`KVCache`](crate::ops::transformers::attention::KVCache)'s layer:
    /// attention.
    Kv,

    /// A [`DeltaNetCache`](crate::ops::transformers::linear_attention::DeltaNetCache)'s
    /// state: a gated `DeltaNet`; and the window attention, which decodes
    /// through nothing (its slot unused).
    State,

    /// A [`KVCache`](crate::ops::transformers::attention::KVCache)'s
    /// cross-attention keys and values: cross attention.
    Cross,
}

impl From<CrossAttentionConfig> for TokenMixerConfig {
    fn from(config: CrossAttentionConfig) -> Self {
        Self::Cross(config)
    }
}

impl From<WindowAttentionConfig> for TokenMixerConfig {
    fn from(config: WindowAttentionConfig) -> Self {
        Self::Window(config)
    }
}

impl From<CausalSelfAttentionConfig> for TokenMixerConfig {
    fn from(config: CausalSelfAttentionConfig) -> Self {
        Self::Attention(config)
    }
}

impl From<GatedDeltaNetConfig> for TokenMixerConfig {
    fn from(config: GatedDeltaNetConfig) -> Self {
        Self::GatedDeltaNet(config)
    }
}

impl TokenMixerConfig {
    /// The size of the input and output.
    pub fn d_model(&self) -> usize {
        match self {
            Self::Attention(c) => c.d_model(),
            Self::GatedDeltaNet(c) => c.d_model(),
            Self::Window(c) => c.d_model,
            Self::Cross(c) => c.d_model,
        }
    }

    /// The cache the mixer decodes through.
    pub fn slot_kind(&self) -> MixerSlotKind {
        match self {
            Self::Attention(_) => MixerSlotKind::Kv,
            Self::GatedDeltaNet(_) | Self::Window(_) => MixerSlotKind::State,
            Self::Cross(_) => MixerSlotKind::Cross,
        }
    }

    /// The attention's config, if the mixer attends.
    pub fn as_attention(&self) -> Option<&CausalSelfAttentionConfig> {
        match self {
            Self::Attention(c) => Some(c),
            Self::GatedDeltaNet(_) | Self::Window(_) | Self::Cross(_) => None,
        }
    }

    /// The attention's config, mutably, if the mixer attends.
    pub fn as_attention_mut(&mut self) -> Option<&mut CausalSelfAttentionConfig> {
        match self {
            Self::Attention(c) => Some(c),
            Self::GatedDeltaNet(_) | Self::Window(_) | Self::Cross(_) => None,
        }
    }

    /// The attention's config.
    ///
    /// # Panics
    /// If the mixer does not attend.
    pub fn attention(&self) -> &CausalSelfAttentionConfig {
        self.as_attention().expect("a token mixer that attends")
    }

    /// The attention's config, mutably.
    ///
    /// # Panics
    /// If the mixer does not attend.
    pub fn attention_mut(&mut self) -> &mut CausalSelfAttentionConfig {
        self.as_attention_mut().expect("a token mixer that attends")
    }

    /// Initializes the mixer at `slot`: its slot in the decode's cache for
    /// its kind ([`slot_kind`](Self::slot_kind)), a
    /// [`KVCache`](crate::ops::transformers::attention::KVCache)'s layer for
    /// attention, a
    /// [`DeltaNetCache`](crate::ops::transformers::linear_attention::DeltaNetCache)'s
    /// for a gated `DeltaNet`, a `KVCache`'s cross-attention slot for cross
    /// attention.
    pub fn try_init(
        &self,
        slot: usize,
        device: &Device,
    ) -> BunsenResult<TokenMixer> {
        Ok(match self {
            Self::Attention(c) => TokenMixer::Attention(c.try_init(slot, device)?),
            Self::GatedDeltaNet(c) => TokenMixer::GatedDeltaNet(c.try_init(slot, device)?),
            Self::Window(c) => TokenMixer::Window(c.try_init(slot, device)?),
            Self::Cross(c) => TokenMixer::Cross(c.try_init(slot, device)?),
        })
    }

    /// [`try_init`](Self::try_init), panicking with its error's report.
    ///
    /// # Panics
    ///
    /// When `try_init` fails.
    pub fn init(
        &self,
        slot: usize,
        device: &Device,
    ) -> TokenMixer {
        self.try_init(slot, device).ok_or_panic()
    }
}

/// A decoder layer's token mixer, what mixes information across positions:
/// [`CausalSelfAttention`], a [`GatedDeltaNet`] (a hybrid model's linear
/// layers), or a [`CrossAttention`] onto a source sequence (an image's
/// tokens).
///
/// A loader skips enum variants, so a mixer's record paths name its module's
/// fields alone (`attn.branch.c_q`, `attn.branch.in_proj_qkv`).
///
/// Built by [`TokenMixerConfig`].
///
/// ## Discussion
///
/// - The [`Window`](TokenMixer::Window) mixer is a Swin Transformer block's
///   attention.
/// - The [`Cross`](TokenMixer::Cross) mixer is Mllama's cross-attention
///   layers'.
#[derive(Module, Debug)]
#[allow(clippy::large_enum_variant)]
pub enum TokenMixer {
    /// Causal self-attention.
    Attention(CausalSelfAttention),

    /// A gated `DeltaNet`, linear attention.
    GatedDeltaNet(GatedDeltaNet),

    /// Shifted-window attention over a stage's grid.
    Window(WindowAttention),

    /// Cross attention onto a source sequence.
    Cross(CrossAttention),
}

impl From<CrossAttention> for TokenMixer {
    fn from(attn: CrossAttention) -> Self {
        Self::Cross(attn)
    }
}

impl From<CausalSelfAttention> for TokenMixer {
    fn from(attn: CausalSelfAttention) -> Self {
        Self::Attention(attn)
    }
}

impl From<GatedDeltaNet> for TokenMixer {
    fn from(net: GatedDeltaNet) -> Self {
        Self::GatedDeltaNet(net)
    }
}

impl TokenMixer {
    /// The size of the input and output.
    pub fn d_model(&self) -> usize {
        match self {
            Self::Attention(m) => m.d_model(),
            Self::GatedDeltaNet(m) => m.d_model(),
            Self::Window(m) => m.d_model(),
            Self::Cross(m) => m.d_model(),
        }
    }

    /// The cache the mixer decodes through.
    pub fn slot_kind(&self) -> MixerSlotKind {
        match self {
            Self::Attention(_) => MixerSlotKind::Kv,
            Self::GatedDeltaNet(_) | Self::Window(_) => MixerSlotKind::State,
            Self::Cross(_) => MixerSlotKind::Cross,
        }
    }

    /// The attention, if the mixer attends.
    pub fn as_attention(&self) -> Option<&CausalSelfAttention> {
        match self {
            Self::Attention(m) => Some(m),
            Self::GatedDeltaNet(_) | Self::Window(_) | Self::Cross(_) => None,
        }
    }

    /// The attention, mutably, if the mixer attends.
    pub fn as_attention_mut(&mut self) -> Option<&mut CausalSelfAttention> {
        match self {
            Self::Attention(m) => Some(m),
            Self::GatedDeltaNet(_) | Self::Window(_) | Self::Cross(_) => None,
        }
    }

    /// The attention.
    ///
    /// # Panics
    /// If the mixer does not attend.
    pub fn attention(&self) -> &CausalSelfAttention {
        self.as_attention().expect("a token mixer that attends")
    }

    /// The attention, mutably.
    ///
    /// # Panics
    /// If the mixer does not attend.
    pub fn attention_mut(&mut self) -> &mut CausalSelfAttention {
        self.as_attention_mut().expect("a token mixer that attends")
    }

    /// The gated `DeltaNet`, if the mixer is one.
    pub fn as_gated_delta_net(&self) -> Option<&GatedDeltaNet> {
        match self {
            Self::Attention(_) | Self::Window(_) | Self::Cross(_) => None,
            Self::GatedDeltaNet(m) => Some(m),
        }
    }

    /// The cross attention, if the mixer is one.
    pub fn as_cross(&self) -> Option<&CrossAttention> {
        match self {
            Self::Cross(m) => Some(m),
            Self::Attention(_) | Self::GatedDeltaNet(_) | Self::Window(_) => None,
        }
    }

    /// The window attention, if the mixer is one.
    pub fn as_window(&self) -> Option<&WindowAttention> {
        match self {
            Self::Window(m) => Some(m),
            Self::Attention(_) | Self::GatedDeltaNet(_) | Self::Cross(_) => None,
        }
    }
}

impl InputDTypes for TokenMixer {
    /// Its module's.
    fn preferred_dtype(&self) -> FloatDType {
        match self {
            Self::Attention(m) => m.preferred_dtype(),
            Self::GatedDeltaNet(m) => m.preferred_dtype(),
            Self::Window(m) => m.preferred_dtype(),
            Self::Cross(m) => m.preferred_dtype(),
        }
    }
}

impl ResultDType for TokenMixer {
    /// Its module's.
    fn result_dtype(
        &self,
        input: FloatDType,
    ) -> FloatDType {
        match self {
            Self::Attention(m) => m.result_dtype(input),
            Self::GatedDeltaNet(m) => m.result_dtype(input),
            Self::Window(_) => input,
            Self::Cross(m) => m.result_dtype(input),
        }
    }
}
