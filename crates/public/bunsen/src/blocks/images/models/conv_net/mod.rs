//! # The generic conv net
//!
//! [`ConvNetModel`]: a stem, its pool, stages of residual steps, the layers
//! before the pool, a [`GlobalPool2d`], and the image models'
//! [`ClassifierHead`](crate::blocks::images::models::classifier_head::ClassifierHead).
//! The stem, its pool, each stage and the pre-pool layers are each a
//! [`MapSeq2d`](crate::blocks::maps::MapSeq2d) of
//! [`blocks::maps`](crate::blocks::maps) steps. It is the one model type of the
//! residual conv-net families: each family's model is a `ConvNetModel`, built
//! from its own policy config. A model is a stem, stage specs and a head,
//! with the layer choices stated once, and every kind and slot is an enum of
//! configs and modules, never strings or generics.
//!
//! ## Lifecycle
//!
//! It is a [Stacked config](crate::burner::module::ModuleInit#stacked-config):
//!
//! 1. [`ConvNetContractConfig`] is the policy: a [`ConvStemContractConfig`],
//!    one [`ConvStageContractConfig`] per stage (a unit kind, a depth, widths,
//!    groups, a stride), the [`ConvLayersConfig`] (norm, activation, shortcut)
//!    stated once and replaced per stage, the output stride, and the head's
//!    classes and pool. A family's policy lowers to it, in its own terms.
//! 2. [`to_structure`](crate::burner::module::ToStructureConfig::to_structure)
//!    resolves every unit, once: strides past the output stride become
//!    dilation, and each unit kind becomes its residual step. The result is a
//!    [`ConvNetStructureConfig`]: the stem's sequences, every stage's steps,
//!    the pre-pool layers, the pool and the head.
//! 3. `init` builds the [`ConvNetModel`], from the structure or the policy
//!    (through the blanket [`ModuleInit`](crate::burner::module::ModuleInit)),
//!    checking that the tree chains.
//!
//! [`ConvNetMeta`] answers the same questions of the structure and the
//! model.
//!
//! ## The residual unit
//!
//! Every unit kind ([`ConvUnitKind`]) lowers to one residual step
//! ([`MapResidual2d`](crate::blocks::maps::MapResidual2d)): a path of steps,
//! a shortcut, and an activation after the add.
//!
//! - **The path.** It holds the unit's convs, in order. One of them is the
//!   spatial mixer, the conv that strides, wrapped in a drop
//!   ([`MapDrop2d`](crate::blocks::maps::MapDrop2d)): its drop block applies
//!   after the mixer's norm, before its activation (split attention's conv's
//!   too), or on the output of a mixer without one. The path's last conv has no
//!   activation of its own.
//! - **Anti-aliasing and attention.** They are steps where the unit places
//!   them. Anti-aliasing comes after the mixer, or before it; channel attention
//!   comes after the mixer, or at the path's end ([`ConvAttentionPlace`]).
//! - **The shortcut.** It is a projection when the path changes the channels or
//!   the size: a `1x1` conv and a norm, or an average pool and then those.
//!   Otherwise it is the identity.
//! - **The basic and bottleneck kinds.** A basic unit's path is two `3x3`
//!   convs, the first the mixer; a bottleneck's is a `1x1`, a `3x3` mixer and a
//!   `1x1`.
//! - **The pre-activation kinds.**
//!   - The unit normalizes and activates its input once (its `pre`). The path
//!     and a projection read the result, and an identity reads either the
//!     result or the raw input.
//!   - Each later conv follows its own norm
//!     ([`PreActConv`](crate::blocks::conv::PreActConv)).
//!   - There is no activation after the add.
//! - **A unit with no residual** is its path alone.
//!
//! After the last stage, the net may have pre-pool layers ([`ConvFinalKind`]:
//! an activation, a norm and activation, or a conv block).
//!
//! ## Parameter paths
//!
//! The paths are the model's own, not an upstream's. Each family's interop
//! maps its checkpoints onto the conv net's canonical names, and the model's
//! [`CanonicalKeys`](crate::burner::module::CanonicalKeys) map those onto
//! these paths. An enum's variant is not part of a path.
//!
//! | part | canonical name | path |
//! |---|---|---|
//! | the stem's `k`th conv | `stem.convs.{k}` | `stem.steps.{k}` |
//! | the stem pool's conv | `stem.pool` | `stem_pool.steps.{k}` |
//! | stage `i`'s unit `j`: its path's `k`th conv | `stages.{i}.units.{j}.convs.{k}` | `stages.{i}.steps.{j}.path.steps.{s}`; the mixer's `….path.steps.{s}.inner.steps.0` |
//! | its pre-activation | `….pre.norm` | `….pre.norm` |
//! | its shortcut's conv | `….shortcut` | `….shortcut.steps.{s}` |
//! | its channel attention | `….attn` | `….path.steps.{s}` |
//! | the pre-pool layer | `final_conv` | `pre_pool.steps.0` |
//! | the classifier | `head.fc` | `head.fc` |
//!
//! Here `{s}` is the step's index in its sequence, which counts the
//! parameter-free steps (pools) too.
//!
//! ## Seams
//!
//! Each policy slot is an enum; a kind not built yet is added as a variant
//! whose lowering is
//! [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported):
//!
//! - the unit kind: [`ConvUnitKind`] (basic, bottleneck, and their
//!   pre-activation forms), each conv optionally weight-standardized
//!   ([`ConvLayersConfig::weight_std`]) and SAME-padded
//!   ([`ConvLayersConfig::same_pad`]);
//! - the mixer: [`ConvMixerKind`] (a conv; a scale split; split attention; a
//!   selective kernel);
//! - the shortcut: [`ConvShortcutKind`] (a conv and a norm; an average pool,
//!   then a conv and a norm; none, and no residual);
//! - the channel attention: [`ConvAttentionKind`] (squeeze-excite, ECA, a
//!   squeeze-excite sized from the unit's input), and its
//!   [`ConvAttentionPlace`];
//! - the anti-aliasing: [`ConvAaKind`] (average, blur, `avd`);
//! - the stem's pool: [`ConvStemPoolKind`] (max, average, max then blur, a
//!   strided conv, a zero pad then max, a SAME max, none);
//! - the pre-pool layer: [`ConvFinalKind`] (an activation, a norm and
//!   activation, a conv block);
//! - the global pool: [`GlobalPool2dConfig`] (average, max, their mean, their
//!   concatenation).
//!
//! ## Discussion
//!
//! - The idea is timm's `byobnet` (a model is a stem, stage specs and a head),
//!   in bunsen's own types.
//! - A `ResNet` is a `ConvNetModel`, built from `ResNetContractConfig`.
//! - The mixers are `Res2Net`'s scale split, `ResNeSt`'s split attention and
//!   `SKNet`'s selective kernel; the squeeze-excite of the unit's input is
//!   `RegNet`'s.

mod model;
mod policy;
mod pool;

pub use model::*;
pub use policy::*;
pub use pool::*;

#[cfg(test)]
mod tests;
