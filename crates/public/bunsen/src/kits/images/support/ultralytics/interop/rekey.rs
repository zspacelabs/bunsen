//! The state-dict names.

use alloc::{
    format,
    string::String,
};

use crate::burner::module::Rekey;

/// The prefix of layer `index`'s tensors: `model.{index}.`.
pub fn ultralytics_layer_prefix(index: usize) -> String {
    format!("model.{index}.")
}

/// A conv block's names onto a
/// [`ConvBlock2d`](crate::blocks::conv::ConvBlock2d)'s: `conv.` stays, and
/// `bn.` is its `norm.`.
///
/// ```rust
/// use bunsen::kits::images::support::ultralytics::interop::ultralytics_conv_rekey;
///
/// let rekey = ultralytics_conv_rekey();
/// assert_eq!(rekey.apply("bn.running_var").as_deref(), Some("norm.running_var"));
/// assert_eq!(rekey.apply("conv.weight").as_deref(), Some("conv.weight"));
/// ```
pub fn ultralytics_conv_rekey() -> Rekey {
    Rekey::keep_rest().rename("bn.", "norm.")
}

/// A checkpoint's layers onto a model: each `(index, to, sub)` mounts layer
/// `index`'s names ([`ultralytics_layer_prefix`]) under `to`, by `sub`. The
/// batch norms' `num_batches_tracked` counters are dropped; a name no layer
/// claims keeps its own, so a load reports it.
///
/// ```rust
/// use bunsen::kits::images::support::ultralytics::interop::{
///     ultralytics_conv_rekey,
///     ultralytics_layers_rekey,
/// };
///
/// let rekey = ultralytics_layers_rekey([
///     (0, "stem.steps.0.".to_string(), ultralytics_conv_rekey()),
///     (1, "stages.0.steps.0.".to_string(), ultralytics_conv_rekey()),
/// ]);
/// assert_eq!(
///     rekey.apply("model.1.bn.weight").as_deref(),
///     Some("stages.0.steps.0.norm.weight")
/// );
/// assert_eq!(rekey.apply("model.0.bn.num_batches_tracked"), None);
/// ```
pub fn ultralytics_layers_rekey(layers: impl IntoIterator<Item = (usize, String, Rekey)>) -> Rekey {
    layers.into_iter().fold(
        Rekey::keep_rest().drop_suffix(".num_batches_tracked"),
        |rekey, (index, to, sub)| rekey.mount(ultralytics_layer_prefix(index), to, sub),
    )
}
