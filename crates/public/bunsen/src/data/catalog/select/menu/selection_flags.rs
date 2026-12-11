//! [`SelectionFlags`]: what a command's selection flags said.

use alloc::{
    string::String,
    vec::Vec,
};

use crate::data::catalog::{
    presets::PresetSelection,
    select::choose::OriginStage,
};

/// What a command's selection flags said: the request's stages, and the
/// presets to apply, which the prefix filters by.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SelectionFlags {
    /// The stages, in order, each attributed to its flag.
    pub stages: Vec<OriginStage>,
    /// The presets: each `--preset`, and each `--on`/`--off` member.
    pub presets: PresetSelection,
    /// The preset flags as written, for the prefix's origin.
    pub preset_flags: Vec<String>,
}

impl SelectionFlags {
    /// These flags with the preset `preset` too, as the flag `flag` wrote
    /// it: a tool's own preset flag (`--think`).
    pub fn with_preset(
        mut self,
        preset: impl Into<String>,
        flag: impl Into<String>,
    ) -> Self {
        self.presets.presets.push(preset.into());
        self.preset_flags.push(flag.into());
        self
    }

    /// The prefix the presets make: one `keep: {$presets: [..]}`, or `None`
    /// without presets.
    pub fn prefix(&self) -> Option<OriginStage> {
        self.presets.prefix_stage(self.preset_flags.clone())
    }

    /// Whether they say anything: a stage or a preset.
    pub fn is_empty(&self) -> bool {
        self.stages.is_empty() && self.presets.presets.is_empty()
    }
}
