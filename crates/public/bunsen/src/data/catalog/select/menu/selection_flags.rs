//! [`SelectionFlags`]: what a command's selection flags said.

use alloc::{
    format,
    string::String,
    vec::Vec,
};

use serde_json::{
    Map,
    Value,
};

use crate::{
    data::{
        builds::LookupExpr,
        catalog::{
            presets::PresetSelection,
            select::choose::OriginStage,
        },
    },
    support::merge_patch,
};

/// What a command's selection flags said: the request's stages, and the
/// presets to apply, which the prefix filters by, with the patch over them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SelectionFlags {
    /// The stages, in order, each attributed to its flag.
    pub stages: Vec<OriginStage>,
    /// The presets, each `--preset` and each `--on`/`--off` member, and the
    /// `--patch`es merged in order.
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

    /// These flags behind what `exprs`, each a `--model` lookup expression,
    /// ask: the expressions' presets first, in order, then the flags'; the
    /// expressions' patches merged in order, then the flags' patch over them.
    /// An expression with presets is the prefix's origin as `--model {expr}`.
    pub fn behind_expressions(
        &self,
        exprs: &[LookupExpr],
    ) -> Self {
        let mut presets = Vec::new();
        let mut preset_flags = Vec::new();
        let mut patch: Option<Value> = None;
        for expr in exprs {
            if !expr.selection.presets.is_empty() {
                presets.extend(expr.selection.presets.iter().cloned());
                preset_flags.push(format!("--model {expr}"));
            }
            if let Some(p) = &expr.selection.patch {
                merge_patch::apply(patch.get_or_insert_with(|| Value::Object(Map::new())), p);
            }
        }
        presets.extend(self.presets.presets.iter().cloned());
        preset_flags.extend(self.preset_flags.iter().cloned());
        if let Some(p) = &self.presets.patch {
            merge_patch::apply(patch.get_or_insert_with(|| Value::Object(Map::new())), p);
        }
        Self {
            stages: self.stages.clone(),
            presets: PresetSelection { presets, patch },
            preset_flags,
        }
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

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// The expressions' presets come first, in order, then the flags'; their
    /// patches merge in order, the flags' patch over them; an expression with
    /// presets is the prefix's origin.
    #[test]
    fn test_behind_expressions() {
        let flags = SelectionFlags {
            presets: PresetSelection {
                presets: vec!["c".into()],
                patch: Some(json!({"x": 3, "z": 1})),
            },
            preset_flags: vec!["--preset c".into()],
            ..SelectionFlags::default()
        };
        let exprs = [
            LookupExpr::parse("one[a]{x: 1, k: 1}").unwrap(),
            LookupExpr::parse("two{x: 2}").unwrap(),
            LookupExpr::parse("three[b]").unwrap(),
        ];
        let merged = flags.behind_expressions(&exprs);
        assert_eq!(merged.presets.presets, ["a", "b", "c"]);
        assert_eq!(merged.presets.patch, Some(json!({"x": 3, "k": 1, "z": 1})));
        assert_eq!(
            merged.preset_flags,
            [
                "--model one[a]{k: 1, x: 1}",
                "--model three[b]",
                "--preset c"
            ]
        );
        let bare =
            SelectionFlags::default().behind_expressions(&[LookupExpr::parse("qwen3").unwrap()]);
        assert_eq!(bare, SelectionFlags::default());
    }
}
