//! The preset flags: `--preset`, `--on`, `--off`.

use std::path::Path;

use bunsen::{
    data::{
        builds::LookupExpr,
        catalog::{
            BunsenCatalogStack,
            CatalogErrorExt,
        },
    },
    errors::{
        BunsenBlame,
        BunsenError,
        BunsenResult,
    },
};

/// The preset flags, for `#[command(flatten)]`: the presets to apply, by
/// name or as a bool axis's member.
#[derive(clap::Args, Clone, Debug, Default)]
pub struct PresetArgs {
    /// A preset to select; a comma list, or repeated.
    ///
    /// `--preset translate,fast` is `--preset translate --preset fast`.
    #[arg(long = "preset", value_name = "NAME", value_delimiter = ',')]
    pub presets: Vec<String>,

    /// Select the positive member of a bool axis (`--on thinking`).
    #[arg(long = "on", value_name = "AXIS")]
    pub on: Vec<String>,

    /// Select the negative member of a bool axis (`--off thinking`).
    #[arg(long = "off", value_name = "AXIS")]
    pub off: Vec<String>,
}

impl PresetArgs {
    /// Whether the flags name no preset.
    pub fn is_empty(&self) -> bool {
        self.presets.is_empty() && self.on.is_empty() && self.off.is_empty()
    }

    /// The presets the flags name, in order, each with its flag as written
    /// (`--preset translate`, `--on thinking`): `--preset`'s by name, then
    /// `--on`'s and `--off`'s as their bool axis's member in `stack`
    /// ([`BunsenCatalogStack::bool_axis_member`]).
    ///
    /// # Errors
    /// [`Absent`](bunsen::errors::BunsenErrorCategory::Absent), naming the
    /// flag, for an axis `stack` does not have;
    /// [`Constraint`](bunsen::errors::BunsenErrorCategory::Constraint)/[`User`](bunsen::errors::BunsenBlame::User)
    /// for one that is not bool.
    pub fn named(
        &self,
        stack: &BunsenCatalogStack,
    ) -> BunsenResult<Vec<(String, String)>> {
        let mut named: Vec<(String, String)> = self
            .presets
            .iter()
            .map(|preset| (preset.clone(), format!("--preset {preset}")))
            .collect();
        for (id, on, axes) in [("on", true, &self.on), ("off", false, &self.off)] {
            for axis in axes {
                let flag = format!("--{id} {axis}");
                let member = stack.bool_axis_member(axis, on).map_err(|e| {
                    let message = format!("`{flag}`: {}", e.problem_message());
                    e.with_message(message).blame_passed(BunsenBlame::User)
                })?;
                named.push((member, flag));
            }
        }
        Ok(named)
    }

    /// `model`, a lookup expression, with the presets the flags name joined
    /// to its box ([`named`](Self::named)); `model` as it is without any.
    ///
    /// # Errors
    /// [`Constraint`](bunsen::errors::BunsenErrorCategory::Constraint)/[`User`](bunsen::errors::BunsenBlame::User)
    /// when `model` is a checkpoint file, which has no presets; as [`named`](Self::named) and
    /// [`LookupExpr::parse`].
    pub fn apply(
        &self,
        stack: &BunsenCatalogStack,
        model: &str,
    ) -> BunsenResult<String> {
        if self.is_empty() {
            return Ok(model.to_string());
        }
        if Path::new(model).is_file() {
            return Err(BunsenError::constraint(format!(
                "a preset flag names a model's presets; the checkpoint file {model} has none"
            ))
            .with_blame(BunsenBlame::User));
        }
        let mut expr = LookupExpr::parse(model)?;
        expr.selection
            .presets
            .extend(self.named(stack)?.into_iter().map(|(preset, _)| preset));
        Ok(expr.to_string())
    }
}

#[cfg(test)]
mod tests {
    use bunsen::{
        data::catalog::builtin_stack,
        errors::{
            BunsenBlame,
            testing::ErrorMatcher,
        },
    };
    use clap::Parser;

    use super::*;

    #[derive(Parser, Debug)]
    struct Args {
        #[command(flatten)]
        presets: PresetArgs,
    }

    fn args(argv: &[&str]) -> PresetArgs {
        Args::try_parse_from(std::iter::once("x").chain(argv.iter().copied()))
            .unwrap()
            .presets
    }

    /// `--preset` takes a comma list or repeats, in order; `--on` and `--off`
    /// name a bool axis's members, after the `--preset`s.
    #[test]
    fn test_named() {
        let stack = builtin_stack().unwrap();
        let presets = args(&[
            "--off",
            "thinking",
            "--preset",
            "translate,fast",
            "--preset",
            "good",
        ]);
        assert_eq!(
            presets.named(&stack).unwrap(),
            [
                ("translate", "--preset translate"),
                ("fast", "--preset fast"),
                ("good", "--preset good"),
                ("no-thinking", "--off thinking"),
            ]
            .map(|(p, f)| (p.to_string(), f.to_string()))
        );
        assert!(PresetArgs::default().is_empty());
        ErrorMatcher::absent()
            .message_contains("`--on no-such-axis`")
            .assert_err(&args(&["--on", "no-such-axis"]).named(&stack));
        ErrorMatcher::constraint()
            .blame(BunsenBlame::User)
            .message_contains("`--on task`")
            .assert_err(&args(&["--on", "task"]).named(&stack));
    }

    /// The presets join the model's box; a checkpoint file has none to join.
    #[test]
    fn test_apply() {
        let stack = builtin_stack().unwrap();
        let presets = args(&["--preset", "translate,fast", "--preset", "good"]);
        assert_eq!(
            presets.apply(&stack, "openai/small").unwrap(),
            "openai/small[translate,fast,good]"
        );
        assert_eq!(
            presets
                .apply(&stack, "openai/small[a]{beam_size: 1}")
                .unwrap(),
            "openai/small[a,translate,fast,good]{beam_size: 1}"
        );
        assert_eq!(
            PresetArgs::default().apply(&stack, "openai/small").unwrap(),
            "openai/small"
        );

        let file = tempfile::NamedTempFile::new().unwrap();
        let path = file.path().to_str().unwrap();
        ErrorMatcher::constraint()
            .blame(BunsenBlame::User)
            .message_contains("has none")
            .assert_err(&presets.apply(&stack, path));
        assert_eq!(PresetArgs::default().apply(&stack, path).unwrap(), path);
    }
}
