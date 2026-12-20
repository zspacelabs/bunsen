//! The orientation a command's long help gives to its model expressions.

use std::fmt::Write as _;

/// One example of a model expression, for a command's long help: the
/// expression as typed, and what it chooses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelExample {
    /// The expression, unquoted: `qwen3[thinking]`.
    pub model: &'static str,

    /// What it chooses, in a few words.
    pub what: &'static str,
}

/// A model expression's form, the first line of its orientation.
pub const MODEL_EXPRESSION_FORM: &str =
    "Model expressions: NAME@REVISION[PRESETS]{PATCH}, each part after NAME optional.";

/// What `NAME` is, where a command chooses from a menu.
pub const MENU_NAME_HELP: &str =
    "  NAME       a build, by its full name, bare name or alias (`qwen/qwen3/qwen3-4b`,
             `qwen3-4b`); a group of builds (`qwen3`), chosen within by the defaults
             and `--select`; or a named selection (`default`). `catalog:` before it
             is optional.";

/// What `NAME` is, where a command loads the build it names.
pub const BUILD_NAME_HELP: &str =
    "  NAME       a build, by its full name, bare name or alias (`openai/whisper/small`,
             `openai/small`). `catalog:` before it is optional.";

/// What a model expression's revision, presets and patch are, and how to
/// quote it.
pub const MODEL_EXPRESSION_HELP: &str =
    "  @REVISION  one of the build's revisions (`catalog revisions` lists them).
  [PRESETS]  named presets: only builds that offer them are chosen, and the one
             chosen runs with them (`[thinking]`).
  {PATCH}    a YAML merge patch over the chosen model's config or policy
             (`{beam_size: 1}`); in YAML's flow style a key needs a space after
             its colon.

Quote an expression on a shell command line: `[` globs, and `{a,b}`
brace-expands.";

/// How a run's flags add to its `--model` expression.
pub const MODEL_SHORTCUTS_HELP: &str = "\
`--model list` lists the builds the command chooses among, ranked. The flags are
shortcuts that add to the expression, after it: `--preset P` (and `--on AXIS`,
`--off AXIS`, a bool axis's member) adds a preset; `--patch {..}` is merged over
the expression's patch; `--select` and `--unset` add and remove selection stages
(`--select-help` shows the select language).";

/// What a fetch does with an expression's presets and patch.
pub const FETCH_EXPRESSION_HELP: &str = "\
Each name chooses as a run's `--model` does: its presets narrow the choice, and a
patch is accepted and changes no file.";

/// `examples`, each `--model 'EXPR'` (or, with `flag` empty, `'EXPR'`),
/// what it chooses indented below it.
fn examples_block(
    flag: &str,
    examples: &[ModelExample],
) -> String {
    let mut out = String::from("Examples:");
    for example in examples {
        write!(out, "\n  {flag}'{}'\n      {}", example.model, example.what)
            .expect("writing to a String");
    }
    out
}

/// The orientation for a run that chooses its model through
/// [`ChooseArgs`](crate::choose::ChooseArgs): [`MODEL_EXPRESSION_FORM`],
/// [`MENU_NAME_HELP`], [`MODEL_EXPRESSION_HELP`], [`MODEL_SHORTCUTS_HELP`],
/// and `examples`, for its
/// `#[command(after_long_help = ...)]`.
pub fn run_model_help(examples: &[ModelExample]) -> String {
    format!(
        "{MODEL_EXPRESSION_FORM}\n\n{MENU_NAME_HELP}\n{MODEL_EXPRESSION_HELP}\n\n\
         {MODEL_SHORTCUTS_HELP}\n\n{}",
        examples_block("--model ", examples)
    )
}

/// The orientation for a `fetch`, whose names are model expressions chosen
/// from a menu: [`MODEL_EXPRESSION_FORM`], [`MENU_NAME_HELP`],
/// [`MODEL_EXPRESSION_HELP`], [`FETCH_EXPRESSION_HELP`], and `examples`.
pub fn fetch_model_help(examples: &[ModelExample]) -> String {
    format!(
        "{MODEL_EXPRESSION_FORM}\n\n{MENU_NAME_HELP}\n{MODEL_EXPRESSION_HELP}\n\n\
         {FETCH_EXPRESSION_HELP}\n\n{}",
        examples_block("", examples)
    )
}

/// The orientation for a run whose `--model` is a lookup expression it loads
/// as given, choosing from no menu (`speech transcribe`):
/// [`MODEL_EXPRESSION_FORM`], [`BUILD_NAME_HELP`], [`MODEL_EXPRESSION_HELP`]
/// and `examples`.
pub fn expr_model_help(examples: &[ModelExample]) -> String {
    format!(
        "{MODEL_EXPRESSION_FORM}\n\n{BUILD_NAME_HELP}\n{MODEL_EXPRESSION_HELP}\n\n{}",
        examples_block("--model ", examples)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The examples follow the shared text, each quoted, what it chooses
    /// below it.
    #[test]
    fn test_examples_align() {
        let help = run_model_help(&[
            ModelExample {
                model: "qwen3",
                what: "a",
            },
            ModelExample {
                model: "qwen3[thinking]",
                what: "b",
            },
        ]);
        assert!(help.starts_with(MODEL_EXPRESSION_FORM));
        for part in ["NAME", "@REVISION", "[PRESETS]", "{PATCH}"] {
            assert!(help.contains(&format!("\n  {part} ")), "{part}: {help}");
        }
        assert!(help.contains(MENU_NAME_HELP) && help.contains(MODEL_SHORTCUTS_HELP));
        assert!(help.ends_with(
            "Examples:\n  --model 'qwen3'\n      a\n  --model 'qwen3[thinking]'\n      b"
        ));
        assert!(fetch_model_help(&[]).contains(FETCH_EXPRESSION_HELP));
        let expr = expr_model_help(&[]);
        assert!(expr.contains(BUILD_NAME_HELP) && !expr.contains(MENU_NAME_HELP));
        assert!(!expr.contains(MODEL_SHORTCUTS_HELP));
    }
}
