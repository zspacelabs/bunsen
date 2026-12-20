//! Builds the crates' tests, lists them, and runs the chosen ones.

use std::{
    path::{
        Path,
        PathBuf,
    },
    process::{
        Command,
        Stdio,
    },
};

use bunsen::support::testing::TOLERANCE_REPORT_ENV;
use indexmap::IndexMap;
use validate::{
    profile::{
        Check,
        Selection,
    },
    schedule::{
        CrateSpec,
        Dtype,
        under,
    },
};

/// One test target of a crate, built: its tests, by name.
#[derive(Debug)]
pub struct Target {
    /// The target's name (`cuda_bf16`, `cuda_f16`, or the crate's for its
    /// lib).
    pub name: String,

    /// How `cargo test` names it: `--lib`, or `--test {name}`.
    pub select: Vec<String>,

    /// Its tests.
    pub tests: Vec<String>,
}

/// The cargo profile the crates are built with (`validation/Cargo.toml`):
/// release's optimization, with debug assertions.
pub const PROFILE: &str = "validate";

/// `cargo test --profile validate -p {package} --features {features}`, the
/// command every build and run of a crate shares, in the validation workspace.
pub fn cargo_test(
    validation: &Path,
    package: &str,
    features: &[String],
) -> Command {
    let mut command = Command::new(std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into()));
    command
        .current_dir(validation)
        .args(["test", "--profile", PROFILE, "-p", package]);
    if !features.is_empty() {
        command.args(["--features", &features.join(",")]);
    }
    command
}

/// Builds `package`'s test targets with `features` and lists each one's
/// tests.
pub fn build_and_list(
    validation: &Path,
    package: &str,
    features: &[String],
) -> Result<Vec<Target>, String> {
    let mut command = cargo_test(validation, package, features);
    command
        .args(["--no-run", "--message-format", "json-render-diagnostics"])
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
    eprintln!("+ {}", show(&command));
    let out = command
        .output()
        .map_err(|e| format!("cargo test --no-run: {e}"))?;
    if !out.status.success() {
        return Err(format!("{package}: the build failed"));
    }
    let mut targets = Vec::new();
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let Ok(message) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        if message["reason"] != "compiler-artifact" || message["profile"]["test"] != true {
            continue;
        }
        let Some(executable) = message["executable"].as_str() else {
            continue;
        };
        let name = message["target"]["name"]
            .as_str()
            .unwrap_or_default()
            .to_string();
        let kinds = &message["target"]["kind"];
        let select = if kinds
            .as_array()
            .is_some_and(|k| k.iter().any(|k| k == "lib"))
        {
            vec!["--lib".to_string()]
        } else if kinds
            .as_array()
            .is_some_and(|k| k.iter().any(|k| k == "test"))
        {
            vec!["--test".to_string(), name.clone()]
        } else {
            continue;
        };
        let tests = list_tests(Path::new(executable))?;
        targets.push(Target {
            name,
            select,
            tests,
        });
    }
    Ok(targets)
}

/// The tests a test binary has: `--list --format terse`.
fn list_tests(executable: &Path) -> Result<Vec<String>, String> {
    let out = Command::new(executable)
        .args(["--list", "--format", "terse"])
        .output()
        .map_err(|e| format!("{}: {e}", executable.display()))?;
    if !out.status.success() {
        return Err(format!("{}: --list failed", executable.display()));
    }
    Ok(String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|line| line.strip_suffix(": test"))
        .map(str::to_string)
        .collect())
}

/// What a run keeps of a crate's tests.
pub struct Choice<'a> {
    /// The crate: which models a test is of ([`CrateSpec::models_of_test`]).
    pub spec: &'a CrateSpec,

    /// The crate's models: each chosen or not.
    pub models: &'a IndexMap<String, bool>,

    /// The kinds of check it runs.
    pub checks: &'a [Check],

    /// The dtypes it runs: `f32` runs a model's tests outside the
    /// half-precision targets, a half precision its target
    /// ([`Dtype::half_target`]).
    pub dtypes: &'a [Dtype],

    /// Whether it runs the crate's tests of no model (its fixture checks):
    /// a crate built twice, for models pinned to another backend, runs them
    /// once.
    pub fixtures: bool,

    /// The test paths it keeps, by their prefixes (a family's path, or a
    /// group's: [`Selection::test_prefix`]); none keeps every test.
    pub prefixes: &'a [String],

    /// The crate's families with no model it chooses: their tests of no
    /// model (their fixture checks) do not run, as a crate of none of them
    /// would not be built.
    pub idle_families: &'a [String],
}

impl Choice<'_> {
    /// Whether the run keeps `test`, of target `target`: not a test of a model
    /// it does not choose, of a kind of check it does not run ([`Check::of`]
    /// its segments), a test of a half-precision target without that half
    /// precision ([`Dtype::of_target`]: `--dtypes bf16` runs no `cuda_f16`
    /// test), a model's float32 check without f32, or a test under none of
    /// its [`prefixes`](Self::prefixes). A test of no model (a fixture
    /// check) is kept when the choice runs fixtures, unless its segments name
    /// a kind not run or it is under an [idle
    /// family's](Self::idle_families) path.
    pub fn keeps(
        &self,
        target: &str,
        test: &str,
    ) -> bool {
        let segments: Vec<&str> = test.split("::").collect();
        let of = self.spec.models_of_test(test);
        let of_model = !of.is_empty();
        let dropped = of
            .iter()
            .any(|m| !self.models.get(*m).copied().unwrap_or(false));
        let kind_kept = match Check::of(&segments) {
            Check::Model => !of_model || self.checks.contains(&Check::Model),
            kind => self.checks.contains(&kind),
        };
        !dropped
            && kind_kept
            && Selection::keeps_test(self.prefixes, test)
            && (of_model || (self.fixtures && !self.idle_families.iter().any(|f| under(test, f))))
            && match Dtype::of_target(target) {
                Dtype::F32 => self.dtypes.contains(&Dtype::F32) || !of_model,
                half => self.dtypes.contains(&half),
            }
    }
}

/// Runs `tests` of `target`, one at a time, through `cargo test`, their
/// tolerance report appended to `report`
/// ([`TOLERANCE_REPORT_ENV`](bunsen::support::testing::TOLERANCE_REPORT_ENV)).
pub fn run_tests(
    validation: &Path,
    package: &str,
    features: &[String],
    target: &Target,
    tests: &[String],
    extra: &[String],
    report: &Path,
) -> Result<bool, String> {
    let mut command = cargo_test(validation, package, features);
    command
        .env(TOLERANCE_REPORT_ENV, report)
        .args(&target.select)
        .args(["--", "--exact", "--test-threads", "1"])
        .args(extra)
        .args(tests);
    eprintln!("+ {}", show(&command));
    let status = command.status().map_err(|e| format!("cargo test: {e}"))?;
    Ok(status.success())
}

/// A command, as a shell would read it.
pub fn show(command: &Command) -> String {
    let dir = command
        .get_current_dir()
        .map(PathBuf::from)
        .map(|d| format!("(cd {} && ", d.display()))
        .unwrap_or_default();
    let words: Vec<String> = std::iter::once(command.get_program())
        .chain(command.get_args())
        .map(|w| quote(&w.to_string_lossy()))
        .collect();
    let close = if dir.is_empty() { "" } else { ")" };
    format!("{dir}{}{close}", words.join(" "))
}

fn quote(word: &str) -> String {
    let plain = word
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || "-_./,:=+@".contains(c));
    if plain && !word.is_empty() {
        word.to_string()
    } else {
        format!("'{}'", word.replace('\'', "'\\''"))
    }
}

#[cfg(test)]
mod tests {
    use validate::schedule::ValidationSchedule;

    use super::*;

    /// A crate of one family, `lm_decoder::qwen3`, of `qwen3-0.6b` and
    /// `qwen3-4b`.
    fn spec() -> CrateSpec {
        ValidationSchedule::parse(
            "crates:\n  g:\n    package: g-model-validation\n    families:\n      \
             lm_decoder::qwen3:\n        models:\n          \
             qwen3-0.6b: {size: small, gb: 1, core: true, dtypes: [f32, bf16], varies: a}\n          \
             qwen3-4b: {size: small, gb: 1, core: false, dtypes: [f32], varies: b}\n",
        )
        .unwrap()
        .crates["g"]
            .clone()
    }

    fn models() -> IndexMap<String, bool> {
        [("qwen3-0.6b", true), ("qwen3-4b", false)]
            .into_iter()
            .map(|(m, k)| (m.to_string(), k))
            .collect()
    }

    /// Each rule of `keeps`, one test name at a time.
    #[test]
    fn test_keeps() {
        let models = models();
        let spec = spec();
        let both = Choice {
            spec: &spec,
            models: &models,
            checks: &[Check::Model, Check::Driver],
            dtypes: &[Dtype::F32],
            fixtures: true,
            prefixes: &[],
            idle_families: &[],
        };
        assert!(both.keeps("lib", "lm_decoder::qwen3::greedy::qwen3_0_6b"));
        assert!(!both.keeps("lib", "lm_decoder::qwen3::greedy::qwen3_4b"));
        assert!(!both.keeps(
            "lib",
            "lm_decoder::qwen3::cross::qwen3_4b::tracks_the_reference"
        ));
        assert!(both.keeps("lib", "lm_decoder::qwen3::tests::test_fixture_integrity"));
        assert!(both.keeps("lib", "lm_decoder::qwen3::speech::driver::qwen3_0_6b"));
        assert!(!both.keeps("cuda_bf16", "lm_decoder::qwen3::bf16::qwen3_0_6b"));
        assert!(!both.keeps("cuda_f16", "lm_decoder::qwen3::f16::qwen3_0_6b"));
        // A segment is whole: `qwen3_0_6b_x` is not `qwen3_0_6b`'s; and a
        // model's segment counts below its family's path alone.
        assert!(both.keeps("lib", "lm_decoder::qwen3::greedy::qwen3_4b_x"));
        assert!(both.keeps("lib", "other::family::greedy::qwen3_4b"));

        let drivers = Choice {
            checks: &[Check::Driver],
            ..both
        };
        assert!(!drivers.keeps("lib", "lm_decoder::qwen3::greedy::qwen3_0_6b"));
        assert!(drivers.keeps("lib", "lm_decoder::qwen3::speech::driver::qwen3_0_6b"));
        assert!(!drivers.keeps("lib", "lm_decoder::qwen3::speech::driver::qwen3_4b"));
        assert!(drivers.keeps("lib", "lm_decoder::qwen3::tests::test_fixture_integrity"));

        let model_checks = Choice {
            checks: &[Check::Model],
            dtypes: &[Dtype::F32, Dtype::Bf16],
            ..drivers
        };
        assert!(model_checks.keeps("lib", "lm_decoder::qwen3::greedy::qwen3_0_6b"));
        assert!(!model_checks.keeps("lib", "lm_decoder::qwen3::speech::driver::qwen3_0_6b"));
        assert!(model_checks.keeps("cuda_bf16", "lm_decoder::qwen3::bf16::qwen3_0_6b"));
        assert!(!model_checks.keeps("cuda_f16", "lm_decoder::qwen3::f16::qwen3_0_6b"));

        // bf16 alone: a model's float32 checks are dropped, its fixtures
        // kept, and no f16 check runs.
        let bf16_alone = Choice {
            dtypes: &[Dtype::Bf16],
            ..model_checks
        };
        assert!(!bf16_alone.keeps("lib", "lm_decoder::qwen3::greedy::qwen3_0_6b"));
        assert!(bf16_alone.keeps("lib", "lm_decoder::qwen3::tests::test_fixture_integrity"));
        assert!(bf16_alone.keeps("cuda_bf16", "lm_decoder::qwen3::bf16::qwen3_0_6b"));
        assert!(!bf16_alone.keeps("cuda_f16", "lm_decoder::qwen3::f16::qwen3_0_6b"));

        // f16 alone: the f16 checks, and no bf16 one.
        let f16_alone = Choice {
            dtypes: &[Dtype::F16],
            ..model_checks
        };
        assert!(f16_alone.keeps("cuda_f16", "lm_decoder::qwen3::f16::qwen3_0_6b"));
        assert!(!f16_alone.keeps("cuda_bf16", "lm_decoder::qwen3::bf16::qwen3_0_6b"));
        assert!(!f16_alone.keeps("lib", "lm_decoder::qwen3::greedy::qwen3_0_6b"));

        // `load` and `smoke` tests are their kinds, not model checks.
        let large = Choice {
            checks: &[Check::Load, Check::Smoke],
            ..both
        };
        assert!(large.keeps("lib", "lm_decoder::qwen3::load::qwen3_0_6b"));
        assert!(large.keeps("lib", "lm_decoder::qwen3::smoke::qwen3_0_6b::decodes"));
        assert!(!large.keeps("lib", "lm_decoder::qwen3::greedy::qwen3_0_6b"));
        assert!(!large.keeps("lib", "lm_decoder::qwen3::speech::driver::qwen3_0_6b"));
        assert!(!both.keeps("lib", "lm_decoder::qwen3::load::qwen3_0_6b"));
        assert!(!both.keeps("lib", "lm_decoder::qwen3::smoke::qwen3_0_6b"));
        assert!(large.keeps("lib", "lm_decoder::qwen3::tests::test_fixture_integrity"));

        // So are `header` tests.
        let header = Choice {
            checks: &[Check::Header],
            ..both
        };
        assert!(header.keeps("lib", "lm_decoder::qwen3::header::qwen3_235b_a22b"));
        assert!(!header.keeps("lib", "lm_decoder::qwen3::load::qwen3_0_6b"));
        assert!(!large.keeps("lib", "lm_decoder::qwen3::header::qwen3_235b_a22b"));
        assert!(!both.keeps("lib", "lm_decoder::qwen3::header::qwen3_235b_a22b"));

        // A second build of the crate runs no fixture check.
        let second = Choice {
            fixtures: false,
            ..both
        };
        assert!(second.keeps("lib", "lm_decoder::qwen3::greedy::qwen3_0_6b"));
        assert!(!second.keeps("lib", "lm_decoder::qwen3::tests::test_fixture_integrity"));

        // A selection's prefixes keep the tests under them alone, fixtures
        // too; a prefix is whole segments.
        let prefixes = ["lm_decoder::qwen3".to_string()];
        let family = Choice {
            prefixes: &prefixes,
            ..both
        };
        assert!(family.keeps("lib", "lm_decoder::qwen3::greedy::qwen3_0_6b"));
        assert!(family.keeps(
            "lib",
            "lm_decoder::qwen3::support::tests::test_fixture_integrity"
        ));
        assert!(!family.keeps(
            "lib",
            "lm_decoder::gemma::support::tests::test_fixture_integrity"
        ));
        assert!(!family.keeps("lib", "lm_decoder::qwen3_5::support::tests::test_rows"));

        // An idle family's fixture checks do not run; a crate's own do.
        let idle = ["lm_decoder::gemma".to_string()];
        let busy = Choice {
            idle_families: &idle,
            ..both
        };
        assert!(!busy.keeps(
            "lib",
            "lm_decoder::gemma::support::tests::test_fixture_integrity"
        ));
        assert!(busy.keeps(
            "lib",
            "lm_decoder::qwen3::support::tests::test_fixture_integrity"
        ));
        assert!(busy.keeps("lib", "tests::test_fixture_integrity"));
    }

    #[test]
    fn test_show() {
        let mut command = Command::new("cargo");
        command
            .current_dir("/v")
            .args(["test", "--", "a::b", "it's"]);
        assert_eq!(show(&command), "(cd /v && cargo test -- a::b 'it'\\''s')");
    }
}
