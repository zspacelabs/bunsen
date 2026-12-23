//! `cargo timing`: the driver. `run` chooses the models as `cargo validate`
//! does and builds the runner for the backend; `compare` sets two runs side
//! by side. See the library's docs for what is timed.

use std::{
    path::PathBuf,
    process::{
        Command,
        ExitCode,
    },
    time::{
        SystemTime,
        UNIX_EPOCH,
    },
};

use clap::{
    Parser,
    Subcommand,
};
use validate::{
    profile,
    profile::{
        Backend,
        Selection,
    },
    schedule::{
        DtypeSelector,
        ValidationSchedule,
    },
    validation_dir,
};

/// The families whose models the runner can time, by their name (their test
/// path's family level): those whose kit has a `TimedDecode`: every
/// `CachedLm`, Whisper, Voxtral, ZONOS3's language model, Qwen3-TTS and
/// `VoxCPM`.
const TIMED: &[&str] = &[
    "qwen3",
    "qwen3_5",
    "gemma",
    "nanochat",
    "whisper",
    "voxtral",
    "zonos3",
    "qwen3_tts",
    "voxcpm",
];

/// A family's name: its test path's family level (`qwen3` of
/// `lm_decoder::qwen3`).
fn family_name(family: &str) -> &str {
    family.split("::").nth(1).unwrap_or(family)
}

/// Times bunsen's decodes on the validation catalog's checkpoints.
#[derive(Parser)]
#[command(name = "timing")]
struct Cli {
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Times the models a profile chooses, on one backend, in each dtype.
    Run {
        /// A profile's name in `validation/profiles/`, or a path to one.
        #[arg(long, env = "BUNSEN_VALIDATE_PROFILE", default_value = "small-core")]
        profile: String,

        /// Only what this test-path prefix selects: a crate, a group, a family
        /// or a row, `generation::lm_decoder::qwen3::qwen3_0_6b` (repeatable).
        #[arg(long = "select")]
        selections: Vec<String>,

        /// Only this model, as `models.yml` names it (repeatable).
        #[arg(long = "model")]
        models: Vec<String>,

        /// The backend; else the profile's, else `wgpu`.
        #[arg(long, value_enum)]
        backend: Option<Backend>,

        /// Over the profile's: `f32`, `bf16`, `f16`, or `half`, each model's
        /// stored half precision (the half precisions on cuda alone).
        #[arg(long, value_enum, value_delimiter = ',')]
        dtypes: Option<Vec<DtypeSelector>>,

        /// Build the runner with burn's fusion.
        #[arg(long)]
        fusion: bool,

        /// Build the runner with burn's autotune.
        #[arg(long)]
        autotune: bool,

        /// The CPUs the runner runs on (`taskset -c`'s list, `0-3`); it is
        /// built unpinned first. Keeping the host's threads inside one L3
        /// domain (a Zen core complex) keeps a decode out of a slow mode of
        /// thread placement, as much as 1.8x on a Threadripper.
        #[arg(long)]
        cpus: Option<String>,

        /// The JSON-lines file the records go to; else
        /// `validation/target/timing/{unix time}.jsonl`.
        #[arg(long)]
        out: Option<PathBuf>,

        /// The records' label; else the commit (`git describe --always
        /// --dirty`).
        #[arg(long)]
        label: Option<String>,

        /// Passed on to the runner: `--rows`, `--prefill`, `--steps`,
        /// `--prefill-reps`, `--buckets`, `--storage`.
        #[arg(last = true)]
        runner_args: Vec<String>,
    },

    /// Two runs' records side by side (`b / a`: above 1 is slower in `b`).
    Compare { a: PathBuf, b: PathBuf },
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(code) => code,
        Err(err) => {
            eprintln!("timing: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<ExitCode, String> {
    match cli.command {
        Cmd::Compare { a, b } => {
            let (a, b) = (
                timing::compare::read_run(&a)?,
                timing::compare::read_run(&b)?,
            );
            timing::compare::print_compare(&a, &b);
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Run {
            profile: profile_name,
            selections,
            models,
            backend,
            dtypes,
            fusion,
            autotune,
            cpus,
            out,
            label,
            runner_args,
        } => {
            let validation = validation_dir();
            let schedule = ValidationSchedule::load(&validation.join("models.yml"))?;
            let profile = profile::load(&profile_name, &validation.join("profiles"))?;
            let backend = backend.or(profile.backend).unwrap_or(Backend::Wgpu);
            let dtypes = dtypes.map_or_else(|| profile.dtypes(), |d| DtypeSelector::expand(&d));
            let out = out.unwrap_or_else(|| {
                let unix = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map_or(0, |d| d.as_secs());
                validation.join(format!("target/timing/{unix}.jsonl"))
            });
            let label = label.unwrap_or_else(|| describe(&validation));

            let selections = selections
                .iter()
                .map(|s| Selection::parse(s))
                .collect::<Result<Vec<_>, _>>()?;
            Selection::check(&selections, &schedule)?;
            let chosen = profile::choose(&schedule, &profile, &selections, &dtypes);
            let mut code = ExitCode::SUCCESS;
            for dtype in dtypes {
                if dtype.is_half() && backend != Backend::Cuda {
                    eprintln!(
                        "timing: {} on cuda alone; skipped on {backend:?}",
                        dtype.name()
                    );
                    continue;
                }
                let mut rows: Vec<String> = Vec::new();
                let mut untimed: Vec<&str> = Vec::new();
                for (krate, picks) in &chosen {
                    for (model, keep) in picks {
                        let (family, spec) = schedule.crates[krate]
                            .model(model)
                            .expect("a chosen model is the schedule's");
                        let family = family_name(family);
                        if !*keep {
                            continue;
                        }
                        if !TIMED.contains(&family) {
                            if !untimed.contains(&family) {
                                untimed.push(family);
                            }
                            continue;
                        }
                        if (models.is_empty() || models.contains(model))
                            && spec.dtypes.contains(&dtype)
                        {
                            rows.push(format!("{family}:{model}"));
                        }
                    }
                }
                if !untimed.is_empty() {
                    eprintln!("timing: no timing adapter yet for {untimed:?}; skipped");
                }
                if rows.is_empty() {
                    eprintln!(
                        "timing: the profile chooses no timed model in {}",
                        dtype.name()
                    );
                    continue;
                }
                let mut features: Vec<&str> = backend.feature().into_iter().collect();
                if fusion {
                    features.push("fusion");
                }
                if autotune {
                    features.push("autotune");
                }
                let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
                let runner = |command: &mut Command, verb: &str| {
                    command.current_dir(&validation).args([
                        verb,
                        "-q",
                        "--profile",
                        "validate",
                        "-p",
                        "timing",
                        "--bin",
                        "timing-runner",
                    ]);
                    if !features.is_empty() {
                        command.args(["--features", &features.join(",")]);
                    }
                };
                let mut command = match &cpus {
                    Some(cpus) => {
                        // Built on every CPU first; only the run is pinned.
                        let mut build = Command::new(&cargo);
                        runner(&mut build, "build");
                        let built = build
                            .status()
                            .map_err(|e| format!("build the timing runner: {e}"))?;
                        if !built.success() {
                            return Err("the timing runner did not build".to_string());
                        }
                        let mut taskset = Command::new("taskset");
                        taskset.args(["-c", cpus]).arg(&cargo);
                        taskset
                    }
                    None => Command::new(&cargo),
                };
                runner(&mut command, "run");
                command.arg("--");
                for row in &rows {
                    command.args(["--row", row]);
                }
                command
                    .args(["--dtype", dtype.name(), "--label", &label])
                    .arg("--out")
                    .arg(&out)
                    .args(&runner_args);
                eprintln!(
                    "timing: {} in {} -> {}",
                    rows.join(" "),
                    dtype.name(),
                    out.display()
                );
                let status = command
                    .status()
                    .map_err(|e| format!("run the timing runner: {e}"))?;
                if !status.success() {
                    code = ExitCode::FAILURE;
                }
            }
            Ok(code)
        }
    }
}

/// `git describe --always --dirty` of the checkout, or `unknown`.
fn describe(validation: &std::path::Path) -> String {
    Command::new("git")
        .current_dir(validation)
        .args(["describe", "--always", "--dirty"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".to_string())
}
