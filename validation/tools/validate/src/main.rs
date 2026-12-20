//! Runs the validation crates under a profile: the models it chooses, their
//! tests alone.
//!
//! ```sh
//! cd validation
//! cargo validate list  [--profile P] [--select S]...
//! cargo validate run   [--profile P] [--select S]... [--backend B] [--dtypes D,...] [--dry-run] [--nextest] [-- TEST_ARGS]
//! cargo validate check [--select S]... [--reference] [--cuda]
//! ```
//!
//! `models.yml` is the validation schedule: each crate (a problem:
//! `generation`, `asr`), its families by their test path (`lm_decoder::qwen3`:
//! the group, the model type the family's kit builds, then the family), and
//! every model a family checks, with its size, whether it is a representative
//! (`core`), what it varies, and the dtypes it is checked in. A test's path
//! carries the levels (`lm_decoder::qwen3::greedy::qwen3_0_6b` in
//! `generation`), and `--select` chooses by any prefix of them: a crate, a
//! group, a family, or a row (`generation::lm_decoder::qwen3::qwen3_0_6b`). A
//! profile (`profiles/<name>.yml`, or a path) chooses models from it:
//!
//! ```yaml
//! extends: medium-core          # a profile, or a list of them, whose choice this adds to
//! include: [{size: medium, core: true}, {crate: generation, model: qwen3-1.7b}]
//! deny:    [{family: voxtral}]  # removed from everything included, extended ones too
//! dtypes:  [f32, half]          # of f32, bf16, f16, half (each row's); halves on cuda alone; default [f32]
//! checks:  [driver]             # of `model`, `driver`, `load`, `smoke`, `header`; default [model, driver]
//! backend: cuda                 # the default for --backend
//! ```
//!
//! A model lists the dtypes it is checked in: `f32`, and the half precision
//! its checkpoint stores, `bf16` (the LM rows) or `f16` (the Ultralytics
//! rows). A half precision's checks are a test target of their own,
//! `cuda_bf16` or `cuda_f16`, built and run on cuda alone. A profile's or
//! a run's `dtypes` may say `half`, each model's stored half precision: both
//! `bf16` and `f16`, which a model's own `dtypes` narrows to its one.
//!
//! A selector matches a model when every key it has does: `crate`, `group`,
//! `family`, `model`, `size` (one or a list), `core`, and `backend` (the
//! model's pin). The
//! profile is `--profile`, else `BUNSEN_VALIDATE_PROFILE`, else `small-core`.
//!
//! A test's kind of check is a segment of its path: a *driver* check has a
//! `driver` segment (a stream driver held to the same model's one-shot
//! decode); a *load* check a `load` one (the whole checkpoint mapped onto the
//! module in RAM, no forward); a *smoke* check a `smoke` one (a bounded
//! forward or decode of a few tokens, the full check of a model too large to
//! check whole); a *header* check a `header` one (the checkpoint mapped onto
//! the module from its shards' headers alone, nothing loaded, for a model too
//! large for RAM). Every other test of a model is a *model* check. `checks:
//! [driver]` runs the chosen models' driver checks alone, and builds no ONNX
//! reference, which only a model check needs. A profile chooses a model only
//! when the model has a kind of check the profile runs.
//!
//! A model may pin the backend it is checked on (`backend: flex` in
//! `models.yml`: the CPU, in f32, for a model too large for a card) and list
//! the kinds its tests have (`checks: [load, smoke]`). A run builds a crate
//! once per backend its chosen models are checked on: a model pinned to
//! `flex` builds without a backend feature whatever the run's, in the same
//! run as the crate's other models on the run's backend.
//!
//! `run` builds each crate with a chosen model (`cargo test --no-run`,
//! under the `validate` cargo profile: release's optimization, with debug
//! assertions) with the crate's `features`, a family's `reference` feature
//! when a chosen model of it has model checks that need it, and the backend's;
//! lists each test target's tests; and runs the chosen ones, one at a time,
//! through `cargo test -- --exact`. A test of a model has the model's id in its
//! path (`qwen3-0.6b` is the segment `qwen3_0_6b`); the run drops the tests of
//! every model not chosen, the `cuda_bf16` targets without `bf16`, the
//! `cuda_f16` targets without `f16`, and without `f32` every other test of
//! a model: `--dtypes bf16` runs the bf16 checks alone, `--dtypes f16` the
//! f16 checks alone, and `--dtypes half` both.
//! Tests of no model (the fixture checks) run with their crate. `--nextest`
//! runs the same choice through `cargo nextest` instead, under its
//! `validate` profile (`.config/nextest.toml`), a process per test.
//!
//! A `cargo test` run builds every crate first, then runs the targets, and
//! prints a progress line to stderr after each build and each target, all
//! starting `[validate] ` ([`progress`]): the tests run of those chosen, the
//! time elapsed, and an estimate of the time left from the earlier runs'
//! times, kept in `target/validate/timings.json`.
//!
//! Every run asks the tests for a tolerance report and folds it into the
//! tolerance ledger, `validation/tolerances.yml`, after each `cargo test`
//! ([`validate::ledger`]): each named tolerance's worst measurement, by
//! family, name, and backend and dtype.
//!
//! The checkpoints are fetched by the tests into the weights cache
//! (`BUNSEN_CACHE_DIR`, or the user's cache directory);
//! `BUNSEN_VALIDATE_OFFLINE=1` forbids it.
//!
//! `check` builds and lists the crates' tests (without their ONNX references
//! unless `--reference`) and checks the validation schedule against them: every
//! model has a test, every test of a model is under its family's test path,
//! each family's path is its kit's group and name ([`validate::families`]),
//! and a model with a test in a half precision's target lists that half
//! precision (with `--cuda`, which builds those targets, a model that lists
//! one has a test there too). It then warns of the
//! tolerance ledger: a tolerance with no measurement, one more than ten
//! times its worst, one measured over its bound, and a record of a
//! tolerance no crate names.

use std::{
    process::{
        Command,
        ExitCode,
    },
    time::Instant,
};

use bunsen::support::testing::{
    TOLERANCE_REPORT_ENV,
    ToleranceReportEntry,
};
use clap::{
    Parser,
    Subcommand,
};
use indexmap::IndexMap;
use validate::{
    families,
    ledger::{
        LEDGER_FILE,
        ToleranceInventory,
        ToleranceLedger,
        today,
    },
    profile,
    profile::{
        Backend,
        Check,
        Profile,
        Selection,
    },
    schedule::{
        CrateSpec,
        Dtype,
        DtypeSelector,
        ValidationSchedule,
        under,
    },
    validation_dir,
};
use validation_support::segment;

use crate::{
    progress::{
        Progress,
        Timings,
    },
    run::{
        Choice,
        Target,
    },
};

pub mod progress;
mod run;

/// Runs the validation crates under a profile: the models it chooses, their
/// tests alone.
#[derive(Parser)]
#[command(name = "validate")]
struct Cli {
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// What a profile chooses, crate by crate, and what it fetches.
    List {
        #[command(flatten)]
        select: Select,
    },

    /// Builds the chosen models' crates and runs their tests.
    Run {
        #[command(flatten)]
        select: Select,

        /// The backend; else the profile's, else `wgpu`.
        #[arg(long, value_enum)]
        backend: Option<Backend>,

        /// Over the profile's: `f32`, `bf16`, `f16`, or `half`, each model's
        /// stored half precision (the half precisions on cuda alone).
        #[arg(long, value_enum, value_delimiter = ',')]
        dtypes: Option<Vec<DtypeSelector>>,

        /// Build and list, print what would run, and run nothing.
        #[arg(long)]
        dry_run: bool,

        /// Run through `cargo nextest`, a process per test.
        #[arg(long)]
        nextest: bool,

        /// Passed on to the test binaries (to nextest, with `--nextest`).
        #[arg(last = true)]
        test_args: Vec<String>,
    },

    /// Checks the validation schedule against the crates' tests: every model
    /// has one; and warns of the tolerance ledger.
    Check {
        /// Only what this test-path prefix selects: a crate, a group, a family
        /// (repeatable).
        #[arg(long = "select")]
        selections: Vec<String>,

        /// Build the ONNX references too (Voxtral's export is 19.4 GB).
        #[arg(long)]
        reference: bool,

        /// Build with `cuda` too, which the half-precision test binaries
        /// (`cuda_bf16`, `cuda_f16`) need: without it, a model checked in a
        /// half precision alone is reported, not failed.
        #[arg(long)]
        cuda: bool,
    },
}

#[derive(clap::Args)]
struct Select {
    /// A profile's name in `validation/profiles/`, or a path to one.
    #[arg(long, env = "BUNSEN_VALIDATE_PROFILE", default_value = "small-core")]
    profile: String,

    /// Only what this test-path prefix selects: a crate, a group, a family
    /// or a row, `generation::lm_decoder::qwen3::qwen3_0_6b` (repeatable).
    #[arg(long = "select")]
    selections: Vec<String>,
}

impl Select {
    /// Its selections, read and checked against `schedule`.
    fn selections(
        &self,
        schedule: &ValidationSchedule,
    ) -> Result<Vec<Selection>, String> {
        selections(&self.selections, schedule)
    }
}

/// `texts` as selections, each checked against `schedule`.
fn selections(
    texts: &[String],
    schedule: &ValidationSchedule,
) -> Result<Vec<Selection>, String> {
    let selections = texts
        .iter()
        .map(|t| Selection::parse(t))
        .collect::<Result<Vec<_>, _>>()?;
    Selection::check(&selections, schedule)?;
    Ok(selections)
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("validate: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<ExitCode, String> {
    let validation = validation_dir();
    let schedule = ValidationSchedule::load(&validation.join("models.yml"))?;
    match cli.command {
        Cmd::List { select } => {
            let profile = profile::load(&select.profile, &validation.join("profiles"))?;
            let selections = select.selections(&schedule)?;
            list(&schedule, &profile, &select.profile, &selections);
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Run {
            select,
            backend,
            dtypes,
            dry_run,
            nextest,
            test_args,
        } => {
            let profile = profile::load(&select.profile, &validation.join("profiles"))?;
            let selections = select.selections(&schedule)?;
            let backend = backend.or(profile.backend).unwrap_or(Backend::Wgpu);
            let mut dtypes = dtypes.map_or_else(|| profile.dtypes(), |d| DtypeSelector::expand(&d));
            if backend != Backend::Cuda && dtypes.iter().any(|d| d.is_half()) {
                let halves: Vec<&str> = dtypes
                    .iter()
                    .filter(|d| d.is_half())
                    .map(|d| d.name())
                    .collect();
                eprintln!(
                    "{} checks run on cuda alone; dropping them on {backend:?}",
                    halves.join(", ")
                );
                dtypes.retain(|d| !d.is_half());
            }
            let plan = Plan::new(&schedule, &profile, &selections, backend, &dtypes);
            if plan.crates.is_empty() {
                return Err("the profile chooses no model".into());
            }
            let ledger = LedgerFold::new(&validation, &schedule);
            if nextest {
                plan.nextest(&validation, dry_run, &test_args, &ledger)
            } else {
                plan.cargo_test(&validation, dry_run, &test_args, &ledger)
            }
        }
        Cmd::Check {
            selections: texts,
            reference,
            cuda,
        } => {
            let selections = selections(&texts, &schedule)?;
            check(&schedule, &validation, &selections, reference, cuda)
        }
    }
}

fn check_names(checks: &[Check]) -> Vec<&'static str> {
    let mut names: Vec<&str> = checks.iter().map(|c| c.name()).collect();
    names.sort();
    names.dedup();
    names
}

fn list(
    schedule: &ValidationSchedule,
    profile: &Profile,
    profile_name: &str,
    selections: &[Selection],
) {
    let chosen = profile::choose(schedule, profile, selections, &profile.dtypes());
    println!(
        "profile {}; dtypes {:?}; checks {:?}",
        profile_name,
        profile
            .dtypes()
            .iter()
            .map(|d| d.name())
            .collect::<Vec<_>>(),
        check_names(&profile.checks())
    );
    let mut total = 0.0;
    for (krate, models) in &chosen {
        println!("\n{krate}");
        let mut last_family = "";
        for (model, keep) in models {
            let (family, m) = schedule.crates[krate]
                .model(model)
                .expect("a chosen model is the schedule's");
            if family != last_family {
                println!("  {family}");
                last_family = family;
            }
            if *keep {
                total += m.gb;
            }
            println!(
                "    {} {model:42} {:6} {} {:9} {:5.1} GB  {:5} {:13} {}",
                if *keep { "+" } else { "-" },
                m.size.name(),
                if m.core { "core" } else { "    " },
                m.dtypes
                    .iter()
                    .map(|d| d.name())
                    .collect::<Vec<_>>()
                    .join(","),
                m.gb,
                m.backend.map_or("", Backend::name),
                check_names(&m.checks()).join(","),
                m.varies
            );
        }
    }
    println!("\nchosen: {total:.1} GB on a cold cache");
}

/// One build of a crate in a run: its models checked on one backend.
struct PlanCrate {
    /// The crate's schedule: which models a test is of.
    spec: CrateSpec,
    package: String,
    backend: Backend,
    features: Vec<String>,
    /// Every model of the crate; chosen when chosen and checked on this
    /// build's backend.
    models: IndexMap<String, bool>,
    /// Whether this build runs the crate's tests of no model: its first.
    fixtures: bool,
    /// The test paths it keeps, by prefix ([`Selection::prefixes`]); none
    /// keeps every test.
    prefixes: Vec<String>,
    /// The crate's families with no model chosen (on any backend), whose
    /// fixture checks it does not run.
    idle_families: Vec<String>,
}

/// One `cargo test` of a run: a target of a build, its chosen tests alone.
struct Step<'a> {
    build: &'a PlanCrate,
    target: Target,
}

impl Step<'_> {
    /// Its tests' keys in the [`Timings`].
    fn keys(&self) -> Vec<String> {
        self.target
            .tests
            .iter()
            .map(|t| {
                progress::test_key(
                    self.build.backend.name(),
                    &self.build.package,
                    &self.target.name,
                    t,
                )
            })
            .collect()
    }
}

/// A run: the crates with a chosen model, each with its features.
struct Plan {
    crates: Vec<PlanCrate>,
    checks: Vec<Check>,
    /// The dtypes it runs, `half` expanded.
    dtypes: Vec<Dtype>,
}

impl Plan {
    fn new(
        schedule: &ValidationSchedule,
        profile: &Profile,
        selections: &[Selection],
        backend: Backend,
        dtypes: &[Dtype],
    ) -> Plan {
        let checks = profile.checks();
        let mut builds = Vec::new();
        for (krate, models) in profile::choose(schedule, profile, selections, dtypes) {
            let spec = &schedule.crates[&krate];
            let model = |m: &str| spec.model(m).expect("a chosen model is the schedule's");
            // The families with no chosen model, on any backend: their fixture
            // checks are not run.
            let idle_families: Vec<String> = spec
                .families
                .iter()
                .filter(|(_, f)| !f.models.keys().any(|m| models[m]))
                .map(|(path, _)| path.clone())
                .collect();
            // The backends its chosen models are checked on, the run's first.
            let mut backends: Vec<Backend> = models
                .iter()
                .filter(|(_, keep)| **keep)
                .map(|(m, _)| model(m).1.backend_in(backend))
                .collect();
            backends.sort_by_key(|b| *b != backend);
            backends.dedup();
            // A crate with no chosen model is left out, its fixture checks too
            // (`cargo make check-validation` runs those).
            for (i, &on) in backends.iter().enumerate() {
                let models: IndexMap<String, bool> = models
                    .iter()
                    .map(|(m, keep)| (m.clone(), *keep && model(m).1.backend_in(backend) == on))
                    .collect();
                let mut features = spec.features.clone();
                // Only a model check needs a reference: each family's whose
                // chosen models need it.
                if checks.contains(&Check::Model) {
                    for (m, _) in models.iter().filter(|(_, keep)| **keep) {
                        let (family, m) = model(m);
                        if let (true, Some(reference)) =
                            (m.reference, &spec.families[family].reference)
                            && !features.contains(reference)
                        {
                            features.push(reference.clone());
                        }
                    }
                }
                // `flex` is the CPU, which every build has: no backend feature.
                features.extend(on.feature().map(str::to_string));
                builds.push(PlanCrate {
                    spec: spec.clone(),
                    package: spec.package.clone(),
                    backend: on,
                    features,
                    models,
                    fixtures: i == 0,
                    prefixes: Selection::prefixes(selections, &krate, spec),
                    idle_families: idle_families.clone(),
                });
            }
        }
        Plan {
            crates: builds,
            checks,
            dtypes: dtypes.to_vec(),
        }
    }

    /// The dtypes a build on `backend` runs: the half precisions on cuda
    /// alone.
    fn dtypes_on(
        &self,
        backend: Backend,
    ) -> Vec<Dtype> {
        self.dtypes
            .iter()
            .copied()
            .filter(|d| !d.is_half() || backend == Backend::Cuda)
            .collect()
    }

    /// Builds and lists every crate, then runs the chosen tests target by
    /// target, with a [`progress`] line after each.
    fn cargo_test(
        &self,
        validation: &std::path::Path,
        dry_run: bool,
        test_args: &[String],
        ledger: &LedgerFold,
    ) -> Result<ExitCode, String> {
        let begun = Instant::now();
        let mut steps: Vec<Step> = Vec::new();
        for (i, c) in self.crates.iter().enumerate() {
            let dtypes = self.dtypes_on(c.backend);
            let choice = Choice {
                spec: &c.spec,
                models: &c.models,
                checks: &self.checks,
                dtypes: &dtypes,
                fixtures: c.fixtures,
                prefixes: &c.prefixes,
                idle_families: &c.idle_families,
            };
            let build = Instant::now();
            let targets = run::build_and_list(validation, &c.package, &c.features)?;
            eprintln!(
                "{}",
                progress::build_line(
                    i + 1,
                    self.crates.len(),
                    &c.package,
                    c.backend.name(),
                    build.elapsed(),
                    begun.elapsed()
                )
            );
            for mut target in targets {
                target.tests.retain(|t| choice.keeps(&target.name, t));
                if !target.tests.is_empty() {
                    steps.push(Step { build: c, target });
                }
            }
        }
        let ran: usize = steps.iter().map(|s| s.target.tests.len()).sum();

        let timings_path = Timings::path(validation);
        let mut timings = Timings::load(&timings_path);
        let mut progress = Progress::new(
            steps
                .iter()
                .map(|s| s.keys().iter().map(|k| timings.get(k)).collect())
                .collect(),
        );
        if dry_run {
            for s in &steps {
                println!("{} {}:", s.build.package, s.target.select.join(" "));
                for t in &s.target.tests {
                    println!("  {t}");
                }
            }
            println!("\n{ran} tests chosen");
            eprintln!("{}", progress.start_line("dry run", begun.elapsed()));
            return Ok(ExitCode::SUCCESS);
        }

        eprintln!("{}", progress.start_line("start", begun.elapsed()));
        let mut failed = Vec::new();
        let mut unsaved = false;
        for s in &steps {
            let c = s.build;
            let started = Instant::now();
            ledger.start()?;
            let ok = run::run_tests(
                validation,
                &c.package,
                &c.features,
                &s.target,
                &s.target.tests,
                test_args,
                &ledger.report,
            )?;
            ledger.fold()?;
            let took = started.elapsed();
            let label = format!(
                "{} {} on {}",
                c.package,
                s.target.select.join(" "),
                c.backend.name()
            );
            if ok {
                // Saved after each target, so an interrupted run still counts.
                timings.record(&s.keys(), took.as_secs_f64());
                if let Err(e) = timings.save(&timings_path)
                    && !unsaved
                {
                    eprintln!("validate: the timings are not saved: {e}");
                    unsaved = true;
                }
            } else {
                failed.push(format!("{} {}", c.package, s.target.select.join(" ")));
            }
            eprintln!(
                "{}",
                progress.target_done(&label, ok, took, begun.elapsed())
            );
        }
        eprintln!("{}", progress.done_line(failed.len(), begun.elapsed()));
        eprintln!("\n{ran} tests run; {} targets failed", failed.len());
        for f in &failed {
            eprintln!("  FAILED: {f}");
        }
        Ok(if failed.is_empty() {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        })
    }

    /// The same choice as a nextest filterset, over the builds on `backend`.
    fn nextest_filter(
        &self,
        backend: Backend,
    ) -> String {
        // `models`' tests, by their segments below their families' paths
        // ([`CrateSpec::models_of_test`]).
        let segments = |spec: &CrateSpec, models: Vec<&String>| {
            let mut by_family: IndexMap<&str, Vec<String>> = IndexMap::new();
            for m in models {
                if let Some((family, _)) = spec.model(m) {
                    by_family.entry(family).or_default().push(segment(m));
                }
            }
            let parts: Vec<String> = by_family
                .iter()
                .map(|(family, names)| format!("^{family}::(.*::)?({})(::|$)", names.join("|")))
                .collect();
            format!("({})", parts.join("|"))
        };
        let kinds: Vec<&str> = Check::SEGMENTED.iter().map(|k| k.name()).collect();
        let segmented = format!("(^|::)({})(::|$)", kinds.join("|"));
        self.crates
            .iter()
            .filter(|c| c.backend == backend)
            .map(|c| {
                let mut expr = format!("package({})", c.package);
                if !c.prefixes.is_empty() {
                    expr += &format!(" & test(/^({})(::|$)/)", c.prefixes.join("|"));
                }
                if !c.idle_families.is_empty() {
                    expr += &format!(" - test(/^({})(::|$)/)", c.idle_families.join("|"));
                }
                let dropped: Vec<&String> = c
                    .models
                    .iter()
                    .filter(|(_, k)| !**k)
                    .map(|(m, _)| m)
                    .collect();
                if !dropped.is_empty() {
                    expr += &format!(" - test(/{}/)", segments(&c.spec, dropped));
                }
                if !c.fixtures {
                    expr += &format!(
                        " - (all() - test(/{}/))",
                        segments(&c.spec, c.models.keys().collect())
                    );
                }
                if !self.checks.contains(&Check::Model) {
                    expr += &format!(
                        " - (test(/{}/) - test(/{segmented}/))",
                        segments(&c.spec, c.models.keys().collect())
                    );
                }
                for kind in Check::SEGMENTED {
                    if !self.checks.contains(&kind) {
                        expr += &format!(" - test(/(^|::){}(::|$)/)", kind.name());
                    }
                }
                let dtypes = self.dtypes_on(c.backend);
                if !dtypes.contains(&Dtype::F32) {
                    let halves: String = Dtype::HALVES
                        .iter()
                        .filter_map(|d| d.half_target())
                        .map(|t| format!(" - binary({t})"))
                        .collect();
                    expr += &format!(
                        " - (test(/{}/){halves})",
                        segments(&c.spec, c.models.keys().collect())
                    );
                }
                for half in Dtype::HALVES {
                    if let (false, Some(target)) = (dtypes.contains(&half), half.half_target()) {
                        expr += &format!(" - binary({target})");
                    }
                }
                format!("({expr})")
            })
            .collect::<Vec<_>>()
            .join(" | ")
    }

    /// The backends of the run's builds, each once, in order.
    fn backends(&self) -> Vec<Backend> {
        let mut backends: Vec<Backend> = Vec::new();
        for c in &self.crates {
            if !backends.contains(&c.backend) {
                backends.push(c.backend);
            }
        }
        backends
    }

    /// Runs the plan through `cargo nextest`, one invocation per backend.
    fn nextest(
        &self,
        validation: &std::path::Path,
        dry_run: bool,
        test_args: &[String],
        ledger: &LedgerFold,
    ) -> Result<ExitCode, String> {
        let mut failed = false;
        for backend in self.backends() {
            let builds: Vec<&PlanCrate> = self
                .crates
                .iter()
                .filter(|c| c.backend == backend)
                .collect();
            let features: Vec<String> = builds
                .iter()
                .flat_map(|c| c.features.iter().map(move |f| format!("{}/{f}", c.package)))
                .collect();
            let mut command =
                Command::new(std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into()));
            command.current_dir(validation).args([
                "nextest",
                "run",
                "--cargo-profile",
                run::PROFILE,
                "--profile",
                "validate",
                "--no-tests",
                "warn",
            ]);
            for c in &builds {
                command.args(["-p", &c.package]);
            }
            command
                .env(TOLERANCE_REPORT_ENV, &ledger.report)
                .args(["--features", &features.join(",")])
                .args(["-E", &self.nextest_filter(backend)])
                .args(test_args);
            eprintln!("+ {}", run::show(&command));
            if dry_run {
                continue;
            }
            ledger.start()?;
            let status = command
                .status()
                .map_err(|e| format!("cargo nextest: {e}"))?;
            ledger.fold()?;
            failed |= !status.success();
        }
        Ok(if failed {
            ExitCode::FAILURE
        } else {
            ExitCode::SUCCESS
        })
    }
}

/// A run's tolerance ledger: each `cargo test` (or `cargo nextest`) of the
/// run appends its tolerance report to `report`, which is folded into the
/// ledger after it ([`ToleranceLedger::fold`]), so an interrupted run still
/// counts.
struct LedgerFold<'a> {
    /// The ledger, `validation/tolerances.yml`.
    path: std::path::PathBuf,
    /// The report the tests append to, under the target directory.
    report: std::path::PathBuf,
    schedule: &'a ValidationSchedule,
    /// The run's date.
    date: String,
}

impl<'a> LedgerFold<'a> {
    fn new(
        validation: &std::path::Path,
        schedule: &'a ValidationSchedule,
    ) -> Self {
        let report = Timings::path(validation).with_file_name("tolerance-report.jsonl");
        LedgerFold {
            path: validation.join(LEDGER_FILE),
            report,
            schedule,
            date: today(),
        }
    }

    /// Clears the report before a `cargo test`.
    fn start(&self) -> Result<(), String> {
        if let Some(dir) = self.report.parent() {
            std::fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
        }
        match std::fs::remove_file(&self.report) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                Err(format!("remove {}: {e}", self.report.display()))
            }
            _ => Ok(()),
        }
    }

    /// Folds the report into the ledger, and reports what changed and any
    /// measurement over its bound.
    fn fold(&self) -> Result<(), String> {
        if !self.report.exists() {
            return Ok(());
        }
        let entries =
            ToleranceReportEntry::try_read_report(&self.report).map_err(|e| format!("{e:#}"))?;
        let mut ledger = ToleranceLedger::load(&self.path)?;
        let summary = ledger.fold(self.schedule, &entries, &self.date);
        if !summary.changed.is_empty() {
            ledger.save(&self.path)?;
        }
        eprintln!(
            "{} tolerance ledger: {} checks folded, {} records changed ({} unnamed, {} of no crate)",
            progress::PREFIX,
            summary.folded,
            summary.changed.len(),
            summary.unnamed,
            summary.unplaced
        );
        for over in &summary.over {
            eprintln!("{} OVER ITS BOUND: {over}", progress::PREFIX);
        }
        Ok(())
    }
}

/// Every scheduled model has a test, under its family's test path, and each
/// family's path is its kit's group and name ([`families::check_families`]);
/// prints each crate's tests of no model; then warns of the tolerance ledger
/// against the tolerances the crates name ([`ToleranceLedger::warnings`]).
fn check(
    schedule: &ValidationSchedule,
    validation: &std::path::Path,
    selections: &[Selection],
    reference: bool,
    cuda: bool,
) -> Result<ExitCode, String> {
    let mut failed = false;
    let chosen = |krate: &str, family: &str, model: &str| {
        selections.is_empty() || selections.iter().any(|s| s.chooses(krate, family, model))
    };
    let report = families::check_families(schedule)?;
    for problem in &report.problems {
        println!("{problem}");
        failed = true;
    }
    for model in &report.unplaced {
        println!("{model}: no kit's catalog names it; its family is the schedule's");
    }
    for (krate, spec) in &schedule.crates {
        if !spec.models().any(|(f, m, _)| chosen(krate, f, m)) {
            continue;
        }
        let mut features = spec.features.clone();
        // A reference costs its export: only on asking.
        if reference {
            for f in spec.families.values() {
                if let Some(r) = &f.reference
                    && !features.contains(r)
                {
                    features.push(r.clone());
                }
            }
        }
        if cuda {
            features.extend(Backend::Cuda.feature().map(str::to_string));
        }
        let targets = run::build_and_list(validation, &spec.package, &features)?;
        let tests: Vec<String> = targets.iter().flat_map(|t| t.tests.clone()).collect();
        let segments: Vec<String> = spec.models().map(|(_, m, _)| segment(m)).collect();
        for ((family, model, m), seg) in spec.models().zip(&segments) {
            if !chosen(krate, family, model) {
                continue;
            }
            // A half precision's checks are its target's: a model with a test
            // there lists it; built with cuda, a model that lists it has one.
            for half in Dtype::HALVES {
                let target = half.half_target().unwrap_or_default();
                let has = targets
                    .iter()
                    .filter(|t| t.name == target)
                    .flat_map(|t| &t.tests)
                    .any(|t| spec.models_of_test(t).contains(&model));
                if has && !m.dtypes.contains(&half) {
                    println!(
                        "{krate}: {model} has a test in `{target}` and does not list `{}`",
                        half.name()
                    );
                    failed = true;
                }
                if cuda && !has && m.dtypes.contains(&half) {
                    println!(
                        "{krate}: {model} lists `{}` and has no test in `{target}`",
                        half.name()
                    );
                    failed = true;
                }
            }
            let mine: Vec<&String> = tests
                .iter()
                .filter(|t| spec.models_of_test(t).contains(&model))
                .collect();
            // A model's tests carry its family's levels: its segment outside
            // its family's path is a test misplaced, or a segment two
            // families' tests share.
            for t in tests
                .iter()
                .filter(|t| !under(t, family) && t.split("::").any(|s| s == seg))
            {
                if spec.family_of_test(t).is_none_or(|f| {
                    !spec.families[f]
                        .models
                        .keys()
                        .any(|m| t.split("::").any(|s| s == segment(m)))
                }) {
                    println!(
                        "{krate}: {model}'s test `{t}` is not under its family's path `{family}`"
                    );
                    failed = true;
                }
            }
            let kinds: Vec<Check> = mine
                .iter()
                .map(|t| t.split("::").collect::<Vec<_>>())
                .map(|parts| Check::of(&parts))
                .collect();
            if !kinds.is_empty() {
                // `model` and `driver` are the defaults: a model need not have
                // both. A kind it names beyond them must have a test.
                for kind in m.checks() {
                    if !matches!(kind, Check::Model | Check::Driver) && !kinds.contains(&kind) {
                        println!(
                            "{krate}: {model} lists `{}` checks, and has no test with a `{}` segment",
                            kind.name(),
                            kind.name()
                        );
                        failed = true;
                    }
                }
                continue;
            }
            if !cuda && !m.dtypes.contains(&Dtype::F32) {
                let halves: Vec<&str> = m.dtypes.iter().map(|d| d.name()).collect();
                println!(
                    "{krate}: {model} is checked in {} alone, on cuda: not built (--cuda)",
                    halves.join(", ")
                );
                continue;
            }
            println!("{krate}: {model} has no test (no `{seg}` in a test path)");
            failed = true;
        }
        let prefixes = Selection::prefixes(selections, krate, spec);
        let free: Vec<&String> = tests
            .iter()
            .filter(|t| Selection::keeps_test(&prefixes, t))
            .filter(|t| spec.models_of_test(t).is_empty())
            .collect();
        println!(
            "{krate}: {} tests; of no model, always run: {free:?}",
            tests.len()
        );
    }
    let ledger = ToleranceLedger::load(&validation.join(LEDGER_FILE))?;
    let inventory = ToleranceInventory::scan(schedule, validation)?;
    let scopes: Vec<String> = selections.iter().map(Selection::show).collect();
    let warnings = ledger.warnings(&inventory, &scopes);
    for warning in &warnings {
        println!("warning: {warning}");
    }
    println!("tolerance ledger: {} warnings", warnings.len());
    Ok(if failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `ci`'s plan: the two crates of its four families, no reference, no
    /// backend feature, and a filterset that keeps driver checks alone.
    #[test]
    fn test_ci_plan() {
        let validation = validation_dir();
        let schedule = ValidationSchedule::load(&validation.join("models.yml")).unwrap();
        let profile = profile::load("ci", &validation.join("profiles")).unwrap();
        let plan = Plan::new(&schedule, &profile, &[], Backend::Flex, &[Dtype::F32]);
        let packages: Vec<&str> = plan.crates.iter().map(|c| c.package.as_str()).collect();
        assert_eq!(packages, ["asr-model-validation", "vad-model-validation"]);
        for c in &plan.crates {
            assert_eq!(c.features, ["checkpoints", "gpu-tests"], "{}", c.package);
        }
        let filter = plan.nextest_filter(Backend::Flex);
        // Voxtral has no model chosen: its fixture checks are left out too.
        let asr = filter
            .split(" | ")
            .find(|part| {
                part.starts_with(
                    "(package(asr-model-validation) - test(/^(voxtral::voxtral)(::|$)/) \
                     - test(/(^whisper::whisper::(.*::)?(base)(::|$)|",
                )
            })
            .unwrap_or_else(|| panic!("{filter}"));
        assert!(!asr.contains("& test("), "{asr}");
        assert!(filter.contains("- binary(cuda_bf16)"));
    }

    /// bf16 alone on cuda: the bf16 binaries, no f16 binary, and of the rest
    /// no test of a model.
    #[test]
    fn test_bf16_alone_plan() {
        let validation = validation_dir();
        let schedule = ValidationSchedule::load(&validation.join("models.yml")).unwrap();
        let profile = profile::load("incremental", &validation.join("profiles")).unwrap();
        let plan = Plan::new(
            &schedule,
            &profile,
            &[Selection::parse("generation::lm_decoder::qwen3").unwrap()],
            Backend::Cuda,
            &[Dtype::Bf16],
        );
        assert_eq!(plan.dtypes_on(Backend::Cuda), [Dtype::Bf16]);
        let filter = plan.nextest_filter(Backend::Cuda);
        assert!(
            filter.starts_with(
                "(package(generation-model-validation) & test(/^(lm_decoder::qwen3)(::|$)/)"
            ),
            "{filter}"
        );
        let qwen3 = "qwen3_0_6b|qwen3_1_7b|qwen3_4b|qwen3_4b_instruct_2507|qwen3_8b|qwen3_30b_a3b|\
                     qwen3_235b_a22b|qwen3_coder_480b_a35b_instruct";
        assert!(
            filter.contains(&format!(
                " - (test(/(^lm_decoder::qwen3::(.*::)?({qwen3})(::|$)|"
            )),
            "{filter}"
        );
        assert!(
            filter
                .ends_with("(::|$))/) - binary(cuda_bf16) - binary(cuda_f16)) - binary(cuda_f16))"),
            "{filter}"
        );
    }

    /// `half` on cuda: both half precisions, each model narrowing it to the
    /// one it lists, so the LM rows and the Ultralytics rows are chosen; off
    /// cuda, a build runs neither.
    #[test]
    fn test_half_plan() {
        let validation = validation_dir();
        let schedule = ValidationSchedule::load(&validation.join("models.yml")).unwrap();
        let profile = profile::load("incremental", &validation.join("profiles")).unwrap();
        let plan = Plan::new(
            &schedule,
            &profile,
            &[
                Selection::parse("generation::lm_decoder::qwen3").unwrap(),
                Selection::parse("detection").unwrap(),
            ],
            Backend::Cuda,
            &DtypeSelector::expand(&[DtypeSelector::Half]),
        );
        assert_eq!(plan.dtypes_on(Backend::Cuda), [Dtype::Bf16, Dtype::F16]);
        assert!(plan.dtypes_on(Backend::Flex).is_empty());
        let chosen = |package: &str, model: &str| {
            plan.crates
                .iter()
                .any(|c| c.package == package && c.models[model])
        };
        assert!(chosen("generation-model-validation", "qwen3-0.6b"));
        assert!(!chosen("generation-model-validation", "gemma-3-270m"));
        assert!(chosen("detection-model-validation", "ultralytics/yolo26n"));
        // Each build drops a model's tests outside the half targets, and no
        // half target.
        for part in plan.nextest_filter(Backend::Cuda).split(" | ") {
            assert!(
                part.ends_with(" - binary(cuda_bf16) - binary(cuda_f16)))"),
                "{part}"
            );
        }
    }

    /// A schedule of one crate: `big` pinned to the CPU with `load` and
    /// `smoke` checks, `small` on the run's backend.
    const PINNED: &str = "crates:
  toy:
    package: toy-model-validation
    features: [checkpoints]
    families:
      toy::toy:
        models:
          small: {size: small, gb: 1, core: true, dtypes: [f32], varies: base}
          big:
            size: large
            gb: 60
            core: true
            dtypes: [f32]
            varies: size
            backend: flex
            checks: [load, smoke]
";

    /// A model pinned to `flex` builds its crate a second time, without the
    /// run's backend feature, on its own: the first build keeps the fixture
    /// checks, the second runs the pinned model alone, and neither runs a
    /// bf16 binary; a nextest run is one invocation per backend.
    #[test]
    fn test_pinned_backend_plan() {
        let schedule = ValidationSchedule::parse(PINNED).unwrap();
        let profile = Profile {
            include: vec![serde_saphyr::from_str("{crate: toy}").unwrap()],
            checks: Some(vec![Check::Model, Check::Load, Check::Smoke]),
            ..Profile::default()
        };
        let plan = Plan::new(&schedule, &profile, &[], Backend::Wgpu, &[Dtype::F32]);
        let builds: Vec<(Backend, &[String], Vec<&str>, bool)> = plan
            .crates
            .iter()
            .map(|c| {
                let chosen = c
                    .models
                    .iter()
                    .filter(|(_, k)| **k)
                    .map(|(m, _)| m.as_str());
                (
                    c.backend,
                    c.features.as_slice(),
                    chosen.collect(),
                    c.fixtures,
                )
            })
            .collect();
        assert_eq!(
            builds,
            [
                (
                    Backend::Wgpu,
                    &["checkpoints".to_string(), "wgpu".to_string()][..],
                    vec!["small"],
                    true
                ),
                (
                    Backend::Flex,
                    &["checkpoints".to_string()][..],
                    vec!["big"],
                    false
                ),
            ]
        );
        assert_eq!(plan.backends(), [Backend::Wgpu, Backend::Flex]);
        let cpu = plan.nextest_filter(Backend::Flex);
        assert!(
            cpu.contains(" - test(/(^toy::toy::(.*::)?(small)(::|$))/)"),
            "{cpu}"
        );
        assert!(
            cpu.contains(" - (all() - test(/(^toy::toy::(.*::)?(small|big)(::|$))/))"),
            "{cpu}"
        );
        assert!(!cpu.contains("load(::"), "{cpu}");

        // A flex pin with bf16 is refused.
        let bad = PINNED.replace(
            "dtypes: [f32]\n            varies: size",
            "dtypes: [f32, bf16]\n            varies: size",
        );
        assert!(
            ValidationSchedule::parse(&bad)
                .unwrap_err()
                .contains("pinned to flex")
        );
    }
}
