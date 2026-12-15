//! How a binary ends on an error: the report it prints, and its exit code.
//!
//! A binary's `main` runs its command, and on an error prints a report to
//! stderr and exits with the error's [`exit_code`](BunsenError::exit_code)
//! ([`ErrorExit`]):
//!
//! - a failure that is not a [bug](BunsenError::is_bug) prints the [brief
//!   report](bunsen::errors::Report::brief): the header, the details, the
//!   frames, the causes and the help, without source locations;
//! - a bug prints the full report, with every source location, blame change
//!   and, under `RUST_BACKTRACE`, the backtrace;
//! - `-v` / `--verbose` prints the full report for any failure
//!   ([`verbose_in`]): the command's own verbosity flag where it has one
//!   ([`LogArgs`](crate::logging::LogArgs)'s), or the binary's
//!   ([`ReportArgs`]).
//!
//! Before it prints, a key missing from a table gets its nearest names as
//! help ([`did_you_mean`](crate::did_you_mean)).
//!
//! ```rust,ignore
//! fn main() -> ExitCode {
//!     let matches = Args::command().get_matches();
//!     let args = Args::from_arg_matches(&matches).unwrap_or_else(|e| e.exit());
//!     match run(&args) {
//!         Ok(()) => ExitCode::SUCCESS,
//!         Err(error) => ErrorExit::new(error, verbose_in(&matches)).print(),
//!     }
//! }
//! ```

use std::process::ExitCode;

use bunsen::errors::BunsenError;
use clap::ArgMatches;

use crate::did_you_mean::with_did_you_mean;

/// The id of the verbosity flag [`verbose_in`] reads: [`ReportArgs`]'s and
/// [`LogArgs`](crate::logging::LogArgs)'s `verbose`.
const VERBOSE: &str = "verbose";

/// `-v` / `--verbose`, for a binary whose top level has no verbosity flag of
/// its own; `#[command(flatten)]` it into the top-level arguments.
#[derive(clap::Args, Debug, Default)]
pub struct ReportArgs {
    /// Print a failure's full report (-v): where each error was built.
    ///
    /// Without it, a failure that is not a bug prints the brief report: what
    /// failed, what the program was doing, the causes and the advice, without
    /// source locations. A bug always prints the full report. A command's own
    /// `-v` does the same, beside raising its log levels.
    #[arg(short, long, action = clap::ArgAction::Count)]
    pub verbose: u8,
}

/// Whether the command line asked for verbose output: a `verbose` count (the
/// id of [`ReportArgs`]'s flag and of
/// [`LogArgs`](crate::logging::LogArgs)'s) above zero at the top level or in
/// any subcommand that ran.
pub fn verbose_in(matches: &ArgMatches) -> bool {
    let mut level = Some(matches);
    while let Some(current) = level {
        if let Ok(Some(&count)) = current.try_get_one::<u8>(VERBOSE)
            && count > 0
        {
            return true;
        }
        level = current.subcommand().map(|(_, sub)| sub);
    }
    false
}

/// A failure, as a binary ends with it: the report it prints and the code it
/// exits with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ErrorExit {
    /// The report: the full one for a bug, or when `verbose`; otherwise the
    /// brief one. Either carries the error's help, "did you mean" included.
    pub report: String,

    /// The process exit code: the error's
    /// [`exit_code`](BunsenError::exit_code), sysexits-style.
    pub code: u8,
}

impl ErrorExit {
    /// How a binary ends with `error`: the full report for a
    /// [bug](BunsenError::is_bug) or when `verbose`, the brief report
    /// otherwise, after "did you mean" help is added
    /// ([`with_did_you_mean`]); the error's exit code.
    pub fn new(
        error: BunsenError,
        verbose: bool,
    ) -> Self {
        let error = with_did_you_mean(error);
        let report = if verbose || error.is_bug() {
            format!("{error:#}")
        } else {
            error.report().brief().to_string()
        };
        Self {
            report,
            code: error.exit_code(),
        }
    }

    /// Prints the report to stderr, and returns the exit code for `main` to
    /// return.
    pub fn print(self) -> ExitCode {
        eprintln!("{}", self.report);
        ExitCode::from(self.code)
    }
}

#[cfg(test)]
mod tests {
    use bunsen::errors::{
        BunsenBlame,
        LookupError,
    };
    use clap::{
        CommandFactory,
        FromArgMatches,
        Parser,
        Subcommand,
    };

    use super::*;
    use crate::logging::LogArgs;

    /// A failure that is not a bug prints the brief report, with no source
    /// location, and exits with its category's code; "did you mean" is its
    /// help.
    #[test]
    fn test_brief_for_a_non_bug() {
        let error = BunsenError::absent(
            LookupError::missing("pretrained", "qwen3-8bb")
                .with_candidates(["qwen3-8b", "whisper-tiny"]),
        )
        .context("choosing the model");
        let exit = ErrorExit::new(error, false);
        assert_eq!(
            exit.report,
            "error[Absent/User]: no pretrained \"qwen3-8bb\"; there are: qwen3-8b, whisper-tiny\n\
             \x20 while choosing the model\n\
             help: did you mean `qwen3-8b`?"
        );
        assert_eq!(exit.code, 66);
    }

    /// `verbose` prints the full report for a failure that is not a bug:
    /// its locations and blame changes, its help kept.
    #[test]
    fn test_full_when_verbose() {
        let error = BunsenError::constraint("stride is zero")
            .context("building the stem")
            .blame_passed(BunsenBlame::User);
        let brief = ErrorExit::new(error.clone(), false);
        assert!(!brief.report.contains(".rs:"), "{}", brief.report);
        assert_eq!(brief.code, 64);

        let full = ErrorExit::new(error.clone(), true);
        assert_eq!(full.report, format!("{error:#}"));
        assert!(full.report.contains("\n  at "), "{}", full.report);
        assert!(
            full.report.contains("\n  blame Caller -> User at "),
            "{}",
            full.report
        );
        assert_eq!(full.code, 64);
    }

    /// A bug prints the full report, verbose or not, and exits 70.
    #[test]
    fn test_full_for_a_bug() {
        let error = BunsenError::constraint("stride is zero").context("building the stem");
        assert!(error.is_bug());
        for verbose in [false, true] {
            let exit = ErrorExit::new(error.clone(), verbose);
            assert!(
                exit.report
                    .starts_with("error[Constraint/Caller]: stride is zero\n  at "),
                "{}",
                exit.report
            );
            assert_eq!(exit.code, 70);
        }
    }

    /// The exit code is the error's, category by category.
    #[test]
    fn test_exit_codes() {
        for (error, code) in [
            (BunsenError::refused("downloads are off"), 78),
            (BunsenError::malformed("not JSON"), 65),
            (BunsenError::mismatch("digests differ"), 65),
            (BunsenError::unsupported("no such op"), 69),
            (BunsenError::transient("timed out"), 75),
            (BunsenError::sys("disk full"), 71),
            (BunsenError::invariant("torn index"), 70),
        ] {
            assert_eq!(ErrorExit::new(error.clone(), false).code, code, "{error}");
        }
    }

    #[derive(Parser, Debug)]
    struct Cli {
        #[command(flatten)]
        report: ReportArgs,

        #[command(subcommand)]
        command: Command,
    }

    #[derive(Subcommand, Debug)]
    enum Command {
        /// Logs.
        Run {
            #[command(flatten)]
            logging: LogArgs,
        },
        /// Does not log.
        Show,
    }

    /// `verbose_in` reads the top level's `-v` and a subcommand's.
    #[test]
    fn test_verbose_in() {
        Cli::command().debug_assert();
        let verbose = |argv: &[&str]| {
            let matches = Cli::command().try_get_matches_from(argv).unwrap();
            Cli::from_arg_matches(&matches).unwrap();
            verbose_in(&matches)
        };
        assert!(!verbose(&["cli", "show"]));
        assert!(!verbose(&["cli", "run"]));
        assert!(verbose(&["cli", "-v", "show"]));
        assert!(verbose(&["cli", "--verbose", "run"]));
        assert!(verbose(&["cli", "run", "-vv"]));
    }
}
