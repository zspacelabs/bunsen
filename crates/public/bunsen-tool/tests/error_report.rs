//! A failure through the binary: the brief report on stderr, the full one
//! under `-v`, and the error's exit code.

use std::process::{
    Command,
    Output,
};

/// Runs the binary with `args`, its cache in a scratch directory.
fn tool(args: &[&str]) -> Output {
    let cache = tempfile::tempdir().unwrap();
    Command::new(env!("CARGO_BIN_EXE_bunsen-tool"))
        .args(args)
        .env("BUNSEN_CACHE_DIR", cache.path())
        .output()
        .unwrap()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// A model no catalog row matches is the user's: the brief report, with no
/// source location, exit 64 (`EX_USAGE`); `-v`, before the command or the
/// command's own, prints the full report, its location and blame change.
/// (The brief run's log level is the command's default, so no log line
/// precedes the report.)
#[test]
fn test_brief_then_verbose() {
    let run = ["language", "chat", "run", "--model", "qwen3-8bb", "hi"];
    let brief = tool(&run);
    let text = stderr(&brief);
    assert_eq!(brief.status.code(), Some(64), "{text}");
    assert!(text.starts_with("error[Constraint/User]: "), "{text}");
    assert!(text.contains("nothing matches `qwen3-8bb`"), "{text}");
    assert!(!text.contains("  at "), "{text}");
    assert!(!text.contains(".rs:"), "{text}");

    for verbose in [
        [&["-v"][..], &run[..]].concat(),
        [&run[..], &["-v"][..]].concat(),
    ] {
        let full = tool(&verbose);
        let text = stderr(&full);
        assert_eq!(full.status.code(), Some(64), "{text}");
        // The command's own `-v` raises its log levels too: log lines come
        // first.
        assert!(text.contains("error[Constraint/User]: "), "{text}");
        assert!(text.contains("\n  at "), "{text}");
        assert!(text.contains("\n  blame Caller -> User at "), "{text}");
    }
}

/// A preset name that is not there, near one that is: exit 66
/// (`EX_NOINPUT`), "did you mean" as help.
#[cfg(feature = "speech")]
#[test]
fn test_did_you_mean() {
    let output = tool(&["speech", "transcribe", "run", "--preset", "multy", "a.wav"]);
    let text = stderr(&output);
    assert_eq!(output.status.code(), Some(66), "{text}");
    assert!(
        text.starts_with("error[Absent/User]: no ASR preset \"multy\""),
        "{text}"
    );
    assert!(text.ends_with("\nhelp: did you mean `multi`?\n"), "{text}");
}
