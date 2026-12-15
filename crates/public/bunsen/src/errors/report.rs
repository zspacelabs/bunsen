//! `Report`: the full, multi-line form of a `BunsenError`.

use core::{
    error::Error,
    fmt,
};
#[cfg(feature = "std")]
use std::backtrace::BacktraceStatus;

use crate::errors::{
    BunsenBlame,
    BunsenError,
    BunsenErrorCategory,
};

/// The full, multi-line form of a [`BunsenError`], from
/// [`BunsenError::report`]; `{:#}` and `Debug` on the error print the same.
///
/// ```text
/// error[Malformed/Resource]: 51864 is not a Whisper vocabulary size
///   at src/kits/speech/asr/whisper/driver/whisper_token_layout.rs:228:13
///   | <the error's details>
///   blame Caller -> User at src/data/builds/deferred.rs:122:9 (passed)
///   while token layout (src/kits/speech/asr/whisper/pretrained/construct.rs:308:17)
///   | <the frame's details>
///   while loading whisper "openai/base" (src/data/builds/deferred.rs:122:9)
/// caused by: <the source chain, one line each>
/// help: <each line of advice>
/// backtrace:
/// <while the error is a bug, when RUST_BACKTRACE captured one>
/// ```
///
/// The header is `error[{category}/{blame}]`; an
/// [`Unknown`](crate::errors::BunsenBlame::Unknown) blame is left off
/// (`error[Other]`). Each blame change prints its old and new blame, where it
/// was made, and how: `(set)` by
/// [`with_blame`](crate::errors::BunsenError::with_blame), `(passed)` by
/// [`blame_passed`](crate::errors::BunsenError::blame_passed).
///
/// The frames read innermost first: each `while` line is one layer further
/// out. The report is a logical traceback: it names the layers that added
/// context, with their source locations, works in release builds, and
/// travels with the error across threads.
pub struct Report<'a> {
    error: &'a BunsenError,
}

impl<'a> Report<'a> {
    pub(crate) fn new(error: &'a BunsenError) -> Self {
        Self { error }
    }
}

/// The `{category}/{blame}` of a header, or `{category}` for an `Unknown`
/// blame.
pub(crate) struct Pair(pub BunsenErrorCategory, pub BunsenBlame);

impl fmt::Display for Pair {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        match self.1 {
            BunsenBlame::Unknown => write!(f, "{}", self.0),
            blame => write!(f, "{}/{blame}", self.0),
        }
    }
}

fn write_details(
    f: &mut fmt::Formatter<'_>,
    details: &str,
) -> fmt::Result {
    for line in details.lines() {
        if line.is_empty() {
            writeln!(f)?;
            write!(f, "  |")?;
        } else {
            writeln!(f)?;
            write!(f, "  | {line}")?;
        }
    }
    Ok(())
}

impl fmt::Display for Report<'_> {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        let e = self.error;
        write!(
            f,
            "error[{}]: {}",
            Pair(e.category(), e.blame()),
            e.message()
        )?;
        writeln!(f)?;
        write!(f, "  at {}", e.location())?;
        if let Some(details) = e.details() {
            write_details(f, details)?;
        }
        for change in e.blame_changes() {
            writeln!(f)?;
            write!(
                f,
                "  blame {} -> {} at {} ({})",
                change.from(),
                change.to(),
                change.location(),
                change.mode().name()
            )?;
        }
        for frame in e.frames() {
            writeln!(f)?;
            write!(f, "  while {} ({})", frame.message(), frame.location())?;
            if let Some(details) = frame.details() {
                write_details(f, details)?;
            }
        }
        let mut source = e.source();
        while let Some(cause) = source {
            writeln!(f)?;
            write!(f, "caused by: {cause}")?;
            source = cause.source();
        }
        for help in e.help() {
            writeln!(f)?;
            write!(f, "help: {help}")?;
        }
        #[cfg(feature = "std")]
        if e.is_bug()
            && let Some(backtrace) = e.backtrace()
            && backtrace.status() == BacktraceStatus::Captured
        {
            writeln!(f)?;
            write!(f, "backtrace:\n{backtrace}")?;
        }
        Ok(())
    }
}

impl fmt::Debug for Report<'_> {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

#[cfg(test)]
mod tests {
    use alloc::{
        format,
        vec::Vec,
    };

    use super::*;

    /// The report prints the category, blame and message, the location, the
    /// details, each blame change, then each frame with its details; the
    /// alternate `Display` and `Debug` are the report.
    #[test]
    fn test_report_layout() {
        let e = BunsenError::constraint("stride is zero")
            .with_details("stride: 0\nkernel: 3")
            .context("building block 3")
            .context_details("building the stem", "blocks: 4")
            .blame_passed(BunsenBlame::User);
        let report = format!("{}", e.report());
        let lines: Vec<&str> = report.lines().collect();
        assert_eq!(lines[0], "error[Constraint/User]: stride is zero");
        assert!(lines[1].starts_with("  at "), "{report}");
        assert_eq!(lines[2], "  | stride: 0");
        assert_eq!(lines[3], "  | kernel: 3");
        assert!(
            lines[4].starts_with("  blame Caller -> User at "),
            "{report}"
        );
        assert!(lines[4].ends_with(" (passed)"), "{report}");
        assert!(
            lines[5].starts_with("  while building block 3 ("),
            "{report}"
        );
        assert!(
            lines[6].starts_with("  while building the stem ("),
            "{report}"
        );
        assert_eq!(lines[7], "  | blocks: 4");

        assert_eq!(format!("{e:#}"), report);
        assert_eq!(format!("{e:?}"), report);
        assert_eq!(e.category(), BunsenErrorCategory::Constraint);
    }

    /// Help prints after the causes, one `help:` line each, in the order it
    /// was added; the one-line `Display` leaves it out.
    #[test]
    fn test_help_lines() {
        let e = BunsenError::refused("downloads are off")
            .with_cause(std::io::Error::other("offline"))
            .with_help("set BUNSEN_DOWNLOADS=1")
            .with_help("or fetch the files first");
        let report = format!("{e:#}");
        let lines: Vec<&str> = report.lines().collect();
        assert_eq!(lines[2], "caused by: offline", "{report}");
        assert_eq!(lines[3], "help: set BUNSEN_DOWNLOADS=1", "{report}");
        assert_eq!(lines[4], "help: or fetch the files first", "{report}");
        assert_eq!(e.to_string(), "downloads are off");
    }

    /// The header shows the blame even when it is the category's default,
    /// and leaves an `Unknown` blame off; `with_blame` prints `(set)`.
    #[test]
    fn test_header_and_set() {
        let e = BunsenError::mismatch("values differ");
        assert!(format!("{e:#}").starts_with("error[Mismatch/Resource]: values differ"));

        let e = e.with_blame(BunsenBlame::Unknown);
        let report = format!("{e:#}");
        assert!(
            report.starts_with("error[Mismatch]: values differ"),
            "{report}"
        );
        assert!(
            report.contains("  blame Resource -> Unknown at "),
            "{report}"
        );
        assert!(report.contains(" (set)"), "{report}");
    }
}
