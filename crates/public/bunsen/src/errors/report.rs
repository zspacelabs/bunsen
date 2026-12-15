//! `Report`: the full, multi-line form of a `BunsenError`.

use alloc::format;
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
    Multiple,
};

/// The full, multi-line form of a [`BunsenError`], from
/// [`BunsenError::report`]; `{:#}` and `Debug` on the error print the same.
///
/// ```text
/// error[Malformed/Resource]: 51864 is not a Whisper vocabulary size
///   at src/kits/speech/asr/whisper/driver/whisper_token_layout.rs:228:13
///   | <the error's details>
///   | <a Multiple's members: each one's label, and its report under it>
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
/// An error whose cause is a [`Multiple`] prints it as a tree, after its
/// details: each member's label on a line of its own (none for an empty
/// label), then the member's own report indented under it, a nested
/// `Multiple` one level further in. A member's backtrace is not printed; read
/// it from the member.
///
/// ```text
/// error[Transient/Environment]: not every remote resource landed
///   at src/data/resources/cache.rs:1022:20
///   | weights:
///   |   error[Transient/Environment]: could not fetch /cache/model.safetensors
///   |     at src/data/cache/disk_cache.rs:385:19
///   |     | error[Transient/Environment]: https://a/model.safetensors: 503
///   |     |   at src/data/cache/fetch.rs:276:53
///   |     | error[Transient/Environment]: https://b/model.safetensors: timed out
///   |     |   at src/data/cache/fetch.rs:276:53
///   | config:
///   |   error[Transient/Environment]: skipped: an earlier failure stopped the batch
///   |     at src/data/resources/cache.rs:1001:25
///   while whisper (src/data/resources/cache.rs:1022:34)
/// ```
///
/// The frames read innermost first: each `while` line is one layer further
/// out. The report is a logical traceback: it names the layers that added
/// context, with their source locations, works in release builds, and
/// travels with the error across threads.
pub struct Report<'a> {
    error: &'a BunsenError,
    /// A member of a `Multiple`: printed without its backtrace.
    #[cfg_attr(
        not(feature = "std"),
        allow(dead_code, reason = "only the backtrace, which needs `std`, reads it")
    )]
    member: bool,
}

impl<'a> Report<'a> {
    pub(crate) fn new(error: &'a BunsenError) -> Self {
        Self {
            error,
            member: false,
        }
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
    write_gutter(f, "", details)
}

/// Each line of `text` behind the details gutter, `"  | "`, then `indent`.
fn write_gutter(
    f: &mut fmt::Formatter<'_>,
    indent: &str,
    text: &str,
) -> fmt::Result {
    for line in text.lines() {
        writeln!(f)?;
        if line.is_empty() {
            write!(f, "  |")?;
        } else {
            write!(f, "  | {indent}{line}")?;
        }
    }
    Ok(())
}

/// The tree of a `Multiple`: each member's label, then its report indented
/// under it; a member with an empty label is not indented.
fn write_members(
    f: &mut fmt::Formatter<'_>,
    multiple: &Multiple,
) -> fmt::Result {
    for (label, member) in &multiple.members {
        let indent = if label.is_empty() {
            ""
        } else {
            write_gutter(f, "", &format!("{label}:"))?;
            "  "
        };
        let report = Report {
            error: member,
            member: true,
        };
        write_gutter(f, indent, &format!("{report}"))?;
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
        if let Some(multiple) = e.cause().and_then(|c| c.downcast_ref::<Multiple>()) {
            write_members(f, multiple)?;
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
        if !self.member
            && e.is_bug()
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
        string::{
            String,
            ToString,
        },
        vec,
        vec::Vec,
    };

    use super::*;

    /// The report with each location (an `at <file>` line, a frame's
    /// `(<file>)`) replaced by `<at>`, so a test can pin the rest.
    fn without_locations(report: &str) -> String {
        report
            .lines()
            .map(|line| {
                let body = line.trim_start_matches([' ', '|']);
                let gutter = &line[..line.len() - body.len()];
                if body.starts_with("at ") {
                    format!("{gutter}at <at>")
                } else if let Some(i) = line.rfind(" (")
                    && line.ends_with(')')
                    && line[i..].contains(".rs:")
                {
                    format!("{} (<at>)", &line[..i])
                } else {
                    line.to_string()
                }
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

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

    /// A `Multiple` prints as a tree after the details: each member's label,
    /// then its own report indented under it, a nested `Multiple` one level
    /// further in; an empty label prints no line and no indent. The one-line
    /// `Display` is the summary.
    #[test]
    fn test_multiple_tree() {
        let mirrors = Multiple::collect(
            "could not fetch model.bin",
            vec![
                (String::new(), BunsenError::transient("https://a: 503")),
                (
                    String::new(),
                    BunsenError::transient("https://b: timed out").context("streaming"),
                ),
            ],
        )
        .unwrap_err();
        let e = Multiple::collect(
            "could not fetch the remote resources",
            vec![
                ("weights".to_string(), mirrors),
                (
                    "config".to_string(),
                    BunsenError::malformed("not JSON")
                        .with_details("line 1: `{`")
                        .with_help("delete the file"),
                ),
            ],
        )
        .unwrap_err()
        .with_details("set: whisper")
        .context("loading whisper");
        assert_eq!(
            e.to_string(),
            "loading whisper: could not fetch the remote resources"
        );
        assert_eq!(
            without_locations(&format!("{e:#}")),
            "error[Malformed/Resource]: could not fetch the remote resources\n\
             \x20 at <at>\n\
             \x20 | set: whisper\n\
             \x20 | weights:\n\
             \x20 |   error[Transient/Environment]: could not fetch model.bin\n\
             \x20 |     at <at>\n\
             \x20 |     | error[Transient/Environment]: https://a: 503\n\
             \x20 |     |   at <at>\n\
             \x20 |     | error[Transient/Environment]: https://b: timed out\n\
             \x20 |     |   at <at>\n\
             \x20 |     |   while streaming (<at>)\n\
             \x20 | config:\n\
             \x20 |   error[Malformed/Resource]: not JSON\n\
             \x20 |     at <at>\n\
             \x20 |     | line 1: `{`\n\
             \x20 |   help: delete the file\n\
             \x20 while loading whisper (<at>)"
        );
    }
}
