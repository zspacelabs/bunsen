# Consuming errors

This chapter is for code that calls bunsen and gets an error back: an
application, a training script, a kit that uses another subsystem, a test.

## React to the category and blame

A consumer that is not a specialist reads two things, the
[category](bunsen::errors::BunsenErrorCategory) and the
[blame](bunsen::errors::BunsenBlame), and has a small, fixed set of reactions
to choose from:

- **A bug.** [`is_bug`](bunsen::errors::BunsenError::is_bug) is true: the
  blame is `Caller` or `Bunsen`, and the category is not `Unsupported`.
  Escalate it. A script panics. A long-running service logs the report and
  fails the one request or graph, not the process. `Caller` means the calling
  code broke a documented rule. `Bunsen` means bunsen broke its own, and is
  worth an issue.
- **Retry, `Transient`.**
  [`is_retryable`](bunsen::errors::BunsenError::is_retryable) is true for this
  category only. Back off and try again, within a budget. No other category
  improves with time, so retrying anything else only delays the same failure.
- **Fall back, `Absent` or `Unsupported`.**
  [`is_fallback`](bunsen::errors::BunsenError::is_fallback) is true. A key did
  not resolve, or a valid request is one this code or build does not do. Try
  the next source or path, or tell the person which keys exist. The
  [`LookupError`](bunsen::errors::LookupError) cause carries the candidates.
- **Report it, to whoever the blame names.** `User`: a flag, a path or a
  config the person wrote breaks a rule, a setting refuses the request
  (`Refused`: downloads are off, the cache is offline), or a name they gave is
  not there. `Resource`: something read from outside the program is not what
  it should be (`Malformed`), or values do not match what was expected
  (`Mismatch`); name the source, since retrying the same one will not help.
  `Environment`: the host failed (`Sys`); tell the operator.
- **`Other`.** Unclassified; treat it as a bug in whatever produced it.

[`exit_code`](bunsen::errors::BunsenError::exit_code) maps the pair to a
process exit code, sysexits-style: 70 for a bug, 64 for a user's value that
breaks a rule, 78 for `Refused`, 66 for `Absent`, 65 for bad data, 69 for
`Unsupported`, 75 for `Transient`, 71 for `Sys`. `bunsen-tool` exits with it.

Do not branch on message text. Messages are written for people, and are
free to change. Anything a program should branch on is the category, the blame,
or a typed cause. Reading causes is the subject of the
[complex handlers](./handlers.md) chapter.

## Show it to a person

An error prints three ways:

- **`Display` (`{}`)** is one line: the frames of context, outermost first,
  then the message. Use it in log lines and status text.
- **The report** ([`report`](bunsen::errors::BunsenError::report), `{:#}`,
  or `Debug`) is the whole story: the category and blame, the message and
  where it was built, the details, an aggregate's members as a tree (each
  member's own report under its label), each blame change, each frame with
  its source location, the cause chain, the help, and a backtrace for a bug.
  Print it wherever a person will debug the failure.
- **The brief report**
  ([`report().brief()`](bunsen::errors::Report::brief)) is the report
  without the source locations, the blame changes and the backtrace: what
  failed, what the program was doing, the causes and the help. Print it for
  the person who supplied the input, who can act on the message and the
  advice but not on a source path.

A command-line program prints the brief report for a failure that is not a
bug, and the full one for a bug, or for anything when asked to be verbose.
`bunsen-app`'s `error_exit` module does this for bunsen's binaries:
`bunsen-tool` prints the brief report by default, the full one under `-v`
(before the command, or a command's own), and exits with the error's code. It also adds "did you mean" help for a name a table does not
have, from the [`LookupError`](bunsen::errors::LookupError)'s candidates:

```text
error[Absent/User]: no ASR preset "multy"; there are: en, default, multi, translate-en
help: did you mean `multi`?
```

`main() -> BunsenResult<()>` prints the full report on failure, because Rust
prints a returned error's `Debug`, and exits with 1.
[`ok_or_panic`](bunsen::errors::WithOkOrPanic::ok_or_panic) panics with the
full report.

## `try_x` or `x`

Bunsen's fallible operations come in pairs
([the convention](bunsen::errors#convention-try_x-and-x)): `try_x` returns a
`BunsenResult`, and `x` panics with the report. Call `x` when the input is
yours and known to be good, or when nothing above you could recover anyway.
Call `try_x` when the input comes from outside the program, and when you are
a service that must outlive one bad request.

## Pass it up with context

A consumer is usually also a layer that the error passes through on its way
to someone else. Add what you know with
[`ResultContext`](bunsen::errors::ResultContext): `.context("loading the
corpus")`, or `.with_context(|| ..)` to build the text only on failure. This
costs nothing on success, and does not change the category, the blame or
the cause.

Two situations call for more than context, because you know something about
the *blame* that the code below you could not:

- You passed values you read from outside the program, such as a config
  file or a command line, and got an error blamed on the caller back. The
  rule that broke is the input's fault, so pass the blame on with
  [`blame_passed(BunsenBlame::User)`](bunsen::errors::ResultContext::blame_passed).
  It changes only a `Caller` or `Unknown` blame, so a bunsen bug never
  becomes the user's fault.
- You passed a name your own code chose, and got an `Absent` back. That is a
  bug on your side, so set the blame with
  [`with_blame(BunsenBlame::Caller)`](bunsen::errors::ResultContext::with_blame).

The report lists each blame change with its location.

## Testing what you got

A test that expects a failure checks the parts it is about, with
[`ErrorMatcher`](bunsen::errors::testing::ErrorMatcher) (feature
`testing`): the category, and perhaps the blame, a phrase of the message or
a typed cause.
A test that pins the whole message breaks every time a word changes.
`BunsenError` is not `PartialEq` for that reason.
