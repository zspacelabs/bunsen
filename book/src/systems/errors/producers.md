# Producing errors

This chapter is for code that builds errors: any fallible function in bunsen,
or in a crate built on it that returns `BunsenResult`. What each constructor
and cause type does is in the
[`bunsen::errors`](bunsen::errors#building-an-error) docs. This chapter is
about the decisions those calls encode.

## Choose the category by what happened

The category answers one question: what happened? The
[`errors` docs](bunsen::errors#categories-and-blame) list the categories and
how to choose between them:

- a stated rule broke: `Constraint`; an internal assumption broke:
  `Invariant`;
- a setting forbids it: `Refused`; a check against an expectation differs:
  `Mismatch`;
- a key did not resolve: `Absent`; present, but not what was expected:
  `Malformed`; not reachable now: `Transient`;
- a valid request this code or build does not do: `Unsupported`; the host
  failed: `Sys`.

The lines that are easy to draw wrong:

- A name someone asked for that does not resolve is `Absent`, with a
  [`LookupError`](bunsen::errors::LookupError) cause and the names there are,
  so a tool can offer "did you mean". A value that is there but badly formed
  (a flag's syntax) is a `Constraint`.
- A key missing inside a document makes the document `Malformed`, even when
  the reader looks the key up in a map. A missing file is `Absent`.
- A computed value that breaks its own postcondition (non-finite audio) is a
  `Constraint`, with a `ConstraintError` cause and an `Unknown` blame unless
  the site knows whose: it was computed, not read.
- A valid instance of an outside format that bunsen does not build is
  `Unsupported`; one that is not valid, or does not match the model it
  declares (a checkpoint with tensors the model has no parameter for), is
  `Malformed`. A model that lacks a capability is `Unsupported`, blamed on
  the `Resource`. A request that needs a cargo feature this build lacks is
  `Unsupported`, blamed on the `Caller`, with a
  [`FeatureMissing`](bunsen::errors::FeatureMissing) cause.

`Other` is the bail-out for a foreign error whose meaning cannot be seen, for
crates built on bunsen. Bunsen itself does not raise it: its `clippy.toml`
disallows `BunsenError::other` inside the crate.

## Blame: who has to change

Each category has a default blame, which its constructor gives: a
`Constraint` is the caller's, an `Invariant` bunsen's, a `Refused` or an
`Absent` the user's, a `Mismatch` or a `Malformed` the resource's, a
`Transient` or a `Sys` the environment's. A site that knows better states it
with [`with_blame`](bunsen::errors::BunsenError::with_blame): a binary that
checks a flag raises its `Constraint` blamed on the `User`.

### Why blame is often set later

The same check can be anyone's fault. A config whose fields disagree is a bug
when a program built it, and a bad setting when it was read from a file. The
function that checks the config cannot know which, so it raises a
`Constraint` with its default `Caller` blame: the rule is its own.

The code that read the config from outside the program is an *input
boundary*, and it passes the blame on with
[`blame_passed`](bunsen::errors::BunsenError::blame_passed), naming where the
value came from: `User` for what a person supplied (a flag, a path, a config
they wrote), `Resource` for content that was fetched or read (a checkpoint's
`config.json`). A handful of boundaries do this: loaders, command-line
parsers, deserializers. A binary states the `User` blame at each input site
(its own checks with `with_blame`, its calls into bunsen with
`blame_passed`), never once at `main`, which would blame the person for the
binary's own bugs. `blame_passed` changes only a `Caller` or `Unknown` blame, so
a bug of bunsen's own, or a failure of the world, keeps its blame through any
boundary. The alternative would be to make every check guess where its input
came from.

## One line, then the evidence

A message is one line, written for a person: what went wrong, naming the
thing it went wrong with. Evidence goes in the
[details](bunsen::errors::BunsenError::with_details): the values that
differ, the config that was rejected, the shards that are missing. Details
print only in the report. Failures that are themselves errors (the shards
that did not land, each with its own reason) are not details: collect them
with a [`Violations`](bunsen::errors::Violations), and the report prints each
one's own report (see [Aggregates](./handlers.md#aggregates)).

This split keeps log lines readable and test expectations stable. A
`{:#?}` dump in a message breaks both.

## Put facts in causes

A fact that a program may want to read belongs in a typed cause, not only in
the text:

- A check that a value breaks is a
  [`ConstraintError`](bunsen::errors::ConstraintError): the owner, the field,
  and the [`Rule`](bunsen::errors::Rule).
- A name that is not in a table is a
  [`LookupError`](bunsen::errors::LookupError), with the names there are:
  every `no X "y"; there are: ...` message comes from one.
- Text that did not parse is a [`ParseError`](bunsen::errors::ParseError),
  and the site chooses the category by where the text came from: outside
  data gives `Malformed`, and a request or the program's own text gives a
  `Constraint`, blamed on the user or the caller.
- A foreign error stays the cause. Do not format it into the message. An
  `io::Error` goes through [`sys_at`](bunsen::errors::sys_at), which also
  names the path. There is deliberately no `From<io::Error>`, because a bare
  `?` could not say which file failed. Any other foreign error goes through
  [`or_category`](bunsen::errors::ForeignResultExt::or_category), which
  states its category and a message of the caller's own:
  `serde_json::from_slice(&bytes).or_category(BunsenErrorCategory::Malformed,
  "a config.json")?`. The report prints the foreign error as "caused by", and
  [`find`](bunsen::errors::BunsenError::find) reaches it.

A subsystem with failures of its own that a caller may act on defines its
own cause type. The [complex handlers](./handlers.md) chapter covers that.

## Add context; do not re-wrap

A function that calls another and passes its error up adds a frame with
[`ResultContext`](bunsen::errors::ResultContext). It never rebuilds the
error with a longer message. Rebuilding loses the category and blame, unless
they are copied by hand, and loses the cause in any case. A specialist
further up then cannot find what it is looking for.

Code that must word an error in its own terms rewords it in place with
[`with_message`](bunsen::errors::BunsenError::with_message), which keeps
everything else: the category, blame, frames, cause and location. Advice for
the reader (what to set, what to run) goes in
[`with_help`](bunsen::errors::BunsenError::with_help), which the report prints
as `help:` lines; it is neither the message nor the evidence.

## Document it, and test it

A `try_x` function's `# Errors` section names each category it returns and
when, and the cause type where a caller may want it.
[STYLE.md](https://github.com/zspacelabs/bunsen/blob/main/STYLE.md#errors-try_x-and-x)
sets the rule. Its `x` twin panics with the report.

Each category a function documents gets a test that names it, with
[`ErrorMatcher`](bunsen::errors::testing::ErrorMatcher): the category, the
blame where the test is about it, plus the one phrase or cause field the test
is about.
