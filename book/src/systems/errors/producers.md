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

`Other` is the bail-out for a foreign error whose meaning cannot be seen.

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
[`blame_passed(BunsenBlame::User)`](bunsen::errors::BunsenError::blame_passed).
A handful of boundaries do this: loaders, command-line parsers,
deserializers. `blame_passed` changes only a `Caller` or `Unknown` blame, so
a bug of bunsen's own, or a failure of the world, keeps its blame through any
boundary. The alternative would be to make every check guess where its input
came from.

## One line, then the evidence

A message is one line, written for a person: what went wrong, naming the
thing it went wrong with. Evidence goes in the
[details](bunsen::errors::BunsenError::with_details): the values that
differ, the config that was rejected, the shards that are missing. Details
print only in the report.

This split keeps log lines readable and test expectations stable. A
`{:#?}` dump in a message breaks both.

## Put facts in causes

A fact that a program may want to read belongs in a typed cause, not only in
the text:

- A check that a value breaks is a
  [`ConstraintError`](bunsen::errors::ConstraintError): the owner, the field,
  and the [`Rule`](bunsen::errors::Rule).
- A name that is not in a table is a
  [`LookupError`](bunsen::errors::LookupError), with the names there are.
  The four "no such X; there are: ..." messages in the crate all come from
  it.
- Text that did not parse is a [`ParseError`](bunsen::errors::ParseError),
  and the site chooses the category by where the text came from: outside
  data gives `Malformed`, and a request or the program's own text gives a
  `Constraint`, blamed on the user or the caller.
- A foreign error stays the cause. Do not format it into the message. An
  `io::Error` goes through [`sys_at`](bunsen::errors::sys_at), which also
  names the path. There is deliberately no `From<io::Error>`, because a bare
  `?` could not say which file failed.

A subsystem with failures of its own that a caller may act on defines its
own cause type. The [complex handlers](./handlers.md) chapter covers that.

## Add context; do not re-wrap

A function that calls another and passes its error up adds a frame with
[`ResultContext`](bunsen::errors::ResultContext). It never rebuilds the
error with a longer message. Rebuilding loses the category and blame, unless
they are copied by hand, and loses the cause in any case. A specialist
further up then cannot find what it is looking for.

## Document it, and test it

A `try_x` function's `# Errors` section names each category it returns and
when, and the cause type where a caller may want it.
[STYLE.md](https://github.com/zspacelabs/bunsen/blob/main/STYLE.md#errors-try_x-and-x)
sets the rule. Its `x` twin panics with the report.

Each category a function documents gets a test that names it, with
[`ErrorMatcher`](bunsen::errors::testing::ErrorMatcher): the category, the
blame where the test is about it, plus the one phrase or cause field the test
is about.
