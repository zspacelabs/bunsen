# Complex handlers

Most code handles an error by its category and blame alone
([Consuming errors](./consumers.md)). Some code has a recovery strategy of
its own, and needs facts that those do not carry. The disk cache, for
example, decides between retrying a URL and moving to the next mirror. This
chapter is about that code.

## Category and cause together

A specialist reads two things:

- the **category**, which it shares with every other consumer;
- a **cause type** it knows, which it reaches with
  [`find`](bunsen_errors::BunsenError::find). `find` walks the cause chain
  and returns the first error of the requested type.

The category keeps the ontology small. Generic consumers never see a
subsystem's cause types, so a subsystem can define them freely without
growing the set of categories everyone has to handle. The cause gives the
specialist a precise vocabulary that only it reads.

## The cache's mirror loop

The cache fetches a file from one or more URLs, through `bunsen-fetch`. Each
failure is a `BunsenError` whose cause is that crate's
[`FetchFailure`](bunsen_fetch::FetchFailure), and the loop reads category and
cause together:

- A `Transient` failure, such as a timeout, a server error or a
  truncated transfer, retries the same URL, within the cache's retry budget,
  and waits as long as a `Retry-After` header asked.
- An `Absent` failure means the URL is missing or forbidden. The loop moves to
  the next mirror.
- A download whose digest does not match the pin is a `Mismatch` to
  everyone else. To the cache, its cause says "this mirror served the wrong
  bytes", and the loop moves to the next mirror instead of retrying the same
  one.
- Anything else, such as `Refused` or `Sys`, stops the loop. No other mirror
  would help.

If every mirror fails, the loop reports them under the summary "could not
fetch" the file: one mirror's error as itself, several as one error that holds
each mirror's error, each naming its URL. Outside the cache, a consumer sees
only the category and blame of that aggregate: it is `Transient` only if every
mirror was unavailable, so a generic retry happens only when a retry could
help.

## Defining a cause type

A subsystem that needs this kind of handling defines a cause type next to
the code that uses it:

- **It owns its category mapping.** It implements
  [`BunsenCause`](bunsen_errors::BunsenCause), whose `category` (and
  `blame`, where it is not the category's default) is chosen from the variant
  in one place. Every `BunsenCause` converts into a `BunsenError` with
  `From`, so `?` works, and a site cannot build an error whose category and
  cause disagree.
- **It prints once.** Its `Display` is one line, and becomes the error's
  message; the report does not repeat it. Evidence with more to say than one
  line is its `details`, which become the error's details.
- **It is public, `#[non_exhaustive]`, and documented** in the `# Errors`
  sections of the functions that return it, so callers can find it.

The shared cause types in [`bunsen::errors`], such as
[`LookupError`](bunsen_errors::LookupError) and
[`DigestMismatch`](bunsen_errors::DigestMismatch), follow the same rules.

## Aggregates

A batch that goes on past its first failure records each one against its
subject in a [`Violations`](bunsen_errors::Violations), and reports them with
[`Multiple::collect`](bunsen_errors::Multiple::collect), under a summary the
caller writes: what the batch could not do, with no count in it. One collapse
rule applies everywhere:

- no failure is `Ok(())`;
- one failure is that error itself, under frames of its subject and the
  summary, with its own category, blame and cause;
- more are one error with a [`Multiple`](bunsen_errors::Multiple) cause,
  whose members are the `BunsenError`s themselves, each labelled by its
  subject, and whose message is the summary.

The aggregate's category and blame are one member's pair: the members' shared
pair when they all agree, and otherwise the most extreme member's, a bunsen
bug first. A blame change on the aggregate changes its own pair, not its
members'. A specialist reads each member's category and cause, for example to
retry only the parts of a batch that can succeed.

The report prints the aggregate as a tree: each member's label, then the
member's own report indented under it, so the reasons of a nested batch (the
mirrors of each file of a resource set) reach the reader:

```text
error[Transient/Environment]: not every remote resource landed
  at src/data/resources/cache.rs:1022:20
  | weights:
  |   error[Transient/Environment]: could not fetch /cache/model.safetensors
  |     at src/data/cache/disk_cache.rs:385:19
  |     | error[Transient/Environment]: https://a/model.safetensors: HTTP status 503
  |     |   at bunsen-fetch/src/fetch.rs:326:10
  |     | error[Transient/Environment]: https://b/model.safetensors: timed out
  |     |   at bunsen-fetch/src/fetch.rs:310:14
  | config:
  |   error[Transient/Environment]: skipped: an earlier failure stopped the batch
  |     at src/data/resources/cache.rs:1001:25
  while whisper (src/data/resources/cache.rs:1022:34)
```

## Keep the chain intact

`find` sees only what is still a typed error. Text loses it:

- formatting an error into a new message, instead of adding a frame;
- joining a list of errors into one string, instead of using `Multiple`;
- sending an error across a thread as a `String`. `BunsenError` is `Clone`,
  shared behind an `Arc`, so send the error itself.

One boundary cannot be helped. A serde (de)serializer accepts only a message
for its own error type, so an error that crosses serde arrives as text.

`find` matches type identity: a cause type from a second,
semver-incompatible copy of bunsen in the same build is a different type,
and is not found.

## Run containers

A long-running service, or one that loads and runs graphs dynamically, calls
the `try_x` half of bunsen's operations, and treats bugs as the failure of
one job, not the process: it logs the report and moves on. To contain the
panics of code that does panic, it wraps the job in a `catch_unwind`
boundary and turns the panic into an error blamed on the caller, with the
panic text as its message. Blame passes at that boundary like any other. The
container knows whether a job's input came from outside, and passes the blame
on accordingly.
