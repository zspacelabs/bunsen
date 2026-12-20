# Errors

Every fallible bunsen function returns a
[`BunsenResult`](bunsen_errors::BunsenResult), and every failure is a
[`BunsenError`](bunsen_errors::BunsenError). This section explains how the
error is shaped and why, from three points of view, one per chapter:

- [Consuming errors](./errors/consumers.md): code that calls bunsen and
  receives errors. It needs to know what to do with one, and how to show one
  to a person.
- [Producing errors](./errors/producers.md): code that builds errors. It
  needs to know which category to pick, who to blame, what to put in the
  message, and what belongs in a cause.
- [Complex handlers](./errors/handlers.md): subsystems with a recovery
  strategy of their own, such as the cache that tries another mirror. They
  need typed facts that generic code never reads.

The reference for all of it, with compiled examples, is the docs of
[`bunsen_errors`], the burn-free crate that holds the error model.
[`bunsen::errors`] re-exports it, the same types under both paths, and adds
bunsen's own cause types and `try_x` pairs.

## The shape of an error

An error has six parts:

- a **category**, a
  [`BunsenErrorCategory`](bunsen_errors::BunsenErrorCategory), which says
  what happened: a rule broke, a key is absent, a resource is malformed, the
  network is down;
- a **blame**, a [`BunsenBlame`](bunsen_errors::BunsenBlame), which says who
  must change for the operation to succeed: the calling code, bunsen, the
  user, a resource, the environment;
- a one-line **message**, which says what went wrong;
- optional multi-line **details**, the evidence: a diff, a dump, a list;
- the **frames** of context it gathered on its way up, each saying what a
  layer was doing, with that layer's source location;
- an optional **cause**: a typed fact, such as which key a lookup missed, or
  the foreign error underneath.

The category and the blame are the only parts generic code branches on. What
a generic consumer does derives from the pair: a bug, blamed on the caller or
on bunsen, is escalated; a transient failure is retried; an absent key or an
unsupported request falls back; the rest is reported to whoever the blame
names. There are few categories on purpose: a generic consumer must be able
to handle each one without knowing which subsystem raised it. What went wrong
in detail is the job of the message and the cause.

## Why two axes

What happened and who is at fault are different questions, and they are
known in different places. The check that a stride is not zero knows a rule
broke; it cannot know whether a program built the config, or a person typed
it. The layer that read the config from a file knows that. So the raising
site states the category, with its usual blame, and a boundary that knows
where a value came from changes the blame: it never has to rebuild the error
to do it.

## Why categories, and not a variant per failure

A variant per failure grows with every subsystem. It forces each consumer to
know every subsystem's vocabulary, and turns every new failure into a
breaking change. It also invites a catch-all variant that ends up holding
unrelated failures, which callers then tell apart by reading message text.

Bunsen's errors separate the two questions. *What should I do about it?* is
the category and blame, which are small. *What exactly happened?* is the
cause, which a subsystem defines for itself and only the code that wants it
reads. The [complex handlers](./errors/handlers.md) chapter shows the second
question at work.

## Why context is separate from the message

An error passes through several layers on its way to a person, and each
layer knows something the layer below it does not: the model being loaded,
the shard set, the block index. Adding that knowledge by formatting the
error into a new message loses the original category, blame and cause, and the result
cannot be matched or retried correctly. Frames add the knowledge without
touching the error itself. Together they make the report a *logical
traceback*: the layers that chose to say something, with their source
locations, in release builds, and across threads.
