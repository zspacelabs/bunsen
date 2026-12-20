# bunsen-errors

The error model of [bunsen](https://crates.io/crates/bunsen), without burn: `BunsenError`, its categories (what
happened) and blames (who must change), typed causes, context frames, and the full and brief reports. bunsen
re-exports it as `bunsen::errors`, the same types under both paths, so a crate that raises or reads bunsen's errors
without needing its tensors depends on this one alone.

- `no_std`, on `core` and `alloc`; the default `std` feature adds the `io::Error` adapters and a bug's backtrace.
- `testing`: `ErrorMatcher`, a [googletest](https://crates.io/crates/googletest) matcher that checks only the parts
  of an error a test cares about.

## License

Distributed under the terms of both the MIT license and the Apache License (Version 2.0).
