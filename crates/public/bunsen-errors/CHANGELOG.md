# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.48.0](https://github.com/zspacelabs/bunsen/compare/bunsen-errors-v0.47.0...bunsen-errors-v0.48.0) - 2026-12-21

### Other

- [**breaking**] fallible constructors named try_new/try_with_*; infallible default factories; DynTensor bounds its rank at wrap time ([#1494](https://github.com/zspacelabs/bunsen/pull/1494))
- [**breaking**] Result-returning lookups and checks named try_/check_; panicking test helpers assert_* ([#1493](https://github.com/zspacelabs/bunsen/pull/1493))
- *(fetch)* [**breaking**] `bunsen-fetch` returns `BunsenError`; `FetchFailure` is a `BunsenCause` ([#1475](https://github.com/zspacelabs/bunsen/pull/1475))
- *(errors)* `bunsen-errors`, the error model as a burn-free crate ([#1474](https://github.com/zspacelabs/bunsen/pull/1474))
