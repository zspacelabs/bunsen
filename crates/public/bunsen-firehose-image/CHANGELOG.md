# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.49.0](https://github.com/zspacelabs/bunsen/compare/bunsen-firehose-image-v0.48.0...bunsen-firehose-image-v0.49.0) - 2026-12-30

### Other

- release v0.49.0 ([#1623](https://github.com/zspacelabs/bunsen/pull/1623))

## [0.48.0](https://github.com/zspacelabs/bunsen/compare/bunsen-firehose-image-v0.47.0...bunsen-firehose-image-v0.48.0) - 2026-12-21

### Other

- [**breaking**] fallible constructors named try_new/try_with_*; infallible default factories; DynTensor bounds its rank at wrap time ([#1494](https://github.com/zspacelabs/bunsen/pull/1494))
- *(errors)* [**breaking**] `BunsenErrorCategory` and `BunsenBlame`: what happened, and who must change ([#1464](https://github.com/zspacelabs/bunsen/pull/1464))

## [0.46.0](https://github.com/zspacelabs/bunsen/compare/bunsen-firehose-image-v0.45.0...bunsen-firehose-image-v0.46.0) - 2026-11-29

### Added

- *(images)* image files in `support::images`, and the eval transform from a file ([#967](https://github.com/zspacelabs/bunsen/pull/967))

### Other

- every device test is guarded and `#[serial]`, and so is every device-RNG test ([#1136](https://github.com/zspacelabs/bunsen/pull/1136))
- no code in the other crates' `mod.rs` files ([#1115](https://github.com/zspacelabs/bunsen/pull/1115))
- *(matching)* the matcher core in `support::testing::matching`; a shorthand per error kind; `constraint` ([#1062](https://github.com/zspacelabs/bunsen/pull/1062))

## [0.42.0](https://github.com/zspacelabs/bunsen/compare/bunsen-firehose-image-v0.41.0...bunsen-firehose-image-v0.42.0) - 2026-11-13

### Other

- test support chains through the repository's libraries, as dev-dependencies ([#639](https://github.com/zspacelabs/bunsen/pull/639))

## [0.40.0](https://github.com/zspacelabs/bunsen/compare/bunsen-firehose-image-v0.39.0...bunsen-firehose-image-v0.40.0) - 2026-10-23

### Other

- release v0.39.0 ([#299](https://github.com/zspacelabs/bunsen/pull/299))

## [0.39.0](https://github.com/zspacelabs/bunsen/compare/bunsen-firehose-image-v0.38.0...bunsen-firehose-image-v0.39.0) - 2026-10-17

### Other

- release v0.39.0 ([#245](https://github.com/zspacelabs/bunsen/pull/245))

## [0.38.0](https://github.com/zspacelabs/bunsen/compare/bunsen-firehose-image-v0.37.0...bunsen-firehose-image-v0.38.0) - 2026-10-07

### Added

- *(firehose)* [**breaking**] replace anyhow with BunsenError ([#242](https://github.com/zspacelabs/bunsen/pull/242))
- [**breaking**] migrate to burn 0.22 ([#239](https://github.com/zspacelabs/bunsen/pull/239))

## [0.37.0](https://github.com/zspacelabs/bunsen/compare/bunsen-firehose-image-v0.36.1...bunsen-firehose-image-v0.37.0) - 2026-10-06

### Added

- [**breaking**] reconcile the book and rustdoc; restructure modules; fix defects ([#237](https://github.com/zspacelabs/bunsen/pull/237))

## [0.35.1](https://github.com/zspacelabs/bunsen/compare/bunsen-firehose-image-v0.35.0...bunsen-firehose-image-v0.35.1) - 2026-09-22

### Other

- release v0.35.0 ([#226](https://github.com/zspacelabs/bunsen/pull/226))

## [0.35.0](https://github.com/zspacelabs/bunsen/compare/bunsen-firehose-image-v0.34.2...bunsen-firehose-image-v0.35.0) - 2026-09-22

### Other

- release v0.35.0 ([#224](https://github.com/zspacelabs/bunsen/pull/224))

## [0.34.1](https://github.com/zspacelabs/bunsen/compare/bunsen-firehose-image-v0.34.0...bunsen-firehose-image-v0.34.1) - 2026-09-22

### Other

- release v0.34.0 ([#220](https://github.com/zspacelabs/bunsen/pull/220))

## [0.34.0](https://github.com/zspacelabs/bunsen/compare/bunsen-firehose-image-v0.33.0...bunsen-firehose-image-v0.34.0) - 2026-09-22

### Other

- release v0.34.0 ([#218](https://github.com/zspacelabs/bunsen/pull/218))

## [0.33.0](https://github.com/zspacelabs/bunsen/compare/bunsen-firehose-image-v0.32.0...bunsen-firehose-image-v0.33.0) - 2026-09-21

### Other

- Implement GPU test serialization and memory pool cleanup ([#204](https://github.com/zspacelabs/bunsen/pull/204))
- Refactor tests: replace `Default::default()` with `default_device()` or `backend_device()` across multiple modules for device initialization consistency. ([#196](https://github.com/zspacelabs/bunsen/pull/196))

## [0.31.0](https://github.com/zspacelabs/bunsen/compare/bunsen-firehose-image-v0.30.1...bunsen-firehose-image-v0.31.0) - 2026-09-03

### Added

- [**breaking**] Whisper reference parity, and split bundled assets from model validation ([#163](https://github.com/zspacelabs/bunsen/pull/163))

## [0.22.0](https://github.com/zspacelabs/bunsen/compare/bunsen-firehose-image-v0.21.3...bunsen-firehose-image-v0.22.0) - 2026-06-05

### Other

- firehose docs ([#40](https://github.com/zspacelabs/bunsen/pull/40))
- crutcher/chatloader ([#38](https://github.com/zspacelabs/bunsen/pull/38))
- Partial impl of bunsen::data::cache ([#34](https://github.com/zspacelabs/bunsen/pull/34))
