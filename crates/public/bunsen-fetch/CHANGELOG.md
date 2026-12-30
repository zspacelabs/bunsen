# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.49.0](https://github.com/zspacelabs/bunsen/compare/bunsen-fetch-v0.48.0...bunsen-fetch-v0.49.0) - 2026-12-30

### Other

- release v0.49.0 ([#1623](https://github.com/zspacelabs/bunsen/pull/1623))

## [0.48.0](https://github.com/zspacelabs/bunsen/compare/bunsen-fetch-v0.47.0...bunsen-fetch-v0.48.0) - 2026-12-21

### Added

- *(catalog)* `catalog-build`: a catalog layer built from its source, in bunsen ([#1407](https://github.com/zspacelabs/bunsen/pull/1407))

### Other

- *(fetch)* [**breaking**] `bunsen-fetch` returns `BunsenError`; `FetchFailure` is a `BunsenCause` ([#1475](https://github.com/zspacelabs/bunsen/pull/1475))

## [0.46.0](https://github.com/zspacelabs/bunsen/compare/bunsen-fetch-v0.45.0...bunsen-fetch-v0.46.0) - 2026-11-29

### Added

- *(fetch)* a Hub request carries the user's token, so gated repos load ([#974](https://github.com/zspacelabs/bunsen/pull/974))

## [0.42.0](https://github.com/zspacelabs/bunsen/compare/bunsen-fetch-v0.41.0...bunsen-fetch-v0.42.0) - 2026-11-13

### Added

- *(pretrained)* [**breaking**] the kits load from the built-in catalog ([#678](https://github.com/zspacelabs/bunsen/pull/678))

### Other

- *(data)* [**breaking**] the catalog, resource and build names ([#681](https://github.com/zspacelabs/bunsen/pull/681))
- test support chains through the repository's libraries, as dev-dependencies ([#639](https://github.com/zspacelabs/bunsen/pull/639))
- docs.rs builds bunsen's `nemo` and `fermion`, and `bunsen-fetch`'s `fetch` and `testing`; `bunsen-app` lists its features ([#638](https://github.com/zspacelabs/bunsen/pull/638))
- [**breaking**] the bundled-asset crates are ONNX binding crates, `crates/onnx/bind-{model}-onnx`, none published ([#416](https://github.com/zspacelabs/bunsen/pull/416))

## [0.40.0](https://github.com/zspacelabs/bunsen/compare/bunsen-fetch-v0.39.0...bunsen-fetch-v0.40.0) - 2026-10-23

### Added

- *(sortformer)* `hf:` repos that hold a `.nemo`, their config read first ([#339](https://github.com/zspacelabs/bunsen/pull/339))

### Other

- *(validation)* Silero's and Whisper's whole suites on the CPU, when asked, over a digest-keyed asset cache ([#346](https://github.com/zspacelabs/bunsen/pull/346))

## [0.39.0](https://github.com/zspacelabs/bunsen/compare/bunsen-fetch-v0.38.0...bunsen-fetch-v0.39.0) - 2026-10-17

### Fixed

- *(bunsen-fetch)* retry a build-time download that fails on the way ([#268](https://github.com/zspacelabs/bunsen/pull/268))

### Other

- *(fetch)* one fetch implementation for the cache and the build scripts ([#263](https://github.com/zspacelabs/bunsen/pull/263))
