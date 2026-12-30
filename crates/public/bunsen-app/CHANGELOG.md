# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.49.0](https://github.com/zspacelabs/bunsen/compare/bunsen-app-v0.48.0...bunsen-app-v0.49.0) - 2026-12-30

### Other

- *(bunsen, bunsen-app)* a wgpu listing does not start the runtime to ask memory it cannot report ([#1612](https://github.com/zspacelabs/bunsen/pull/1612))

## [0.48.0](https://github.com/zspacelabs/bunsen/compare/bunsen-app-v0.47.0...bunsen-app-v0.48.0) - 2026-12-21

### Added

- *(bunsen)* the accelerator features turn on `cube-kernels`; fusion through bunsen's `fusion` ([#1509](https://github.com/zspacelabs/bunsen/pull/1509))
- *(errors)* [**breaking**] the brief report, advice as help, and the binaries' exit codes ([#1472](https://github.com/zspacelabs/bunsen/pull/1472))
- [**breaking**] every `--model` and fetch name is a lookup expression; `--help` orients to it ([#1429](https://github.com/zspacelabs/bunsen/pull/1429))
- *(catalog)* [**breaking**] the process catalog, and `--catalog-ext-path` / `--catalog-ext-yaml` ([#1405](https://github.com/zspacelabs/bunsen/pull/1405))
- *(bunsen-app)* [**breaking**] one `PresetArgs`; `--preset a,b` and `--on`/`--off` everywhere ([#1384](https://github.com/zspacelabs/bunsen/pull/1384))
- *(bunsen-app)* `ModelRunArgs`, a model run's four flag groups as one ([#1382](https://github.com/zspacelabs/bunsen/pull/1382))

### Fixed

- *(bunsen, bunsen-app)* `video depth live` on macOS: builds, and opens an `avfoundation` camera at a rate it offers ([#1542](https://github.com/zspacelabs/bunsen/pull/1542))

### Other

- [**breaking**] fallible constructors named try_new/try_with_*; infallible default factories; DynTensor bounds its rank at wrap time ([#1494](https://github.com/zspacelabs/bunsen/pull/1494))
- [**breaking**] Result-returning lookups and checks named try_/check_; panicking test helpers assert_* ([#1493](https://github.com/zspacelabs/bunsen/pull/1493))
- *(catalog)* [**breaking**] contracts extend an abstract `$base`; `timm-classifier` and `yolo-dense` ([#1491](https://github.com/zspacelabs/bunsen/pull/1491))
- *(errors)* [**breaking**] fallible functions under panicking names become `try_x` ([#1478](https://github.com/zspacelabs/bunsen/pull/1478))
- *(errors)* [**breaking**] `data`'s `try_validate`s, `tokenizers` errors as causes, `WeightsCacheArgs::try_init` ([#1477](https://github.com/zspacelabs/bunsen/pull/1477))
- *(errors)* [**breaking**] `with_message`, `with_help`, and `ForeignResultExt` for foreign errors ([#1469](https://github.com/zspacelabs/bunsen/pull/1469))
- *(errors)* [**breaking**] the written rules, and the sites they move ([#1466](https://github.com/zspacelabs/bunsen/pull/1466))
- *(errors)* [**breaking**] `BunsenErrorCategory` and `BunsenBlame`: what happened, and who must change ([#1464](https://github.com/zspacelabs/bunsen/pull/1464))
- [**breaking**] `hf:` refs go; a model outside the catalog loads from a probed extension ([#1422](https://github.com/zspacelabs/bunsen/pull/1422))
- *(bunsen-tool)* [**breaking**] Whisper's flags are the only ASR family flags ([#1404](https://github.com/zspacelabs/bunsen/pull/1404))
- *(bunsen)* [**breaking**] model selection's clap-free half in core, its flags in `bunsen-app` ([#1402](https://github.com/zspacelabs/bunsen/pull/1402))
- *(bunsen)* [**breaking**] one rendering of a build's presets, facts and dtypes ([#1388](https://github.com/zspacelabs/bunsen/pull/1388))

## [0.47.0](https://github.com/zspacelabs/bunsen/compare/bunsen-app-v0.46.0...bunsen-app-v0.47.0) - 2026-12-03

### Added

- *(catalog-cli)* `catalog revisions`, `resolve row@revision`; validate's `@` segment ([#1234](https://github.com/zspacelabs/bunsen/pull/1234))

### Fixed

- *(bunsen-app)* a backend feature turns on bunsen's, so a GPU reports its memory and a chosen model is held to it ([#1262](https://github.com/zspacelabs/bunsen/pull/1262))

## [0.46.0](https://github.com/zspacelabs/bunsen/compare/bunsen-app-v0.45.0...bunsen-app-v0.46.0) - 2026-11-29

### Added

- *(cache)* `cache gc`, removing what no load needs ([#1094](https://github.com/zspacelabs/bunsen/pull/1094))
- *(cache)* [**breaking**] `ConvertedWeights`, a policy for converted copies, in place of the bool ([#1090](https://github.com/zspacelabs/bunsen/pull/1090))

### Other

- *(tool)* [**breaking**] catalog selection as `--select` expressions; `--model list` and `--select-help` ([#1145](https://github.com/zspacelabs/bunsen/pull/1145))
- *(assertions)* `expect_variant!`, `assert_config_eq`, `assert_rekeys` ([#1064](https://github.com/zspacelabs/bunsen/pull/1064))

## [0.45.0](https://github.com/zspacelabs/bunsen/compare/bunsen-app-v0.44.0...bunsen-app-v0.45.0) - 2026-11-24

### Added

- *(cache)* converted weights, kept by the cache and loaded instead of the checkpoint ([#947](https://github.com/zspacelabs/bunsen/pull/947))
- *(app)* --cpus pins an accelerator's process under one L3 cache ([#942](https://github.com/zspacelabs/bunsen/pull/942))

## [0.43.0](https://github.com/zspacelabs/bunsen/compare/bunsen-app-v0.42.0...bunsen-app-v0.43.0) - 2026-11-22

### Added

- *(cache)* a fetch retries three times by default ([#855](https://github.com/zspacelabs/bunsen/pull/855))
- *(bunsen-app)* `--min-precision` and `--init-dtype` ([#731](https://github.com/zspacelabs/bunsen/pull/731))

### Other

- crutcher/precision flags examples ([#733](https://github.com/zspacelabs/bunsen/pull/733))

## [0.42.0](https://github.com/zspacelabs/bunsen/compare/bunsen-app-v0.41.0...bunsen-app-v0.42.0) - 2026-11-13

### Added

- *(resources)* provider descriptions, Hub mirrors, digest-filed downloads, and the cards rebuilt ([#686](https://github.com/zspacelabs/bunsen/pull/686))
- *(datasets)* [**breaking**] datasets are catalog builds ([#684](https://github.com/zspacelabs/bunsen/pull/684))
- *(bunsen-tool)* [**breaking**] chat, decide and ASR choose on the catalog pipeline ([#679](https://github.com/zspacelabs/bunsen/pull/679))
- *(pretrained)* [**breaking**] the kits load from the built-in catalog ([#678](https://github.com/zspacelabs/bunsen/pull/678))
- *(catalog)* the build catalog and its document format ([#676](https://github.com/zspacelabs/bunsen/pull/676))
- *(bunsen-tool)* [**breaking**] `asr` is the `speech` feature, on by default; bunsen-tool and bunsen-app no longer take bunsen's defaults ([#646](https://github.com/zspacelabs/bunsen/pull/646))
- *(validation)* [**breaking**] Qwen3-ASR by profile; the cache records when a file was last used, and `cache clear --age` ([#453](https://github.com/zspacelabs/bunsen/pull/453))
- *(bunsen-tool)* [**breaking**] `bunsen-tool`, bunsen's models on the command line; `bunsen-asr` is `bunsen-tool asr`, and its cache `bunsen-tool cache` ([#446](https://github.com/zspacelabs/bunsen/pull/446))

### Other

- rework names and containment ([#692](https://github.com/zspacelabs/bunsen/pull/692))
- mod.rs is namespace only; per-variant dispatch lives on the enum ([#691](https://github.com/zspacelabs/bunsen/pull/691))
- *(data)* [**breaking**] the catalog, resource and build names ([#681](https://github.com/zspacelabs/bunsen/pull/681))
- *(data)* [**breaking**] the `data` tree: resources, catalog, formats, builds, datasets ([#680](https://github.com/zspacelabs/bunsen/pull/680))
- test support chains through the repository's libraries, as dev-dependencies ([#639](https://github.com/zspacelabs/bunsen/pull/639))
- docs.rs builds bunsen's `nemo` and `fermion`, and `bunsen-fetch`'s `fetch` and `testing`; `bunsen-app` lists its features ([#638](https://github.com/zspacelabs/bunsen/pull/638))
- *(bunsen-app)* [**breaking**] the device arguments report `BunsenError`s; `bunsen-asr`'s own `DeviceArgs` goes, and `bunsen-chat` takes the precision flags ([#413](https://github.com/zspacelabs/bunsen/pull/413))

## [0.40.0](https://github.com/zspacelabs/bunsen/compare/bunsen-app-v0.39.0...bunsen-app-v0.40.0) - 2026-10-23

### Fixed

- *(asr)* exit with the device idle: `burner::device::DeviceSession`, opened through `bunsen-app` ([#363](https://github.com/zspacelabs/bunsen/pull/363))

### Other

- *(logging)* replace `stderrlog` with `env_logger`, add custom logging policies ([#303](https://github.com/zspacelabs/bunsen/pull/303))

## [0.39.0](https://github.com/zspacelabs/bunsen/compare/bunsen-app-v0.38.0...bunsen-app-v0.39.0) - 2026-10-17

### Added

- [**breaking**] publish bunsen-app and bunsen-asr ([#291](https://github.com/zspacelabs/bunsen/pull/291))

### Other

- *(device)* simplify backend selection and feature gating ([#298](https://github.com/zspacelabs/bunsen/pull/298))
