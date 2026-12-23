# validation

A Cargo workspace of its own, apart from the bunsen workspace at the
repository root, of expensive validation crates, one per problem (the kits'
task: `classification`, `detection`, `segmentation`, `depth`, `generation`,
`decision`, `asr`, `diarization`, `vad`, `tts`): each holds that task's kits
to independent references, a Rust model `burn-onnx` generates
from upstream's ONNX export, and to upstream's own checkpoints. Every asset
comes through a `bind-*-onnx` crate, fetched at build time and digest-pinned.

```text
onnx/bind-{model}-onnx/            each model's checkpoints and ONNX export, and the reference generated from it
onnx/rewrite-genai-onnx/           the onnxruntime-genai graph rewrite the bind crates' build scripts share
models.yml, profiles/               the validation schedule of models and the profiles that choose from it
tolerances.yml                     the tolerance ledger: each named tolerance's worst measurement, written by `cargo validate run`
catalog_builder/                   `cargo catalog`: builds bunsen's built-in catalog from its probe contracts (probe_contracts/)
models/{task}-model-validation/    each problem's cross-checks, by group and family (below)
tools/validate/                    `cargo validate`: runs the crates under a profile; its schedule and profile reading is a library too
tools/timing/                      `cargo timing`: times the kits' decodes on the catalog's checkpoints
tools/*.py                         every fixture generator (models/*/testdata/{group}/{family} and the kits' testdata), and the modules they share
tools/agpl/                        the probes, generators and shared module that import AGPL-3.0 references; AGPL-3.0 themselves (its LICENSE)
```

No command in the bunsen workspace builds anything here. Run a crate from
this directory, or from the root with `--manifest-path validation/Cargo.toml`
(the `cargo make` tasks below do). The crates depend on bunsen's by path;
`Cargo.lock` here is this workspace's own, and must build bunsen's crates at
the versions the root `Cargo.lock` has (`tools/check_validation_lock.py`,
which prints the refresh when it fails).

Nothing here fetches by default: `cargo test` here, with the default
features, runs the fixture checks and fetches nothing. CI builds nothing
here; `cargo make check-validation` runs those checks, with clippy and the
formatting check, by hand. Each crate's features opt in:

| feature | fetches | compiles |
|---|---|---|
| `checkpoints` | the checkpoints, at run time, by the tests that read them, through bunsen's pinned rows into the weights cache | the tests against the checkpoints |
| `{family}-reference` | the family's ONNX reference and the bundle the conversion is cross-checked with, at build time | the reference checks, and the checks of the bundle |
| `gpu-tests` | nothing | the tests that run a model on a backend |

| command | what it runs |
|---|---|
| `cargo make validate` | the models `VALIDATION_PROFILE` chooses (default `small-core`), every crate ("Choosing what to validate", below) |
| `cargo make validate-cpu` | Silero's and Whisper's checks on the checkpoints alone, on the CPU (~150 MB) |
| `cargo make validate-ci` | the stream drivers on the smallest models, on the CPU: the `ci` profile (~0.6 GB); `validation.yml` runs this when asked: from the Actions tab, or for a PR labelled `validate` |
| `cargo make validate-<model>` | one family's every model (`large-all`, `--select` its test path), optimized, with debug assertions (the `validate` cargo profile), on `VALIDATION_BACKEND` (default `wgpu`) |
| `cargo make validate-all` | every model's whole suite (~95 GB on a cold cache) |

`<model>` is `silero`, `whisper`, `parakeet`, `qwen3-asr`, `qwen3`, `sortformer`, `voxtral`, `nanochat`, `zonos3`, `qwen3-tts` or `voxcpm`.

## Crates, groups and families

A crate is a problem; under it, a test's path names the **group**, the model
type its kit builds (`lm_decoder` for an `LmDecoderModel`, `conv_net` for a
`ConvNetModel`; a kit whose model is its own is a group of its own, named for
it), then the **family**: a language model's family (`qwen3`, `olmo`), bunsen's
`lm_families` table, a set of the catalog's family groups; else the kit
(`resnet`). Then its check and row:
`generation`'s `lm_decoder::qwen3::greedy::qwen3_0_6b`,
`classification`'s `vision_encoder::beit::beit_base_patch16_224_in22k_ft_in22k_in1k`.
A family's code is `src/{group}/{family}/`, its fixtures
`testdata/{group}/{family}/`, its half-precision checks
`tests/cuda_bf16/{group}/{family}.rs` (or `cuda_f16`). A family whose checks
are suites of their own has a level more (OLMo's `lm_decoder::olmo::olmicro`
and `lm_decoder::olmo::olmoe`). A reference ecosystem is a family's
(`classification`'s timm families and its Ultralytics one share the crate's
checks); the generators stay grouped by ecosystem under `tools/`.

```text
classification   conv_net: resnet, resnetv2, regnet, res2net, resnest, sknet, yolo_cls
                 vision_encoder: vit, deit, beit, cait, xcit
                 staged_vision_encoder: swin_v1, swin_v2
detection        dense_prediction: yolo_det
segmentation     dense_prediction: yolo_sem
depth            dense_prediction: yolo_depth, depth_anything
generation       lm_decoder: qwen3, qwen3_5, gemma, llama, olmo (olmicro, olmoe)
                 mllama: mllama
                 nanochat: nanochat
decision         laya: laya
asr              whisper: whisper; parakeet: parakeet; qwen3_asr: qwen3_asr; voxtral: voxtral
diarization      sortformer: sortformer
vad              silero_vad: silero_vad
tts              qwen3_tts: qwen3_tts; voxcpm: voxcpm; zonos3: zonos3
```

The group and family are the kits' code's: `cargo validate check` holds each
family's test path to its rows' kit, its construct's model type and the row's
language model family, else the kit's name (`tools/validate/src/families.rs`).

## Choosing what to validate

A machine validates what it can hold, chosen by a **profile** from a
**validation schedule** of the models, and run by `cargo validate` (`tools/validate`, a
Rust tool in this workspace: the Rust toolchain is all it needs) through
`cargo test`, under this workspace's `validate` cargo profile: release's
optimization, with `debug_assert!`, the contract checks gated on
`debug_assertions` and overflow panics kept. Every crate's tests fetch their checkpoints at run time, through bunsen's own
pinned rows into the weights cache (`BUNSEN_CACHE_DIR`, or the user's cache
directory), so a model is fetched once, when its first test runs, and shared
with everything else that loads it through bunsen. Only a crate's ONNX
reference is a build-time asset, with the bundle of checkpoints the
conversion is cross-checked with: bundling is for verification alone, so it
comes in only under its family's `{family}-reference`. `BUNSEN_VALIDATE_OFFLINE=1` keeps the tests
off the network.

```sh
cargo make validate                                   # VALIDATION_PROFILE, else small-core
VALIDATION_PROFILE=medium-core VALIDATION_BACKEND=cuda cargo make validate
cd validation
cargo validate list --profile medium-core             # what it chooses, and the GB
cargo validate run  --profile my-box.yml --select generation::lm_decoder::qwen3
cargo validate run  --profile medium-core --select generation::lm_decoder   # a group
cargo validate run  --profile large-all --select generation::lm_decoder::qwen3::qwen3_0_6b   # a row
cargo validate run  --profile ci --dry-run            # build and list; print the chosen tests
cargo validate run  --profile medium-core --nextest   # through cargo nextest: a process per test
cargo validate check                                  # the schedule against the tests
cargo validate check --cuda                           # with the bf16 and f16 binaries, which need cuda
```

`cargo validate` is an alias (`.cargo/config.toml`) for
`cargo run -q -p validate --`; from the root,
`cargo run -q --manifest-path validation/Cargo.toml -p validate -- ...`.
A run builds each chosen crate's test targets, lists their tests, and runs
the chosen ones one at a time, by exact name; it runs every crate before
it reports, and fails if any did.

Every crate is built before any test runs, and the run prints a progress line
to stderr after each build and each target's `cargo test`: whole lines, no
redraw or colour, each starting `[validate] `, so a log the run is redirected
to can be followed and grepped (`grep '^\[validate\] ' validate.log`):

```text
[validate] build 1/2; generation-model-validation on wgpu ok in 3m10s; elapsed 3m10s
[validate] 0/48 (0%); start: 7 targets; elapsed 4m01s; eta ~31m
[validate] 12/48 (25%); target 3/7 generation-model-validation --lib on wgpu ok in 41s; elapsed 8m02s; eta ~23m
[validate] 48/48 (100%); done: 7 targets, 0 failed; elapsed 39m10s
```

The counts are tests; `elapsed` is since the run began, its builds included;
`eta` is the time the targets not yet run should take (`?` with nothing to go
by). A target that passes records its time, a share per test, in
`target/validate/timings.json` (under `CARGO_TARGET_DIR` when set), keyed by
backend, package, target and test, and saved after each target, so an
interrupted run counts too. A test with no recorded time is estimated at the
mean of the tests run so far (before any, of the tests with a time). The file
is a cache: a missing or unreadable one is no history, and deleting it is
safe. `--dry-run` ends with the start line, its `eta` from the recorded times.
`--nextest` prints no progress line; nextest reports its own.

### The validation schedule: `models.yml`

One entry per model a family checks, under the crate and the family's test
path (`families: {lm_decoder::qwen3: {models: ...}}`), the model's id being
bunsen's row name (one family's in a crate):

| key | meaning |
|---|---|
| `size` | `small` (fetches up to ~1 GB, its reference included), `medium` (up to ~10 GB) or `large` |
| `gb` | what it fetches on a cold cache |
| `core` | whether it is a representative: the one model for an architecture variation the kit has; the others repeat one |
| `reference` | whether its tests need its family's ONNX reference, the family's `reference` feature |
| `dtypes` | what it is checked in: `f32`, and the half precision its checkpoint stores, `bf16` (the LM rows) or `f16` (the Ultralytics rows), whose checks are the `cuda_bf16` or `cuda_f16` test binaries, on `cuda` alone; a run chooses a model only in one of them, so an `f32` run skips a `bf16`-only model and a `bf16` run an Ultralytics row |
| `varies` | the variation it stands for (`core`), or repeats |
| `backend` | optional: the backend it is checked on whatever the run's; `flex`, the CPU, for a model too large for a card (checked in `f32` alone) |
| `checks` | optional: the kinds of check its tests have; default `[model, driver]`. `cargo validate check` holds a model to a test of each kind it names beyond those |

A crate's entry names its `package` and the `features` always on when it
runs; a family's, its `reference` feature (`whisper-reference`) and its
`models`.

### Profiles: `profiles/*.yml`

A profile chooses models from the validation schedule by **selectors**, each matching a
model when every key it has does: `crate`, `group` and `family` (its test
path's levels), `model`, `size` (one or a list), `core`, and `backend` (the model's pin; a model with none matches no `backend`
selector). What it chooses is everything its `include` selectors match, less
everything its `deny` selectors match, added to what each profile it
`extends` chooses (a deny removes from those too).

```yaml
extends: medium-core                   # a profile, or a list of them
include:
  - {crate: generation, model: qwen3-1.7b}
deny:
  - {family: voxtral}
dtypes: [f32, half]                    # default [f32]; of f32, bf16, f16, half; halves on cuda alone
checks: [model, driver]                # the default; of model, driver, load, smoke; only `model` builds an ONNX reference
backend: cuda                          # the default for --backend
```

The shipped profiles are cumulative: `small-core`, `small-all`,
`medium-core`, `medium-all`, `large-core` and `large-all`, each `-core` the
representatives up to that size and each `-all` every model up to it.
`ci` is the stream drivers on the smallest models, on the CPU: what CI runs.
`cpu-large` is the models pinned to the CPU (`backend: flex`), their `load` and
`smoke` checks: the models too large for a card.

`incremental` is medium-core less the five representatives whose cost is a
variation only they carry: Gemma 3 4B's and Gemma 2's (f32 on the CPU, as their
tables bind no wgpu buffer), Qwen3.5 4B's, and the ONNX stage-by-stage checks of
Parakeet's and Qwen3-ASR's base weights. Every kit with a representative up to
medium size keeps one (OLMoE's, Llama 3.2 Vision's and Voxtral's are larger),
and every half-precision check except Gemma 2's stays. The profile file names what each denied row stands
for. When to run which:

| run | profile |
|---|---|
| a stack's top, before its PRs are marked ready | `incremental`, wgpu f32 and cuda half (`VALIDATION_DTYPES=half`) |
| a stack's top that touches a variation `incremental` denies | `medium-core` |
| before a release | `medium-core` |
`profiles/example-machine.yml` is one machine's. A profile is named by
`--profile` (a name here, or a path), else `BUNSEN_VALIDATE_PROFILE`. A
run's `--select` (repeatable) narrows it to a test path's prefix: a crate, a
group, a family or a row (`generation::lm_decoder::qwen3::qwen3_0_6b`, the
row's segment or id), and keeps the tests of no model under it alone.

A test's kind of check is a segment of its path. A **driver** check has a
`driver` segment (`parakeet::parakeet::speech::driver::phonon_2`): a stream driver held to the same
model's one-shot decode. A **load** check has a `load` segment: the whole
checkpoint mapped onto the module in RAM, every tensor claimed, no forward. A
**smoke** check has a `smoke` segment: a bounded forward or decode of a few
tokens held to a reference of the same few tokens, the full check of a model
too large to check whole. Every other test of a model is a **model** check: the
model against its reference. `checks` chooses among them.

A run builds a crate once per backend its chosen models are checked on: a model
pinned to `flex` builds without a backend feature whatever the run's backend,
beside the crate's other models on the run's. The first build runs the crate's
tests of no model; `--nextest` runs one invocation per backend.

### Tests carry their model

Every test of a model has the model's id in its path, as
a whole segment: `qwen3-0.6b` (or `org/qwen3-0.6b`) is `qwen3_0_6b`, and a row
at a revision, `m-base@stage1-step1`, is `m_base__stage1_step1`, as in
`lm_decoder::qwen3::greedy::qwen3_0_6b` or
`lm_decoder::qwen3::cross::qwen3_0_6b::tracks_the_reference`. The tool and
the crates take the one mapping, `validation_support::segment`. A profile's
run drops the tests of every model it does not choose; without `bf16`, the
`cuda_bf16` test binaries; without `f16`, the `cuda_f16` ones; and without
`f32`, every other test of a model. So `--dtypes bf16` runs the bf16 checks
alone, `--dtypes f16` the f16 checks alone, and `--dtypes half` (each row's
stored half precision) both. A test of no model (a fixture check) always
runs. `cargo validate check` builds the crates and checks that every
scheduled model has a test, that a model with a test in `cuda_bf16` or
`cuda_f16` lists that dtype (with `--cuda`, which builds them, that a model
listing one has a test there), that every test of a model is under its
family's test path, and that each family's path is its kit's group and
name; and lists the tests of no model.

A crate's features:

| feature | what it compiles or fetches |
|---|---|
| `checkpoints` | the tests against the checkpoints, which fetch them at run time |
| `{family}-reference` | the family's ONNX reference, fetched and generated at build time, and its tests |
| `gpu-tests` | the `checkpoints` and `reference` tests that run a model on a backend |
| `wgpu`, `vulkan`, `cuda`, `metal` | the backend |

`cargo validate` turns them on: `features` always, a family's reference
feature when a chosen model of it needs it, and the backend's.

bunsen's own tests read no fetched asset. A kit test that needs what a real
model does replays a committed recording of it (for example
`RecordedVoiceActivity::silero_jfk_moon_4s`), and the model's validation
crate checks the recording against the model.

### The tolerance ledger: `tolerances.yml`

Every `cargo validate run` asks the tests for bunsen's tolerance report
(`BUNSEN_TEST_TOLERANCE_REPORT`, a file under `target/validate/`) and folds it
into `tolerances.yml` after each target: for each scope (the family whose
test path the test is under, `generation::lm_decoder::qwen3`; a crate, for a
test under none), named tolerance
(`NamedTolerance`, `NamedBound`, the near-tie margins) and backend and dtype
(`Cuda f32`, `WgpuVulkan f32`, `Cuda bf16`, `Cuda f16`), the worst measurement any row
took, with its row, test and date. `used` is the share of the bound it took
(`1.0` at the bound); a near-tie record counts the steps and those that parted
from the reference, and keeps the largest margin a step parted at. A run's
worst replaces a record when it is worse, or when the run measured the
record's row again. A tolerance's doc points at its record instead of quoting
a number; the file is committed, and a run that changes it says so.

The fold records and changes no bound: a measurement over its bound (the run
failed on it) is recorded as it was, and the run prints it
(`OVER ITS BOUND`). `cargo validate check` warns on a tolerance a crate names
with no measurement in its scope (a family's, for a tolerance its files
name; the crate's, for its shared code's), a record more than ten times under its bound, one over
its bound, and one whose tolerance no crate names any longer (a renamed
tolerance strands its record).

## The built-in catalog: `cargo catalog`

bunsen's named checkpoints are data: the built-in catalog,
`crates/public/bunsen-catalog/catalog/`, which the kits' `catalog:` rows are
read from (`bunsen::data::catalog::builtin_stack`). It is
generated from the hand-written probe contracts in
`catalog_builder/probe_contracts/`, one catalog layer per file:

```sh
cargo catalog build                  # into target/catalog-builder/catalog/
cargo catalog check                  # fail if the checked-in catalog differs from its build
cargo catalog update --kit qwen3     # build the qwen3 layer from its remotes again, and check it in
cargo catalog check --verify-remote  # also download every file and hash it against its pin
```

A source writes what a person decides: the namespaces, builds, template
classes, presets and resources. The builder adds what is read: each kit's
contract, each file's digest and size (from the Hub's listing, or the file),
a checkpoint's dtype (from its `config.json`), and the presets its probes
find in the files they read. The catalog's format is
`crates/public/bunsen/src/data/catalog/catalog_format.md`.

A kit that loads timm's hub repos has its timm rows written, not hand-written:

```sh
cargo catalog timm-rows --kit resnet    # the Hub's timm/<arch>.<tag> repos of the kit's architectures
cargo catalog update --kit resnet       # then build them
cargo catalog timm-rows --kit vit       # the same for the vit kit, whose towers may be unlabelled
cargo catalog timm-rows --kit deit      # and for the deit kit
cargo catalog timm-rows --kit swin-v1   # and the swin_v1 and swin_v2 kits, whose 22k
cargo catalog timm-rows --kit swin-v2   # pretrainings are unlabelled
```

`timm-rows` replaces the source's lines between its `BEGIN` / `END` markers
with a build for each repo timm publishes under one of the kit's architecture names,
provided the repo has a timm checkpoint (a `model.safetensors`, else an older
repo's `pytorch_model.bin`) and a `config.json` whose head has
an `ImageNet` label set's class count (1k, 12k, 21k Google's or 21k MIIL's): the
row binds that set's labels. A kit that loads other heads (a headless tower, a
CLIP projection) has them written too, with no labels. It skips a `tv_in1k` repo whose architecture has a `torchvision/`
row, since that row holds the same weights, and prints each repo it leaves
out, with the reason. A row keeps its revision and license pins; `--refresh`
pins every row again from the Hub.

A build with other revisions (a checkpoint suite's training checkpoints, each a
branch of its repo) names them with a glob, and has its table written:

```yaml
    $revisions: { $repo: allenai/olmicro-275m-base, $branches: "stage*" }
```

```sh
cargo catalog revisions --kit olmo      # each table's matching branches, pinned to their commits
cargo catalog update --kit olmo         # then build them
```

`revisions` writes each table's `$at` (branch name to commit, `main` left out)
into the source. A revision the table has keeps its commit; `--refresh` pins
every one again; a branch the Hub no longer lists is an error. A build without
`$revisions` has no other revisions, and needs none.

## Timing the decodes: `cargo timing`

Throughput, on demand: never a check, it reports. `cargo timing run` chooses
models as `cargo validate` does (`models.yml` and a profile), builds its runner
for one backend, and drives each model's decode through its kit's
`TimedDecode` (`bunsen::kits::support::timing`) on the model's own fixed
synthetic input: an encoder's pass where the model has one, a prefill, then
steps. Each phase is a burn `Device::profile` window closed on a read of its
tokens, timed on the wall clock and the device's; statistics are cubecl's.

```sh
cargo timing run --profile large-all --select generation::lm_decoder::qwen3 --model qwen3-0.6b --backend cuda --dtypes f32,bf16
cargo timing run --profile medium-core --backend wgpu --fusion -- --prefill 256 --steps 128 --rows 1
cargo timing compare target/timing/a.jsonl target/timing/b.jsonl    # b / a, phase by phase
```

Each run appends a JSON line per model and dtype (by default to
`target/timing/{unix time}.jsonl`): the backend stack (whether fusion was on),
the KV storage asked for and resolved, the label (the commit, by default), each
phase's statistics, every warm step's wall time, the device pool's largest
reading, and the CPUs the runner was allowed. After `--`, the runner's own
options: `--rows`, `--prefill`, `--steps`, `--prefill-reps`, `--buckets`,
`--storage`; `--reorder none|shift|beam` (a beam-like `reorder` of the rows
before each warm step, as a beam search reorders its cache), `--capacity`
(a state sized past what the run writes, as a chat session sizes to its
context), `--cleanup-every` (the device pool's free memory released every
`n` steps, and the releases' time reported), `--wall-only` (no profiling
windows: the wall clock alone). The driver's own: `--cpus` (the runner
pinned, `taskset -c`), `--autotune` (burn's autotune on).

Timed: every `CachedLm` (Qwen3, Qwen3.5, Gemma, nanochat), Whisper, Voxtral
Realtime, ZONOS3's language model, Qwen3-TTS and VoxCPM (Caramel-2, a patch a
step); a family without a `TimedDecode` is reported and skipped. A new decode
kit implements one beside its decode loop (a `CachedLm` has it already) and
joins the runner's list.

Read the numbers knowing:

- the device column is burn's profiling window, which reads above the wall
  time on wgpu and CUDA: not pure kernel time;
- a phase's window closes on its tokens' bytes: `into_data` is lazy, and the
  device's work and the copy finish on their first access;
- where the runner's threads land matters as much as most changes: two busy
  host threads (the runner's and the device runtime's) on separate cores of
  one L3 (a Threadripper's CCX: `--cpus 0-3`) run a Qwen3-0.6B step in ~16
  ms; left to the scheduler, ~28. Pin when comparing;
- the cold phases are a process's first calls, which compile kernels; a
  backend may keep compiled kernels across runs (the CUDA driver's cache,
  `~/.nv/ComputeCache`), so a later run's cold phases are shorter. burn's
  `autotune` feature is off in these builds unless `--autotune` asks for
  it: then each process tunes anew, its cold phases carry the tuning (tens
  of seconds), and tuning can still land inside the warm steps (their max). The first warm step can still be partly cold (the record's
  per-step times show it); and the first runs of a session can read well off
  the later ones, so repeat a run before trusting a difference under ~10%;
- run it under the device lock, one heavy run at a time, as validation runs.
