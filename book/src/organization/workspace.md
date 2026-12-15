# The workspace

bunsen is two Cargo workspaces. The main one, at the repository root, has
three kinds of member; only the crates under `crates/public` are published,
and everything else exists to build, check or demonstrate them. The
validation workspace, under `validation/`, holds bunsen's models to
reference implementations; nothing the main workspace runs builds it.

```text
crates/public/      the published crates (released together, one version)
crates/dev/         development tooling: upstream bug repros, benches, test audio
examples/           runnable programs, one per kit or system
tools/              repo checks and source generators (Python, stdlib-first)

validation/         a workspace of its own (validation/Cargo.toml, validation/Cargo.lock)
  onnx/             the ONNX references and checkpoints, fetched at build time
  models.yml        the validation schedule: the models the validation crates check, which a profile chooses from
  models/           cross-checks of bunsen models against those references
  tools/            every fixture generator: the kits' testdata/ and models/*/testdata
```

## Published crates

All published crates share the workspace version and are released together
by release-plz ([Releasing](../development/release.md)).

| Crate | What it is |
|---|---|
| [`bunsen`] | The library: contracts, ops, blocks, kits, the pretrained-model machinery, audits. Most users depend on this alone. See [the bunsen crate](./crate.md). |
| [`bunsen-errors`](https://github.com/zspacelabs/bunsen/tree/main/crates/public/bunsen-errors) | The error model, without burn: `BunsenError`, its categories and blame, typed causes, reports, and the `ErrorMatcher` test matcher. `bunsen` re-exports it as [`bunsen::errors`], the same types; a crate that needs bunsen's errors but not its tensors depends on it alone. |
| [`bunsen-contracts-macros`](https://github.com/zspacelabs/bunsen/tree/main/crates/public/bunsen-contracts-macros) | The proc macro behind [`shape_contract!`](bunsen::contracts#macros-and-methods). Never a direct dependency; `bunsen` re-exports it. |
| [`bunsen-firehose`](bunsen_firehose) | A column-oriented data-processing pipeline that feeds burn's `Batcher`. Independent of `bunsen`. See [Firehose](../systems/firehose.md). |
| [`bunsen-firehose-image`](bunsen_firehose_image) | Image operators for firehose: loading, augmentation, conversion to tensor data. |
| [`bunsen-arrow-dataloaders`](bunsen_arrow_dataloaders) | *Preview.* Parquet shards to tokenized training batches, for language-model training. See [Datasets](../systems/data/datasets.md). |
| [`bunsen-app`](https://github.com/zspacelabs/bunsen/tree/main/crates/public/bunsen-app) | Shared command-line plumbing for bunsen's binaries: device flags, the precision flags (`--min-precision`, `--init-dtype`), logging, shard selection, and the weights cache's flags and `cache` commands. The examples and `bunsen-tool` are built on it. |
| [`bunsen-tool`](https://github.com/zspacelabs/bunsen/tree/main/crates/public/bunsen-tool) | A binary, `cargo install bunsen-tool`, a command group per kit area: `images`, classification, features, objects, pixel classes and depth; `language`, chat with Qwen3, Qwen3.5, Gemma, Llama, nanochat or OLMoE, whose driver is also a library (`bunsen_tool::language::chat`), text continued by a base model, and typed decisions with Laya; `speech`, speech to text by preset (`en`, `multi`, `translate-en`) or with Parakeet, Qwen3-ASR, Voxtral Realtime or Whisper directly, each through its [stream driver](../systems/streaming.md), who spoke when with Sortformer, and text to speech with ZONOS3-Mini or Qwen3-TTS; and `cache` and `catalog`, over the weights cache and the model catalog. |

## Development crates

| Crate | Role |
|---|---|
| [`burn_bug_repro`](https://github.com/zspacelabs/bunsen/tree/main/crates/dev/burn_bug_repro) | Reproductions of defects in burn and its ecosystem, each paired with a pin on today's behaviour. See [Upstream bug reproductions](../development/repros.md). |
| [`silero-bench`](https://github.com/zspacelabs/bunsen/tree/main/crates/dev/silero-bench) | A benchmark CLI for Silero VAD. See [Benchmarks](../development/benchmarks.md). |
| [`bunsen-test-audio`](https://github.com/zspacelabs/bunsen/tree/main/crates/dev/bunsen-test-audio) | The audio clips the tests, the validation suites and the fixture scripts read, with their provenance and ground truth. A leaf crate, so `bunsen` takes it as a dev-dependency. |
| [`bunsen-test-images`](https://github.com/zspacelabs/bunsen/tree/main/crates/dev/bunsen-test-images) | The open images basic tests read: CC0 photos of `ImageNet`-1k classes, with their provenance. A leaf crate, so `bunsen` takes it as a dev-dependency. |

## The validation workspace

`validation/` depends on the main workspace's crates by path, and has a
lockfile of its own; every package bunsen's crates reach in it is the
version `Cargo.lock` has (`tools/check_validation_lock.py`, run in CI).
Building it with its default features fetches nothing; `checkpoints` (at
run time) and `reference` (at build time) fetch, and only the validation
runs turn them on
([Validation](../development/validation.md)). No CI job builds it;
`cargo make check-validation` does, by hand.

### ONNX binding crates

| Crate | Role |
|---|---|
| [`rewrite-genai-onnx`](https://github.com/zspacelabs/bunsen/tree/main/validation/onnx/rewrite-genai-onnx) | Rewrites an onnxruntime-genai ONNX export's `com.microsoft` ops to standard ONNX, so `burn-onnx` imports it; the `bind-{model}-onnx` build scripts call it. |
| `bind-{model}-onnx` ([`whisper`](https://github.com/zspacelabs/bunsen/tree/main/validation/onnx/bind-whisper-onnx), [`silero`](https://github.com/zspacelabs/bunsen/tree/main/validation/onnx/bind-silero-onnx), [`parakeet`](https://github.com/zspacelabs/bunsen/tree/main/validation/onnx/bind-parakeet-onnx), [`qwen3`](https://github.com/zspacelabs/bunsen/tree/main/validation/onnx/bind-qwen3-onnx), [`qwen3-asr`](https://github.com/zspacelabs/bunsen/tree/main/validation/onnx/bind-qwen3-asr-onnx), [`sortformer`](https://github.com/zspacelabs/bunsen/tree/main/validation/onnx/bind-sortformer-onnx), [`voxtral`](https://github.com/zspacelabs/bunsen/tree/main/validation/onnx/bind-voxtral-onnx)) | Each validation crate's assets: the checkpoints it compares, fetched and digest-pinned at build time and laid out as a resource cache, and the reference model `burn-onnx` generates from an upstream ONNX export. Host no files. See [Assets, bundling and the network](../development/assets.md#the-bundled-crates). |

### Validation crates

| Crate | Validates |
|---|---|
| [`gemma-model-validation`](https://github.com/zspacelabs/bunsen/tree/main/validation/models/gemma-model-validation) | Gemma 2 and 3 against `transformers`' own greedy decodes, past each row's sliding window, at the end of a long conversation and in chat sessions, in float32 and, on CUDA, in bf16. |
| [`llama-model-validation`](https://github.com/zspacelabs/bunsen/tree/main/validation/models/llama-model-validation) | Llama 2, 3, 3.1 and 3.2, Llama Guard 3 and Llama 3.2 Vision against `transformers`' own greedy decodes, in float32 and, for the 8B models and the 11B Vision on CUDA, in bf16; and in chat: the tokenizer, the chat templates and sessions. |
| [`nanochat-model-validation`](https://github.com/zspacelabs/bunsen/tree/main/validation/models/nanochat-model-validation) | nanochat against upstream's own code at the pinned commit of each model, on the community d20 and d18 checkpoints: prefill logits and greedy decodes, in float32 and, on CUDA, in bf16. |
| [`timm-model-validation`](https://github.com/zspacelabs/bunsen/tree/main/validation/models/timm-model-validation) | The timm image families (`ResNet` first) against timm itself, on `ImageNet`'s validation images pulled at run time from a gated Hub mirror and never committed: each row's logits and pooled features on timm's preprocessed input, and bunsen's own preprocessing against timm's. |
| [`parakeet-model-validation`](https://github.com/zspacelabs/bunsen/tree/main/validation/models/parakeet-model-validation) | Parakeet TDT against an independent implementation generated from `NeMo`'s own ONNX export, stage by stage. |
| [`qwen3-asr-model-validation`](https://github.com/zspacelabs/bunsen/tree/main/validation/models/qwen3-asr-model-validation) | Qwen3-ASR against an implementation generated from an ONNX export, and against `transformers`' own decode of real speech. |
| [`qwen3-tts-model-validation`](https://github.com/zspacelabs/bunsen/tree/main/validation/models/qwen3-tts-model-validation) | Qwen3-TTS-12Hz-0.6B-CustomVoice against `qwen_tts`, Qwen's own package, at a pinned release: the tokenizer exactly, every request's prompt and the talker's and code predictor's logits over a take dictated upstream's greedy codes in float32 and, on CUDA, in bf16 against `qwen_tts`' own bf16, the greedy take code for code, and the codec's audio from fixed codes through the chunked decode, past one chunk. |
| [`qwen3-model-validation`](https://github.com/zspacelabs/bunsen/tree/main/validation/models/qwen3-model-validation) | Qwen3 against an implementation generated from the published ONNX export, and against `transformers`' own greedy decodes, long conversation and chat sessions, in float32 and, on CUDA, in bf16. |
| [`silero-model-validation`](https://github.com/zspacelabs/bunsen/tree/main/validation/models/silero-model-validation) | Silero VAD against the ONNX graph it was transliterated from, and against a committed golden trace. |
| [`sortformer-model-validation`](https://github.com/zspacelabs/bunsen/tree/main/validation/models/sortformer-model-validation) | Sortformer diarization against ONNX exports of the same checkpoints (`Nemotron-3-Diarization`, Sortformer v2.1), each held itself to onnxruntime's run of the published graph, and against `NeMo`'s own diarization of an AMI excerpt by each model. |
| [`voxtral-model-validation`](https://github.com/zspacelabs/bunsen/tree/main/validation/models/voxtral-model-validation) | Voxtral Realtime against an implementation generated from the published ONNX export, and against `transformers`' own greedy decodes of real speech. |
| [`whisper-model-validation`](https://github.com/zspacelabs/bunsen/tree/main/validation/models/whisper-model-validation) | Whisper against an ONNX export, stage by stage, and against `openai-whisper`'s own decode of real speech. |
| [`zonos3-model-validation`](https://github.com/zspacelabs/bunsen/tree/main/validation/models/zonos3-model-validation) | ZONOS3-Mini against Zyphra's own reference code at a pinned commit, and its codec against the `-hf` release's: the tokenizer and every request's prompt exactly, the language model's prefill and teacher-forced decode logits in float32 and, on CUDA, in bf16, the codec's audio from fixed codes, and the driver's takes of a stock voice, ending on the end of audio and understood word for word by Whisper. |

Their reference checks are not part of a normal build's test run; they are
how a kit earns trust. See [Validation against reference implementations](../development/validation.md).

## Examples and tools

The [examples](./examples.md) are runnable programs, one or more per kit or
system. `validation/tools/` holds every Python script that generates a
committed fixture from a reference implementation: the kits' toy and op
fixtures under `crates/public/bunsen/testdata/`, and the validation crates'
fixtures. Each is run once by hand, never by CI
([Validation](../development/validation.md)). The scripts that import an
AGPL-3.0 reference sit in `validation/tools/agpl/`, under that licence (the
directory's own `LICENSE`). `tools/` holds the repository
checks CI runs and the scripts that generate Rust source (prefab tables).
