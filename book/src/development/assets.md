# Assets, bundling and the network

bunsen's kits and their validation need files too large to commit:
checkpoints, reference exports, vocabularies. This page explains how the
workspace gets them without every build reaching the network, and why the
rules are what they are. The rules themselves are in STYLE.md's
[Network access](https://github.com/zspacelabs/bunsen/blob/main/STYLE.md#network-access)
and
[Fetched assets live in `OUT_DIR`](https://github.com/zspacelabs/bunsen/blob/main/STYLE.md#fetched-assets-live-in-out_dir);
the features that carry them are listed in
[`bunsen::data`](bunsen::data#features).

## Build time and run time

There are two switches, and neither implies the other:

- **`reference`**: the *build* may reach the network. A build script fetches
  an asset (an ONNX export, and the bundle of checkpoints its conversion is
  cross-checked with), and the crate compiles against it. It is off by
  default, so a plain `cargo build --workspace` never fetches; and the crates
  that offer it are in the validation workspace (`validation/`), which no
  command in the main workspace builds. `reference` is a conventional name
  rather than a bunsen feature: a crate that offers it turns on the
  per-asset features of the crates that own the assets.
- **`fetch`**: the *program* may reach the network at run time, to bring a
  pretrained model or a dataset shard into the disk cache
  ([pretrained models](../systems/data.md),
  [shard sets](../systems/data/datasets.md)).

A validation test that needs a checkpoint fetches it, through `fetch`: the
validation crates' `checkpoints` loads it by its pinned row, into the
weights cache, so a model is fetched once and shared. A program that loads
models by name wants `fetch` too.

## Digest pins

Every fetched asset is pinned to a SHA-256, written beside its URL in the
build script and re-verified on every build. A file that changes upstream is
a build error, not a silently different model.

The build scripts fetch through the `bunsen-fetch` crate's `Asset`, and
bunsen's disk cache fetches through the same crate at run time: one
implementation of the streamed, hashed, renamed-into-place transfer, and one
statement of the resource cache layout, so what a build lays out is what the
cache reads.

An environment variable can point the build at a local file instead:
`WHISPER_BASE_PT` and its siblings, listed in the Whisper validation
[README](https://github.com/zspacelabs/bunsen/blob/main/validation/models/asr-model-validation/src/whisper/whisper/README.md#running-it).
An override skips the pin, so use it for a copy you already trust.

## Why `OUT_DIR`

`OUT_DIR` is the one directory a build script may write to. `cargo publish`
builds the packaged crate and fails if the build touched anything else in
the package, so an asset cache beside the manifest would make the crate
unpublishable. A crate unpacked from crates.io must not write into the
registry either. The cost is that `cargo clean` discards the assets along
with everything else.

## The bundled crates

Shipping a model with a build doesn't need a special kind of source. It
needs a cache directory that is already full
([bundling](../systems/data/resources.md#bundling-is-a-populated-cache-directory)).
Every bundled crate hosts nothing: its build script fetches the files, pins
each one, and lays them out in `OUT_DIR` as a resource cache. A cache rooted
there finds them offline without knowing they were bundled.

Each is a crate of the validation workspace, `validation/onnx/bind-{model}-onnx`,
and none is published:

- [`bind-whisper-onnx`](https://github.com/zspacelabs/bunsen/tree/main/validation/onnx/bind-whisper-onnx)
  fetches Whisper's `base` checkpoint, the vocabularies and the ONNX
  reference, for `asr-model-validation` (`whisper::whisper`).
- [`bind-silero-onnx`](https://github.com/zspacelabs/bunsen/tree/main/validation/onnx/bind-silero-onnx)
  fetches upstream's 16 kHz Silero VAD checkpoint and its ONNX graph, from
  which the reference model is generated, for `vad-model-validation` (`silero_vad::silero_vad`).
- `bind-parakeet-onnx` and `bind-qwen3-asr-onnx` fetch the ONNX exports of
  the base models, for their validation crates.
- `bind-sortformer-onnx` fetches ONNX exports of NVIDIA's
  `Nemotron-3-Diarization` (which its build script rewrites where `burn-onnx`
  cannot import it) and of streaming Sortformer v2.1, for its validation
  crate.
- `bind-qwen3-onnx` fetches an onnxruntime-genai export of `Qwen3-0.6B`, for
  its validation crate. Such an export's attention, rotary
  and RMS-norm ops are onnxruntime's own, and
  [`rewrite-genai-onnx`](https://github.com/zspacelabs/bunsen/tree/main/validation/onnx/rewrite-genai-onnx)
  rewrites them to standard ONNX before `burn-onnx` imports the graph.
- `bind-voxtral-onnx` fetches the onnxruntime-genai export of Mistral's
  `Voxtral-Mini-4B-Realtime-2602` (its audio encoder, decoder and token
  embedding, 19 GB), rewritten the same way, for its validation crate.

The validation crates converted to `validation/models.yml` (Qwen3, nanochat,
Qwen3-ASR, Parakeet, Sortformer, Voxtral, ZONOS3, Qwen3-TTS, Caramel-2) fetch no checkpoint at build time: their
tests load each through bunsen's own pinned rows, at run time, into the
weights cache, and a bind crate fetches only its ONNX reference.

Only the validation crates depend on them, through their `reference`
features, so no other build reaches the network. bunsen's own tests
read no fetched asset: where a test needs what a real model does, it replays
a committed recording of it, and the validation crate checks the recording
against the model.

A deployment does the same thing at install time: fill the runtime cache
ahead of time, and the program never needs `fetch`.

## How CI caches them

CI caches compiled units, not `target/`, so cargo runs every build script on
every run, and a build script's fetch is not a compiled unit. A cache over an
`OUT_DIR` path would go stale as soon as the hash in that path changes, which
every toolchain or lockfile update does.

So assets are cached by digest instead. `BUNSEN_ASSET_CACHE` names a
directory every build script keeps what it fetches in, as `<sha256>`, and
takes a pinned file from before fetching it, verified as any asset is. Its
paths never move. The pull-request jobs fetch nothing at all; `validation.yml`,
which runs only when asked (from the Actions tab, or for a pull request with
the `validate` label), builds no ONNX reference: it runs the stream drivers on
the smallest models, whose checkpoints the tests fetch into the weights cache
(about 0.6 GB), which it caches under a key that hashes the rows' pins. The
model checks run by hand.

Locally, set `BUNSEN_ASSET_CACHE` to keep assets across `cargo clean` and
toolchain updates, or point the override variables at copies you already
have.
