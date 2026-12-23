# Validation against reference implementations

A kit that ports a published model makes a claim: it computes what the
original computes. This page describes how bunsen tests that claim. The two
validation crates are the worked examples, and their own docs carry the
details and the commands:
[`asr-model-validation` (`whisper::whisper`)](https://github.com/zspacelabs/bunsen/blob/main/validation/models/asr-model-validation/src/whisper/whisper/README.md)
and
[`vad-model-validation` (`silero_vad::silero_vad`)](https://github.com/zspacelabs/bunsen/blob/main/validation/models/vad-model-validation/src/silero_vad/silero_vad/mod.rs).

## Why unit tests are not enough

bunsen's Whisper and Silero kits are transliterations, written by reading
the reference. Their unit tests check the code against itself, so a
misreading that the code and its tests share passes: weights that load
scrambled, or a ReLU where the reference uses GELU, leave a unit suite
green. Validation pins a kit to something with independent provenance.

## A reference that runs inside burn

The reference is the upstream model's ONNX export, converted to Rust by
`burn_onnx::ModelGen`. Both implementations then run inside burn, on the same
backend, so a disagreement is a bunsen bug and not a difference between
frameworks. The export has to be the same model as the checkpoint bunsen
loads. Whisper's is a conversion of OpenAI's `base` checkpoint, so the two
agree only if bunsen's loader and its forward pass are both right.

The reference lives with the validation crate, or with the
[bundled-asset crate](./assets.md#the-bundled-crates) that supplies it,
and never in `bunsen`. It exists to be disagreed with, and shipping it would
put a second implementation of the model on the public surface.

## Staged, then composed

There are two kinds of test, because each catches what the other lets
through.

**Staged** tests feed each stage synthetic input and compare it with the
same stage of the reference, on identical weights. An error can't be
inherited from upstream, so a failure names the stage that is wrong. A
decoder's logits and its argmax are checked separately: across tens of
thousands of classes an elementwise tolerance can pass while the predicted
token differs, and the token is what a decoder is judged on.

**Composition** tests run the whole model on real input and judge the
result the way a user would. Whisper transcribes real speech and is scored
by word error rate, against a ground-truth transcript and against
`openai-whisper`'s own decode of the same clip. Silero runs a real
recording through its streaming context and pins the per-chunk
probabilities. Every stage can agree within tolerance while the composition
diverges, because a greedy decode turns a small numerical difference into a
different word.

## Tolerances from measured drift

The binding constraint is the backend, not the implementations. Two correct
implementations, several blocks deep, drift apart by as much as the
backend's arithmetic does, and that differs by backend: CUDA's
reduced-precision matmul drifts an order of magnitude further than wgpu. So
a tolerance is measured on each backend and set with headroom over the
worst. It is still far tighter than the error a real defect causes: a
scrambled weight or a wrong activation is off by 100% or more
([Tolerance](https://github.com/zspacelabs/bunsen/blob/main/validation/models/asr-model-validation/src/whisper/whisper/README.md#tolerance)).

## Fixtures generated once

Some references are not Rust and won't be: `librosa`'s mel filterbanks,
`openai-whisper`'s decodes. bunsen's tests never call them. A script under
[`validation/tools/`](https://github.com/zspacelabs/bunsen/tree/main/validation/tools) runs the
reference once and writes its outputs into a `testdata/` directory, and the
outputs are committed. The Rust tests read the files. Nothing shells out to
Python, and the reference is not a build or test dependency.

Regenerating a fixture is a deliberate manual step, never part of CI. Each
fixture script's docstring pins the tool versions it was run with and says
how to set up its environment. The scripts run the reference on the CPU,
because a fixture only has to be correct, and a CPU run is deterministic. The audio the
tests read is collected in one dev crate, `bunsen-test-audio`, whose
[README](https://github.com/zspacelabs/bunsen/blob/main/crates/dev/bunsen-test-audio/testdata/README.md)
records where each clip came from and under what licence; a fixture that is a
model's output on a clip stays in the `testdata/` of that model's validation
crate.

Images come in two tiers. Basic tests read open images, CC0 photos (and a
CC0 video clip, its frames extracted to the local cache when a check needs
them) collected in `bunsen-test-images`. The image validation reads `ImageNet`'s own
validation images, which may not be redistributed: they are pulled at run
time from a gated Hub mirror with the user's token, and only the reference's
outputs on them, and a digest of its preprocessed input, are committed. The
preprocessed inputs stay in the local cache, so a fresh checkout runs the
fixture plan and script before those checks (`classification-model-validation`'s docs).

Data is pinned the way models are: `cargo catalog` reads a dataset's listing
at a pinned revision and lists the digests a [shard set](../systems/data/datasets.md)
verifies against.

## Running validation

The validation crates are a Cargo workspace of their own, under
`validation/`, so no command in the main workspace builds them: run them from
`validation/`, or with `--manifest-path validation/Cargo.toml`, as the
`cargo make` tasks below do.

Every suite takes the same features, and none implies another:
`checkpoints` compiles the tests against the checkpoints, which fetch them at
run time through bunsen's pinned rows into the weights cache; `reference`
fetches the ONNX reference at build time, with the bundle the conversion is
cross-checked with, and compiles the checks against them; `gpu-tests`
compiles the tests that run a model on a backend, and a backend feature says
which. Without them only the fixture-integrity checks run. A profile chooses
which models' tests run (`cargo make validate`; the validation README's
"Choosing what to validate").
`cargo make check-validation` runs those, with clippy and the formatting
check, over the whole workspace with its default features. Pull-request CI
builds none of it: of the validation workspace it checks only that its
lockfile agrees with the root's.

`checkpoints` alone compiles the checks that need no reference graph and no
backend: Silero's recorded probabilities held to upstream's model, and
Whisper's fixtures against its vocabulary. They run on the CPU, as
`cargo make validate-cpu`. The checks of the bundles (the Whisper kit's
pretrained pathway on the bundled `base.pt`, Silero's bundled cache) run
under `reference`, where the bundle is: bundling is for verification.

`validation.yml` runs the stream drivers on the smallest models, on the CPU
(the `ci` profile, `cargo make validate-ci`): each driver held to its model's
own one-shot decode, over about 0.6 GB of checkpoints it caches. How a model
behaves against its reference is the validate targets', run by hand. It runs
only when asked: from the Actions tab, or for a pull request with the
`validate` label, then on every push while the label stays.

`cargo make validate-<model>` (`silero`, `whisper`, `parakeet`, `qwen3-asr`,
`qwen3`, `sortformer`, `voxtral`, `nanochat`, `zonos3`, `qwen3-tts`, `voxcpm`, or `all`) runs a model's whole suite, optimized, with debug assertions (the `validate` cargo profile), on
`VALIDATION_BACKEND` (default `wgpu`). The
[README](https://github.com/zspacelabs/bunsen/blob/main/validation/models/asr-model-validation/src/whisper/whisper/README.md#running-it)
has the command. Without a backend feature the suite still passes, having
measured the CPU ([Testing and backends](./testing.md#the-silent-cpu-fallback)).

## Models too large for a device

A checkpoint no card holds (a mixture of experts of 30B parameters or more)
is checked another way, by kinds of check a test's path names, as `driver`
names a stream driver's:

- a `load` check (`large::load::qwen3_30b_a3b`) maps the whole checkpoint
  onto the module in RAM, every tensor claimed, no forward;
- a `smoke` check (`large::smoke::qwen3_30b_a3b`) decodes a few tokens and
  holds them to `transformers`' run of the same few tokens, the full check of
  a model too large to check whole;
- a slice check (`slice::qwen3_5_35b_a3b`) loads a model's first layers alone
  (`HybridLmContractConfig::first_layers`), reading only their tensors from
  the whole checkpoint, and holds the last one's output to `transformers`'
  run of the same cut, on a card: there the model's real weights meet the
  backend's own limits (wgpu's 2 GiB buffers, past which the experts run in
  groups).

`models.yml` pins a model that only the CPU holds to it (`backend: flex`,
checked in f32 alone) and lists the kinds its tests have (`checks: [load,
smoke]`). A run builds a pinned model's crate a second time, without a
backend feature, beside the run's own build; the `cpu-large` profile chooses
every pinned model's `load` and `smoke` checks. The references come from
`transformers` on the CPU too, once: its float32 run of `Qwen3-30B-A3B` peaked
at 213 GB of RAM.

## Validating a new kit

A kit that claims parity with an upstream implementation gets a crate under
`validation/models/`. Its reference and the checkpoint it is compared on
come through a `bind-{model}-onnx` crate under `validation/onnx/`, digest-pinned
([Assets, bundling and the network](./assets.md)), and the crate tests in
both layers: staged on synthetic input, composed on real input with a
measured tolerance. [The workspace](../organization/workspace.md#validation-crates)
lists the validation crates there are.
