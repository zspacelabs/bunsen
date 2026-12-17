# asr-model-validation

Validates bunsen's Whisper against two independent references — a Rust model
generated from a pretrained ONNX export, and `openai-whisper`'s own decode —
so a disagreement points at bunsen rather than at a framework difference.

**This family hosts nothing and generates nothing.** Both sides of the
comparison come from [`bind-whisper-onnx`](../../../../../onnx/bind-whisper-onnx):

| what | how it arrives | feature |
|---|---|---|
| `base.pt`, the checkpoint bunsen loads | the bundle's directory, laid out as a resource cache → `weights_cache()` rooted there, offline → `default_whisper_factory().load("openai/base", …)` | `checkpoint` |
| the ONNX-generated encoder/decoder | `bind-whisper-onnx/onnx_gen` | `onnx_gen` |

Routing the checkpoint through `bunsen` rather than reading it directly is
deliberate: the path under test is then the one users take.

## Running it

```sh
# ~725 MB of assets on a cold cache, fetched by the bundle's build script.
cargo test --release -p asr-model-validation \
  --features download,gpu-tests,wgpu
```

**`gpu-tests` compiles every test that loads a model**, `download` fetches
what they compare against, and a backend feature (`wgpu`, `vulkan`, `cuda`, or `metal`)
says what they run on. None is inferred from the others, so all three are
passed. Without `gpu-tests` the suite is the fixture-integrity checks, which
load no model, plus the `weights` checks below when `download` is on.

```sh
# ~150 MB: base.pt and the vocabularies, no ONNX export. On the CPU.
cargo test -p asr-model-validation --features weights
```

**`weights` is the cheap half of `download`**: the checkpoint and the
vocabularies alone, and the checks that need only them (`bundled`): the
Whisper kit's pretrained pathway, vocabularies and hook on the real files,
which used to run inside `bunsen` under its removed `whisper-weights` feature.

```sh
# ~440 MB: the above, and openai/whisper-base's model.safetensors. On the CPU.
cargo test -p asr-model-validation --features hf-weights
```

**`hf-weights`** adds `transformers`' `model.safetensors` of the same
model, and `bundled::hf`: through the kit's `transformers` loader it is
`base.pt`, every parameter exactly (as `f32`: `base.pt` stores `f16`). `download` includes it.
`cargo make validate-cpu` runs them; `validation.yml`, when asked, runs the whole suite on the CPU.

**Pass a backend deliberately.** `performance_device()` falls through to `Flex`
when none reaches `bunsen`, so a run without one does not fail — it quietly
measures the CPU and passes, which is not worth the wall clock.

**`--release` matters for the same reason.** The work is inside `burn`'s
kernels rather than in this crate: about half a minute optimized, minutes not.

Without `--features download` the crate builds to almost nothing and touches no
network, so `cargo build --workspace` is unaffected. The fixture-integrity
checks still run in that mode — they need no model.

Override any asset with a local file; these are read by the bundle's build
script, not this family's:

| variable | effect |
|---|---|
| `WHISPER_ONNX_ENCODER` | use a local encoder `.onnx` (skips the digest pin) |
| `WHISPER_ONNX_DECODER` | use a local decoder `.onnx` (skips the digest pin) |
| `WHISPER_BASE_PT` | use a local checkpoint (skips the digest pin) |

The decoder export is the KV-cache-free `decoder_model.onnx`, which consumes a
whole token sequence at once — the shape `WhisperTextDecoder::forward` has. Its
`forward` returns logits followed by 24 present-key/value tensors, which this
crate ignores. (`decoder_with_past_model.onnx` is the incremental variant.)

The ONNX export and the checkpoint must be the same model: the export is a
conversion of that checkpoint, and the two agree to 1.9e-4 under
`onnxruntime`, which is what makes the comparison meaningful.

## What is covered

`staged` feeds each stage synthetic input, so a disagreement cannot be
inherited from upstream:

| test | checks |
|---|---|
| `test_reference_encoder_runs` | the fetch-and-generate path is healthy |
| `test_bunsen_encoder_matches_reference` | encoder, on identical weights |
| `test_bunsen_decoder_matches_reference` | decoder logits, on identical weights |
| `test_bunsen_decoder_argmax_matches_reference` | the predicted token at each position |

The argmax test is separate on purpose: logits span a wide range over 51865
classes, so an elementwise tolerance can pass while the argmax differs — and
the argmax is the only thing a decoder is actually judged on.

`audio` runs the composition over the clips in
[`bunsen-test-audio`](../../../../../../crates/dev/bunsen-test-audio/testdata/README.md), and
judges it the way a transcription is judged — word error rate against a
ground-truth transcript, with a per-fixture ceiling. See
[`testdata/whisper/whisper/README.md`](../../../testdata/whisper/whisper/README.md) for the `openai-whisper`
references, the measured rates, and how to regenerate them.

This is the layer that catches what the staged tests let through: each stage can
agree inside tolerance while the composition diverges, because a greedy argmax
turns a small numerical difference into a different word.

## Tolerance

The binding constraint is the backend, not the implementations. wgpu agrees
with the reference inside 1e-3 absolute; CUDA drifts to ~1.1e-2, the signature
of a reduced-precision matmul. The tolerance is set from measurement with
headroom over CUDA — still far tighter than any real defect, since the ones
this crate exists to catch were each wrong by 100% or more.

## Why this family exists

bunsen's Whisper is a by-inspection transliteration. Its unit tests check it
against itself, which cannot catch a shared misreading of the reference — and
did not. Stepping it against the real implementation turned up defects that a
green suite had hidden:

- `PytorchStore` ignores PyTorch tensor strides, so every `Linear` weight in an
  OpenAI checkpoint loaded mangled (see the `burn_bug_repro` crate).
- The MLP projection biases were dropped at load.
- The MLP used ReLU where Whisper uses GELU.
- Cross-attention's shape contract required both sequences to be the same
  length, so the decoder could not run against a real encoder output at all.

Each was invisible to a test suite that only compared bunsen to itself.
