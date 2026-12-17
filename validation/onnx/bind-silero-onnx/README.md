# bind-silero-onnx

Silero VAD's files for [`bunsen`](https://crates.io/crates/bunsen)'s Silero voice-activity kit. **Hosts none**: its
build script fetches them from a pinned revision of [`snakers4/silero-vad`](https://github.com/snakers4/silero-vad)
(MIT), checks each against a SHA-256, and keeps them in `OUT_DIR`, each behind a feature. `checkpoint` fetches upstream's
16 kHz `silero_vad_16k.safetensors`, laid out as a resource cache that resolves `silero/vad-16k` offline;
`vad-model-validation` (`silero_vad::silero_vad`)'s `weights` feature turns it on. `onnx_gen` fetches upstream's ONNX graph and generates the Rust reference model
that bunsen's Silero implementation is validated against.

- [Assets, bundling and the network](https://zspacelabs.ai/bunsen/book/development/assets.html), in the bunsen book:
  why bunsen bundles weights this way.

## License

Distributed under the terms of both the MIT license and the Apache License (Version 2.0). The files it fetches are
Silero's, under their MIT license; none is distributed with the crate.
