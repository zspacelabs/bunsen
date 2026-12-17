# bind-whisper-onnx

Whisper's pretrained assets for [`bunsen`](https://crates.io/crates/bunsen)'s Whisper kit, fetched at build time.

**This crate hosts nothing.** Its build script downloads each asset into the build directory and checks it against a
pinned SHA-256; the checkpoint and vocabularies are laid out there as a bunsen resource cache. Each asset is behind a
feature, and none is on by default, so a plain build fetches nothing:

- `checkpoint`: OpenAI's multilingual `base.pt` (145 MB);
- `vocab`: Whisper's two `.tiktoken` vocabularies;
- `onnx_gen`: the `onnx-community/whisper-base` ONNX export, and the Rust models generated from it, the reference
  that bunsen's Whisper implementation is validated against.

`asr-model-validation` (`whisper::whisper`) depends on it, under its `weights` and `download` features; a `ResourceCache` rooted at
`cache_dir()` resolves `openai/base` from it, offline. A build without the network can point the `WHISPER_*` environment
variables at local copies; the API docs list them.

- [Assets, bundling and the network](https://zspacelabs.ai/bunsen/book/development/assets.html), in the bunsen book:
  why bundled weights are a populated cache directory.

## License

Distributed under the terms of both the MIT license and the Apache License (Version 2.0). The assets it fetches are
under their publishers' licenses.
