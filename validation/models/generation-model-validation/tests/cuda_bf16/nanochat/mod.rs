//! nanochat, whose kit builds a model of its own,
//! [`NanoChatGpt`](bunsen::kits::language::generation::nanochat::blocks::NanoChatGpt).

// A kit whose model is its own is a group of its own, named for it.
#[allow(clippy::module_inception)]
pub mod nanochat;
