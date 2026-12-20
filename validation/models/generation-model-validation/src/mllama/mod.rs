//! Llama 3.2 Vision, whose kit builds a model of its own,
//! [`Mllama`](bunsen::kits::language::generation::mllama::blocks::Mllama).

// A kit whose model is its own is a group of its own, named for it.
#[allow(clippy::module_inception)]
pub mod mllama;
