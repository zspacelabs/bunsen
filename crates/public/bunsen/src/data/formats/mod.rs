//! # Formats: reading the files a build is made of
//!
//! A kit's hook reads its checkpoint's own format with the readers here: the
//! safetensors checkpoint and header ([`SafetensorsCheckpoint`]), the
//! `PyTorch` reader ([`read_pytorch_tensors`], and
//! [`read_pytorch_tensors_under`] for a state dict under a pickle's
//! top-level key), MLX's affine-quantized
//! tensors ([`mlx`]), `FermionResearch`'s Phonon formats ([`fermion`]),
//! `NeMo`'s `.nemo` archive ([`nemo`]), and
//! [`apply_named_tensors`], which loads any of them into a module under a
//! kit's names (through [`BunsenPyTorchToBurnAdapter`]), or
//! [`Rekey::apply_to`](crate::burner::module::Rekey::apply_to),
//! under a [`Rekey`](crate::burner::module::Rekey) whose targets may also
//! change a tensor's data on the way. The parameters a load's tensors lack,
//! and the tensors a loader refuses for having no parameter, are a
//! [`TensorKeySetError`]. A [`LoadPolicy`] is the load call's choice of the
//! float dtype the parameters are placed in.
//!
//! Every pickle is read through `uast-pickle`, its values as
//! [`PickleValue`]s: a `torch.save` archive's
//! ([`read_pytorch_object_attribute`]), and a pickled `tiktoken` encoding
//! (the `tokenizer` feature's `BunsenTokenizer::from_tiktoken_pickle`).
//!
//! The readers need the `store` feature ([`PickleValue`] `store`, or `kits` and
//! `tokenizer`), and [`LoadPolicy`] the `cache` feature; [`mlx`] is
//! plain tensor code, always here.

#[cfg(feature = "store")]
mod apply_named;
#[cfg(feature = "store")]
pub mod fermion;
#[cfg(feature = "cache")]
mod load_policy;
#[cfg(feature = "store")]
mod load_prepare;
pub mod mlx;
// A `.nemo` may be gzipped, which the `speech` feature's `flate2` reads.
#[cfg(all(feature = "store", feature = "speech"))]
pub mod nemo;
#[cfg(any(feature = "store", all(feature = "kits", feature = "tokenizer")))]
mod pickle;
#[cfg(feature = "store")]
mod pytorch;
#[cfg(feature = "store")]
mod pytorch_adapter;
#[cfg(feature = "store")]
mod pytorch_pickle;
#[cfg(feature = "store")]
mod safetensors;
#[cfg(feature = "store")]
mod tensor_key_set_error;

#[cfg(feature = "store")]
pub use apply_named::*;
#[cfg(feature = "cache")]
pub use load_policy::*;
#[cfg(feature = "store")]
pub use load_prepare::{
    MAX_LOAD_THREADS,
    load_threads,
};
#[cfg(any(feature = "store", all(feature = "kits", feature = "tokenizer")))]
pub use pickle::*;
#[cfg(feature = "store")]
pub use pytorch::*;
#[cfg(feature = "store")]
pub use pytorch_adapter::*;
#[cfg(feature = "store")]
pub use pytorch_pickle::*;
#[cfg(feature = "store")]
pub use safetensors::*;
#[cfg(feature = "store")]
pub use tensor_key_set_error::*;
