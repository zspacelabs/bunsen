//! The checks in bf16 on CUDA, against the references' bf16 decodes: a test
//! binary of its own, so the f32 suites stay off CUDA. Needs `checkpoints`,
//! `gpu-tests` and `cuda`; each family's module says what it holds.

pub mod lm_decoder;
pub mod mllama;
pub mod nanochat;
