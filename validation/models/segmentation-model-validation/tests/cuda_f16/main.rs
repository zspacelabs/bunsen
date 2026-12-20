//! The checks in f16 on CUDA, against the references: a test binary of its
//! own, so the f32 suites stay off CUDA. Needs `checkpoints`, `gpu-tests` and
//! `cuda`; each family's module says what it holds.

pub mod dense_prediction;
