//! # A half-precision `conv2d` on the cubecl backends accumulates in half.
//!
//! Affects the cubecl backends (CUDA, wgpu), in f16 and bf16;
//! `burn::backend::Flex` is correct. The issue draft is `half_conv.md`, beside
//! this file.
//!
//! ## Expected semantics
//!
//! A half-precision convolution should be as accurate as the half-precision
//! matmul it is: its inputs and weights rounded to the half dtype, its products
//! summed in f32 (as `PyTorch`'s CUDA and CPU kernels, and burn's own half
//! `matmul`, do), the sum rounded to the half dtype once. A
//! `[c_out, c_in, k, k]` conv whose stride is its kernel is exactly a matmul of
//! the input's `k x k` patches against the weight's rows, so the two can be
//! compared directly.
//!
//! ## The defect
//!
//! In f16 and bf16, `conv2d` is several times further from the f32 result than
//! the same patches' `matmul`, and the gap grows with the reduction's length
//! (`c_in · k²`), as a half-precision accumulator's does; the matmul's stays at
//! the dtype's rounding. Measured on an RTX 3090 (burn 0.22.1, cubecl 0.11.3,
//! cubek-convolution 0.3.1, no `autotune` feature) by
//! `test_report_reduction_sweep`, as the relative mean error from f32 on the
//! CPU, from the same half-rounded inputs and weights:
//!
//! | reduction | bf16 CUDA conv / matmul | f16 CUDA conv / matmul | f16 wgpu conv / matmul |
//! |---|---|---|---|
//! | 64 (1 x 1, 64 channels) | 8.3e-3 / 1.4e-3 (5.9x) | 1.0e-3 / 1.8e-4 (5.9x) | 1.0e-3 / 1.8e-4 (5.9x) |
//! | 147 (7 x 7, 3 channels) | 1.3e-2 / 1.4e-3 (8.9x) | 1.6e-3 / 1.8e-4 (8.9x) | 1.6e-3 / 1.8e-4 (8.8x) |
//! | 588 (14 x 14, 3 channels) | 2.5e-2 / 1.4e-3 (17.6x) | 3.1e-3 / 1.8e-4 (17.7x) | 3.1e-3 / 1.8e-4 (17.5x) |
//! | 2304 (3 x 3, 256 channels) | 4.8e-2 / 1.4e-3 (34.1x) | 6.2e-3 / 1.8e-4 (34.9x) | 5.3e-3 / 1.8e-4 (30.2x) |
//!
//! (wgpu has no bf16 arithmetic, so its bf16 column is absent.)
//!
//! ## Cause
//!
//! Without burn's `autotune` feature, burn-cubecl's `ConvStrategy::default()`
//! is `Direct`, so every cubecl conv runs cubek-convolution's
//! `direct_conv2d_kernel<E>`, which keeps its running `sum` in `E`, the
//! tensor's dtype. The implicit-GEMM convolutions, the 1 x 1 im2col
//! convolution and burn's matmul set their dtypes by
//! `MatmulElems::from_globals`, which accumulates a half output in f32.
//!
//! With `autotune` (this crate's `autotune` feature), the direct kernel is one
//! tuning candidate among those, so the error follows the kernel the tuner
//! picks per shape. On the same card:
//!
//! - CUDA, f16 and bf16: the conv equals its matmul at every reduction above
//!   (ratio 1.0); a GEMM kernel wins each shape.
//! - wgpu, f16: the 1 x 1 convs equal their matmul (the im2col path); every
//!   larger kernel keeps the error (8.8x at 147, 30.2x at 2304).

//! ## Why it matters
//!
//! Llama 3.2 Vision's patch embedding is a 14 x 14 conv over 4 tiles of 560 x
//! 560 pixels. Its error, carried through 40 vision layers, moved the model's
//! logits by 1.2 in bf16 on CUDA, five times `transformers`' own bf16 error.
//! `YOLOv8`'s classifiers (`yolov8n-cls`, `yolov8x-cls`), all 3 x 3 and 1 x 1
//! convs, run in f16 on CUDA with logits 0.12 (n) and 0.41 (x) from a float64
//! reference, where `PyTorch`'s own f16 is 0.026 and 0.021; with each conv
//! summed in f32, 0.032 and 0.028.
//!
//! ## Recovery
//!
//! bunsen runs its patch convolutions (a kernel equal to its stride: the
//! vision transformers' patch embeddings, Mllama's) as one matmul,
//! `bunsen::ops::conv::patch_conv2d`; that stays correct once the conv is
//! fixed. Other convolutions in half precision on the cubecl backends keep the
//! error until then, in a build without `autotune`.

use bunsen::{
    burner::dtypes::{
        DTypeUsage,
        dtype_usage,
    },
    support::testing::cpu_device,
};
use burn::{
    prelude::*,
    tensor::{
        DType,
        Distribution,
        module::conv2d,
        ops::ConvOptions,
    },
};

/// The half-precision dtypes the reproduction covers.
pub const HALF_DTYPES: [DType; 2] = [DType::BF16, DType::F16];

/// The mean absolute error, over the mean magnitude of `expected`.
fn relative_error(
    got: Tensor<2>,
    expected: Tensor<2>,
) -> f64 {
    let error = (got - expected.clone()).abs().mean().into_scalar::<f32>();
    f64::from(error / expected.abs().mean().into_scalar::<f32>())
}

/// The [`HALF_DTYPES`] `device` computes in; wgpu has no bf16 arithmetic.
pub fn half_dtypes_on(device: &Device) -> Vec<DType> {
    HALF_DTYPES
        .into_iter()
        .filter(|&dtype| dtype_usage(device, dtype).contains(DTypeUsage::Arithmetic))
        .collect()
}

/// A `[c_out, c_in, k, k]` patch conv's relative error from f32 on the CPU,
/// in the half `dtype` on `device`, as `conv2d` and as the patches' `matmul`.
///
/// # Returns
/// `(conv, matmul)`.
pub fn half_errors(
    device: &Device,
    dtype: DType,
    c_in: usize,
    kernel: usize,
) -> (f64, f64) {
    let cpu = cpu_device();
    let [batch, c_out, side] = [2, 256, 8 * kernel];
    let x = Tensor::<4>::random(
        [batch, c_in, side, side],
        Distribution::Normal(0.0, 1.0),
        &cpu,
    );
    let w = Tensor::<4>::random(
        [c_out, c_in, kernel, kernel],
        Distribution::Normal(0.0, 0.05),
        &cpu,
    );
    // Both sides start from the same half-rounded values.
    let (x, w) = (
        x.cast(dtype).cast(DType::F32),
        w.cast(dtype).cast(DType::F32),
    );
    let options = ConvOptions::new([kernel, kernel], [0, 0], [1, 1], 1);
    // `[batch * rows * cols, c_out]`, the patches row by row.
    let rows_of = |y: Tensor<4>| y.permute([0, 2, 3, 1]).reshape([-1, c_out as i32]);
    let n = side / kernel;
    let patches = |x: Tensor<4>| {
        x.reshape([batch, c_in, n, kernel, n, kernel])
            .permute([0, 2, 4, 1, 3, 5])
            .reshape([batch * n * n, c_in * kernel * kernel])
    };
    let expected = rows_of(conv2d(x.clone(), w.clone(), None, options.clone()));

    let on = |t: Tensor<4>| t.to_device(device).cast(dtype);
    let conv = rows_of(conv2d(on(x.clone()), on(w.clone()), None, options));
    let matmul = patches(on(x)).matmul(on(w).reshape([c_out, c_in * kernel * kernel]).transpose());
    let back = |t: Tensor<2>| t.cast(DType::F32).to_device(&cpu);
    (
        relative_error(back(conv), expected.clone()),
        relative_error(back(matmul), expected),
    )
}

#[cfg(test)]
mod tests {
    use bunsen::support::testing::performance_device;

    use super::*;

    /// No worse than the matmul, but for rounding.
    const SLACK: f64 = 1.5;

    /// The reproduction: a half-precision conv is as accurate as its matmul.
    #[test]
    #[ignore = "burn defect: a half-precision conv2d on the cubecl backends accumulates in half; see \
                the module docs"]
    fn test_half_conv_is_as_accurate_as_its_matmul() {
        for device in [cpu_device(), performance_device()] {
            for dtype in half_dtypes_on(&device) {
                let (conv, matmul) = half_errors(&device, dtype, 3, 14);
                assert!(
                    conv <= SLACK * matmul,
                    "{device:?} {dtype:?}: conv {conv:.2e}, matmul {matmul:.2e}"
                );
            }
        }
    }

    /// The CPU's half-precision conv is as accurate as its matmul.
    #[test]
    fn test_cpu_half_conv_is_correct() {
        let device = cpu_device();
        for dtype in HALF_DTYPES {
            let (conv, matmul) = half_errors(&device, dtype, 3, 14);
            assert!(
                conv <= SLACK * matmul,
                "{dtype:?}: conv {conv:.2e}, matmul {matmul:.2e}"
            );
        }
    }

    /// The behaviour pin: on the cubecl backends, without `autotune`, the conv
    /// is several times its matmul's error today. (With it, the error follows
    /// the kernel the tuner picks per shape; see the module docs.)
    #[test]
    #[cfg(all(
        any(feature = "cuda", feature = "wgpu", feature = "metal"),
        not(feature = "autotune")
    ))]
    fn test_pin_cubecl_half_conv_is_inaccurate() {
        let device = performance_device();
        for dtype in half_dtypes_on(&device) {
            let (conv, matmul) = half_errors(&device, dtype, 3, 14);
            assert!(
                conv > 4.0 * matmul,
                "{device:?} {dtype:?}: conv {conv:.2e}, matmul {matmul:.2e}: the half conv defect \
                 is fixed. Un-ignore `test_half_conv_is_as_accurate_as_its_matmul`; \
                 `bunsen::ops::conv::patch_conv2d` can stay (a matmul is the patch conv's natural \
                 form) but is no longer a workaround."
            );
        }
    }

    /// The error against the reduction's length (`c_in · k²`): a half
    /// accumulator's grows with it.
    #[test]
    #[ignore = "diagnostic report, not an assertion"]
    fn test_report_reduction_sweep() {
        let device = performance_device();
        for dtype in half_dtypes_on(&device) {
            for (c_in, kernel) in [
                (64, 1),
                (3, 7),
                (256, 1),
                (3, 14),
                (1024, 1),
                (256, 3),
                (12, 14),
            ] {
                let (conv, matmul) = half_errors(&device, dtype, c_in, kernel);
                eprintln!(
                    "{device:?} {dtype:?} c_in {c_in:4} k {kernel:2} (reduction {:5}): conv \
                     {conv:.2e}, matmul {matmul:.2e}, ratio {:.1}",
                    c_in * kernel * kernel,
                    conv / matmul
                );
            }
        }
    }
}
