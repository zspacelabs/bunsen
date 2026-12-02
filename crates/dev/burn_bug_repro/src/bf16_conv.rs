//! # A bf16 `conv2d` on CUDA accumulates in bf16.
//!
//! Affects the CUDA backend; `burn::backend::Flex` is correct.
//!
//! ## Expected semantics
//!
//! A bf16 convolution should be as accurate as the bf16 matmul it is: its
//! inputs and weights rounded to bf16, its products summed in f32 (as
//! `PyTorch`'s CUDA and CPU kernels, and burn's own bf16 `matmul`, do), the
//! sum rounded to bf16 once. A `[c_out, c_in, k, k]` conv whose stride is its
//! kernel is exactly a matmul of the input's `k x k` patches against the
//! weight's rows, so the two can be compared directly.
//!
//! ## The defect
//!
//! On CUDA, `conv2d` in bf16 is several times further from the f32 result
//! than the same patches' bf16 `matmul`, and the gap grows with the
//! reduction's length (`c_in · k²`), as a bf16 accumulator's does; the
//! matmul's stays at bf16's rounding (measured on an RTX 3090, burn 0.22.1,
//! cubecl-cuda 0.11.3, by `test_report_reduction_sweep`):
//!
//! | reduction | conv | matmul | ratio |
//! |---|---|---|---|
//! | 64 (1 x 1, 64 channels) | 8.3e-3 | 1.4e-3 | 5.8 |
//! | 147 (7 x 7, 3 channels) | 1.2e-2 | 1.4e-3 | 8.9 |
//! | 588 (14 x 14, 3 channels) | 2.5e-2 | 1.4e-3 | 17.5 |
//! | 2352 (14 x 14, 12 channels) | 5.0e-2 | 1.4e-3 | 35.2 |
//!
//! (The relative mean error from f32 on the CPU, from the same bf16-rounded
//! inputs and weights.)
//!
//! ## Why it matters
//!
//! Llama 3.2 Vision's patch embedding is a 14 x 14 conv over 4 tiles of 560 x
//! 560 pixels. Its error, carried through 40 vision layers, moved the model's
//! logits by 1.2 in bf16 on CUDA, five times `transformers`' own bf16 error.
//!
//! ## Recovery
//!
//! bunsen runs its patch convolutions (a kernel equal to its stride: the
//! vision transformers' patch embeddings, Mllama's) as one matmul,
//! `bunsen::ops::conv::patch_conv2d`; that stays correct once the conv is
//! fixed. Other convolutions in bf16 on CUDA keep the error until then.

use burn::{
    prelude::*,
    tensor::{
        DType,
        Distribution,
        module::conv2d,
        ops::ConvOptions,
    },
};

/// The mean absolute error, over the mean magnitude of `expected`.
fn relative_error(
    got: Tensor<2>,
    expected: Tensor<2>,
) -> f64 {
    let error = (got - expected.clone()).abs().mean().into_scalar::<f32>();
    f64::from(error / expected.abs().mean().into_scalar::<f32>())
}

/// A `[c_out, c_in, k, k]` patch conv's relative error from f32 on the CPU,
/// in bf16 on `device`, as `conv2d` and as the patches' `matmul`.
///
/// # Returns
/// `(conv, matmul)`.
pub fn bf16_errors(
    device: &Device,
    c_in: usize,
    kernel: usize,
) -> (f64, f64) {
    let cpu = Device::default();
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
    // Both sides start from the same bf16-rounded values.
    let (x, w) = (
        x.cast(DType::BF16).cast(DType::F32),
        w.cast(DType::BF16).cast(DType::F32),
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

    let on = |t: Tensor<4>| t.to_device(device).cast(DType::BF16);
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
    use bunsen::support::testing::{
        cpu_device,
        performance_device,
    };

    use super::*;

    /// No worse than the matmul, but for rounding.
    const SLACK: f64 = 1.5;

    /// The reproduction: a bf16 conv is as accurate as its matmul.
    #[test]
    #[ignore = "burn defect: a bf16 conv2d on CUDA accumulates in bf16; see the module docs"]
    fn test_bf16_conv_is_as_accurate_as_its_matmul() {
        for device in [cpu_device(), performance_device()] {
            let (conv, matmul) = bf16_errors(&device, 3, 14);
            assert!(
                conv <= SLACK * matmul,
                "{device:?}: conv {conv:.2e}, matmul {matmul:.2e}"
            );
        }
    }

    /// The CPU's bf16 conv is as accurate as its matmul.
    #[test]
    fn test_cpu_bf16_conv_is_correct() {
        let (conv, matmul) = bf16_errors(&cpu_device(), 3, 14);
        assert!(
            conv <= SLACK * matmul,
            "conv {conv:.2e}, matmul {matmul:.2e}"
        );
    }

    /// The behaviour pin: on CUDA, the conv is several times its matmul's
    /// error today.
    #[test]
    #[cfg(feature = "cuda")]
    fn test_pin_cuda_bf16_conv_is_inaccurate() {
        let (conv, matmul) = bf16_errors(&performance_device(), 3, 14);
        assert!(
            conv > 4.0 * matmul,
            "conv {conv:.2e}, matmul {matmul:.2e}: the bf16 conv defect is fixed. Un-ignore \
             `test_bf16_conv_is_as_accurate_as_its_matmul`; `bunsen::ops::conv::patch_conv2d` can \
             stay (a matmul is the patch conv's natural form) but is no longer a workaround."
        );
    }

    /// The error against the reduction's length (`c_in · k²`): a bf16
    /// accumulator's grows with it.
    #[test]
    #[ignore = "diagnostic report, not an assertion"]
    fn test_report_reduction_sweep() {
        let device = performance_device();
        for (c_in, kernel) in [(64, 1), (3, 7), (256, 1), (3, 14), (1024, 1), (12, 14)] {
            let (conv, matmul) = bf16_errors(&device, c_in, kernel);
            eprintln!(
                "{device:?} c_in {c_in:4} k {kernel:2} (reduction {:5}): conv {conv:.2e}, matmul \
                 {matmul:.2e}, ratio {:.1}",
                c_in * kernel * kernel,
                conv / matmul
            );
        }
    }
}
