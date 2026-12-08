<!--
DRAFT, NOT FILED. The issue for `half_conv.rs` beside this file, for tracel-ai/burn
(the kernel is in tracel-ai/cubek's cubek-convolution; the default strategy is burn-cubecl's).
-->

# cubecl: f16/bf16 `conv2d` accumulates in half precision without `autotune` (direct kernel)

## Summary

On the cubecl backends (CUDA, wgpu), a half-precision `conv2d` sums its products in the
half dtype. Its error grows with the reduction length (`c_in · k_h · k_w`), up to about 35x that
of the same computation done as a half-precision `matmul`, which accumulates in f32. Flex is
correct.

Without the `autotune` feature, `ConvStrategy::default()` is `Direct`, so every convolution runs
`direct_conv2d_kernel<E>`. That kernel keeps its running `sum` in `E`. With `autotune`, CUDA picks
GEMM kernels and is accurate. wgpu is accurate only for 1x1 convs, through the im2col path; its
larger kernels still run the direct kernel.

## Environment

- burn 0.22.1, cubecl 0.11.3, cubek-convolution 0.3.1, cubek-matmul 0.3.1
- RTX 3090 (sm_86), CUDA backend and wgpu (Vulkan) backend
- burn with `default-features = false` (no `autotune`, no `fusion`), and separately with `autotune`
- Checked on `main`: cubek `e81f99c390` (2026-12-07) still has the same `sum` in
  `direct_conv2d_kernel`, and burn `main` still defaults to `ConvStrategy::Direct` without `autotune`.

## Reproduction

A conv whose stride equals its kernel is exactly a matmul of the input's patches against the
weight's rows. So the same half-rounded operands can be run both ways and compared with an f32
reference on Flex:

```rust
use burn::{
    prelude::*,
    tensor::{DType, Distribution, module::conv2d, ops::ConvOptions},
};

/// Relative mean error from f32 on Flex, as `(conv2d, matmul)`, of a stride-`k` `k x k` conv
/// in the half `dtype` on `device`.
fn half_errors(device: &Device, dtype: DType, c_in: usize, k: usize) -> (f32, f32) {
    let cpu = Device::flex();
    let [batch, c_out, side] = [2, 256, 8 * k];
    let x = Tensor::<4>::random([batch, c_in, side, side], Distribution::Normal(0.0, 1.0), &cpu)
        .cast(dtype)
        .cast(DType::F32);
    let w = Tensor::<4>::random([c_out, c_in, k, k], Distribution::Normal(0.0, 0.05), &cpu)
        .cast(dtype)
        .cast(DType::F32);
    let options = ConvOptions::new([k, k], [0, 0], [1, 1], 1);
    let rows = |y: Tensor<4>| y.permute([0, 2, 3, 1]).reshape([-1, c_out as i32]);
    let n = side / k;
    let patches = |x: Tensor<4>| {
        x.reshape([batch, c_in, n, k, n, k])
            .permute([0, 2, 4, 1, 3, 5])
            .reshape([batch * n * n, c_in * k * k])
    };
    let expected = rows(conv2d(x.clone(), w.clone(), None, options.clone()));

    let on = |t: Tensor<4>| t.to_device(device).cast(dtype);
    let conv = rows(conv2d(on(x.clone()), on(w.clone()), None, options));
    let matmul = patches(on(x)).matmul(on(w).reshape([c_out, c_in * k * k]).transpose());

    let err = |got: Tensor<2>| {
        let got = got.cast(DType::F32).to_device(&cpu);
        let e = (got - expected.clone()).abs().mean().into_scalar::<f32>();
        e / expected.clone().abs().mean().into_scalar::<f32>()
    };
    (err(conv), err(matmul))
}

#[test]
fn half_conv_is_as_accurate_as_its_matmul() {
    let device = Device::cuda(0); // or Device::wgpu(DeviceKind::DefaultDevice), with DType::F16
    for dtype in [DType::F16, DType::BF16] {
        let (conv, matmul) = half_errors(&device, dtype, 3, 14);
        assert!(conv <= 1.5 * matmul, "{dtype:?}: conv {conv:.2e}, matmul {matmul:.2e}");
    }
}
```

The same test passes on `Device::flex()`.

## Measured

Each cell is the relative mean error from f32, conv over matmul, with their ratio. These runs
are without `autotune`:

| reduction (`c_in · k²`) | bf16 CUDA | f16 CUDA | f16 wgpu |
|---|---|---|---|
| 64 (1x1, 64 ch) | 8.3e-3 / 1.4e-3 (5.9x) | 1.0e-3 / 1.8e-4 (5.9x) | 1.0e-3 / 1.8e-4 (5.9x) |
| 147 (7x7, 3 ch) | 1.3e-2 / 1.4e-3 (8.9x) | 1.6e-3 / 1.8e-4 (8.9x) | 1.6e-3 / 1.8e-4 (8.8x) |
| 588 (14x14, 3 ch) | 2.5e-2 / 1.4e-3 (17.6x) | 3.1e-3 / 1.8e-4 (17.7x) | 3.1e-3 / 1.8e-4 (17.5x) |
| 2304 (3x3, 256 ch) | 4.8e-2 / 1.4e-3 (34.1x) | 6.2e-3 / 1.8e-4 (34.9x) | 5.3e-3 / 1.8e-4 (30.2x) |

The ratio grows roughly linearly with the reduction length, as a half-precision accumulator's error
does. The matmul's error stays at the dtype's rounding.

With `autotune`:

- **CUDA:** f16 and bf16 have ratio 1.0 at every reduction above.
- **wgpu f16:** 1x1 convs have ratio 1.0 (`conv_im2col_1x1`). Every larger kernel is unchanged
  (8.8x at 147, 30.2x at 2304).

## Effect on real models

- **YOLOv8 classifiers** (3x3 and 1x1 convs; a port validated against the reference package in
  float64), in f16 on CUDA:
  - logits are 0.12 (`yolov8n-cls`) and 0.41 (`yolov8x-cls`) from float64, where PyTorch's own f16
    gets 0.026 and 0.021;
  - with each conv summed in f32, they are 0.032 and 0.028.
- **Llama 3.2 Vision:** the 14x14 patch embedding in bf16 on CUDA moved the logits by 1.2, five
  times transformers' own bf16 error.

## Cause

- **`burn-cubecl/src/kernel/conv/base.rs`:** `ConvStrategy::default()` is `Autotune` under the
  `autotune` feature and `Direct` otherwise ("the more memory-conservative algorithm").
- **`cubek-convolution/src/kernels/forward/direct.rs`:** `direct_conv2d_kernel<E: Numeric, ..>`
  starts with `let mut sum = bias.unwrap_or_else(|| Vector::zero());`, a `Vector<E, _>`, and adds
  every product into it.
- **Every other path accumulates in f32 for a half output:**
  - the implicit-GEMM convolutions (`forward/implicit_gemm/launch.rs`);
  - the 1x1 im2col convolution;
  - burn's matmul.

  Each sets its dtypes through `MatmulElems::from_globals`, which picks an f32 accumulator for an
  f16 or bf16 output.

## Suggested fix

Have the direct kernel accumulate in f32 when `E` is a half type. Its `sum` and per-channel
partials would be `f32` vectors, each product's operands cast up before the add, and the result
cast to `E` once at the store, matching the dtypes `from_globals` gives the GEMM paths. An
alternative is to keep the direct kernel out of half-precision convs, by default and as an
autotune candidate, though wgpu currently has no other kernel for its k > 1 convs.

## Related

- #6140 / #6480: TF32 for f32 matmuls (a precision default; `allow_tf32` is on main).
- tracel-ai/cubecl#1053: a request for separate accumulation precision for matmul.
- #6582: Flex's f16 matmul rounds partial sums to f16 in long contractions. It is the same kind
  of error, on another backend and op.
