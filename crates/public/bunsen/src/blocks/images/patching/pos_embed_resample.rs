//! # Resampling a learnt position table to another patch grid
//!
//! [`PosEmbedResample`]: how a vision transformer's learnt absolute position
//! table, learnt over one patch grid, meets an input of another: not at all
//! (the model runs at its own size), or resampled bicubic to the input's
//! grid by one of two coordinate rules, to the grid's size or by a scale
//! factor of the grid plus an offset.
//!
//! ## Discussion
//!
//! Both rules are torch's `interpolate(mode="bicubic", align_corners=False)`
//! without antialiasing: Keys' cubic convolution at `a = -0.75`, taps past
//! an edge clamped onto it. [`ToSize`](PosEmbedResample::ToSize) is
//! `transformers`' `Dinov2Embeddings.interpolate_pos_encoding` (`size=`).
//! [`ScaleOffset`](PosEmbedResample::ScaleOffset) is upstream `DINOv2`'s
//! `interpolate_pos_encoding` (`scale_factor=((h + 0.1) / M, (w + 0.1) /
//! M)`): torch takes the output size from the scale factor (`floor(M * s)`)
//! and then samples with the scale factor itself, so output `i` reads
//! source `(i + 0.5) * M / (h + 0.1) - 0.5` where the size rule reads
//! `(i + 0.5) * M / h - 0.5`.
//!
//! burn's `interpolate` takes only the resolved output size, so
//! [`ToSize`](PosEmbedResample::ToSize) runs through it (its bicubic is
//! torch's: `a = -0.75`, the same half-pixel coordinates, the edges
//! clamped), and [`ScaleOffset`](PosEmbedResample::ScaleOffset) computes
//! its per-axis weights on the host and applies them as two matmuls.
//!
//! timm's `dynamic_img_size` (`resample_abs_pos_embed`) is neither rule: it
//! antialiases by default, which torch computes with the PIL-like `a = -0.5`
//! filter.

use alloc::{
    format,
    vec,
    vec::Vec,
};

use burn::{
    config::Config,
    prelude::Tensor,
    tensor::{
        DType,
        TensorData,
        module::interpolate,
        ops::{
            InterpolateMode,
            InterpolateOptions,
        },
    },
};
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float;

use crate::errors::{
    BunsenResult,
    ConstraintError,
};

/// Keys' cubic convolution parameter in torch's bicubic `interpolate`
/// (and `OpenCV`'s `INTER_CUBIC`).
const TORCH_BICUBIC_A: f64 = -0.75;

/// How a learnt position table, learnt over the model's own patch grid,
/// meets an input of another grid.
///
/// ## Discussion
///
/// [`ToSize`](Self::ToSize) is `transformers`' `DINOv2` and Depth Anything
/// rule; [`ScaleOffset`](Self::ScaleOffset) with `offset` `0.1` upstream
/// `DINOv2`'s (`interpolate_offset`, which its register models set to 0),
/// as Video-Depth-Anything runs it. See the
/// [module docs](crate::blocks::images::patching::pos_embed_resample).
#[derive(Config, Debug, Copy, PartialEq)]
pub enum PosEmbedResample {
    /// Not resampled: the model runs at its own image size alone.
    Fixed,

    /// Bicubic to the grid's size: output `i` of `n` reads the table's side
    /// `m` at `(i + 0.5) * m / n - 0.5`.
    ToSize,

    /// Bicubic by the scale factor `(n + offset) / m` per side: output `i`
    /// reads `(i + 0.5) * m / (n + offset) - 0.5`, where torch's output
    /// size `floor(m * (n + offset) / m)` must be `n`.
    ScaleOffset {
        /// Added to each side of the grid before the scale is taken.
        offset: f64,
    },
}

impl PosEmbedResample {
    /// Whether the table is resampled to another grid, so the model runs
    /// at other sizes than its own.
    pub fn resamples(&self) -> bool {
        !matches!(self, Self::Fixed)
    }

    /// Checks the rule: a [`ScaleOffset`](Self::ScaleOffset)'s offset is a
    /// finite, non-negative number.
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) when it
    /// is not.
    pub fn try_validate(&self) -> BunsenResult<()> {
        match self {
            Self::ScaleOffset { offset } if !(offset.is_finite() && *offset >= 0.0) => {
                Err(ConstraintError::custom(
                    "PosEmbedResample",
                    "offset",
                    format!("the offset must be finite and non-negative, not {offset}"),
                )
                .into())
            }
            _ => Ok(()),
        }
    }

    /// The patch rows of a position table, learnt over `table_grid`, at
    /// `grid`: the table itself at its own grid (both references skip the
    /// resample there), else resampled by the rule. The resample runs in
    /// `f32` (`f64` for an `f64` table), as the references widen to it,
    /// and returns the table's dtype.
    ///
    /// # Arguments
    ///
    /// - `table`: `[1, table_grid[0] * table_grid[1], d]`, row by row.
    /// - `table_grid`: `[height, width]`, the grid the table was learnt over.
    /// - `grid`: `[height, width]`, the grid to resample it to.
    ///
    /// # Returns
    ///
    /// `[1, grid[0] * grid[1], d]`, row by row.
    ///
    /// # Panics
    ///
    /// For another grid under [`Fixed`](Self::Fixed); for an empty grid;
    /// for a [`ScaleOffset`](Self::ScaleOffset) whose scale gives torch
    /// another output size than `grid` (upstream `DINOv2` asserts it too).
    pub fn resample(
        &self,
        table: Tensor<3>,
        table_grid: [usize; 2],
        grid: [usize; 2],
    ) -> Tensor<3> {
        let [th, tw] = table_grid;
        let [d] = crate::contracts::unpack_shape_contract!(
            ["one", "table_h" * "table_w", "d"],
            &table.dims(),
            &["d"],
            &[("one", 1), ("table_h", th), ("table_w", tw)]
        );
        if grid == table_grid {
            return table;
        }
        let [h, w] = grid;
        assert!(
            h > 0 && w > 0,
            "a position table resampled to an empty {h}x{w} grid"
        );
        let dtype = table.dtype();
        let table = match dtype {
            DType::F64 => table,
            _ => table.cast(DType::F32),
        };
        let resampled = match self {
            Self::Fixed => panic!(
                "a fixed position table, learnt over a {th}x{tw} grid, at a {h}x{w} grid: the \
                 model runs at its own size"
            ),
            Self::ToSize => {
                let map = table.reshape([1, th, tw, d]).permute([0, 3, 1, 2]);
                interpolate(
                    map,
                    InterpolateOptions::new(InterpolateMode::Bicubic)
                        .with_align_corners(false)
                        .with_output_size(grid),
                )
                .permute([0, 2, 3, 1])
                .reshape([1, h * w, d])
            }
            Self::ScaleOffset { offset } => {
                let (device, work) = (table.device(), table.dtype());
                let weights = |input: usize, output: usize| {
                    Tensor::<2>::from_data(
                        TensorData::new(
                            scale_offset_weights(input, output, *offset),
                            [output, input],
                        ),
                        (&device, work),
                    )
                };
                // Rows, then columns: `[th, tw * d]` to `[h, tw * d]`, then
                // `[tw, h * d]` to `[w, h * d]`.
                let rows = weights(th, h).matmul(table.reshape([th, tw * d]));
                let cols = rows
                    .reshape([h, tw, d])
                    .swap_dims(0, 1)
                    .reshape([tw, h * d]);
                weights(tw, w)
                    .matmul(cols)
                    .reshape([w, h, d])
                    .swap_dims(0, 1)
                    .reshape([1, h * w, d])
            }
        };
        resampled.cast(dtype)
    }
}

/// [`PosEmbedResample::ScaleOffset`]'s weights for one side, `[output,
/// input]` row by row: torch's bicubic sampling with the scale factor
/// `(output + offset) / input`.
///
/// # Panics
///
/// When torch's output size for that scale factor, `floor(input * s)`, is
/// not `output`.
fn scale_offset_weights(
    input: usize,
    output: usize,
    offset: f64,
) -> Vec<f64> {
    // As upstream: `float(n + offset) / sqrt(N)`, a double, given to torch.
    let scale_factor = (output as f64 + offset) / input as f64;
    let size = (input as f64 * scale_factor).floor();
    assert!(
        size == output as f64,
        "a scale factor of ({output} + {offset}) / {input} gives torch {size} samples, not \
         {output}"
    );
    bicubic_weights(input, output, 1.0 / scale_factor)
}

/// torch's bicubic weights sampling `input` points at `output`, `[output,
/// input]` row by row: output `i` reads source `scale * (i + 0.5) - 0.5`
/// (`align_corners=False`), through Keys' kernel at
/// [`TORCH_BICUBIC_A`], its four taps' indices clamped to the edges.
///
/// ## Discussion
///
/// torch's `HelperInterpCubic::compute_indices_weights`, with its
/// `guard_index_and_lambda` (the tap index capped at the last sample, the
/// fraction clamped to `[0, 1]`) and `get_cubic_upsample_coefficients`.
fn bicubic_weights(
    input: usize,
    output: usize,
    scale: f64,
) -> Vec<f64> {
    let last = input as i64 - 1;
    let mut weights = vec![0.0; output * input];
    for (i, row) in weights.chunks_exact_mut(input).enumerate() {
        let source = scale * (i as f64 + 0.5) - 0.5;
        let index = (source.floor() as i64).min(last);
        let t = (source - index as f64).clamp(0.0, 1.0);
        for (tap, coefficient) in (-1..=2).zip(cubic_coefficients(t)) {
            row[(index + tap).clamp(0, last) as usize] += coefficient;
        }
    }
    weights
}

/// Keys' cubic convolution coefficients of the four taps around a sample
/// `t` past the second, at [`TORCH_BICUBIC_A`].
fn cubic_coefficients(t: f64) -> [f64; 4] {
    let a = TORCH_BICUBIC_A;
    let near = |x: f64| ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    let far = |x: f64| ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a;
    [far(t + 1.0), near(t), near(1.0 - t), far(2.0 - t)]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        errors::testing::ErrorMatcher,
        support::testing::{
            IDENTICAL,
            assert_tensors_close,
            cpu_device,
        },
    };

    /// The two rules, under the fixture's names.
    const RULES: [(&str, PosEmbedResample); 2] = [
        ("to_size", PosEmbedResample::ToSize),
        (
            "scale_offset",
            PosEmbedResample::ScaleOffset { offset: 0.1 },
        ),
    ];

    /// The fixture's grids: a 16:9 input's (518x924), and a smaller one's.
    #[cfg(feature = "store")]
    const GRIDS: [[usize; 2]; 2] = [[37, 66], [19, 27]];

    /// The largest absolute difference of each rule and grid against
    /// torch's, on `device` in `dtype`.
    #[cfg(feature = "store")]
    fn worst_against_torch(
        device: &burn::tensor::Device,
        dtype: DType,
    ) -> f64 {
        use crate::support::testing::{
            ToyFixture,
            testdata,
        };

        let fixture = ToyFixture::load_io(testdata!("vit/pos_embed_resample.safetensors"), device);
        let table = fixture.io_as::<3>("table", dtype);
        let mut worst: f64 = 0.0;
        for (name, rule) in RULES {
            for grid @ [h, w] in GRIDS {
                let out = rule.resample(table.clone(), [37, 37], grid);
                assert_eq!((out.dtype(), out.dims()), (dtype, [1, h * w, 4]));
                let expected = fixture.io_as::<3>(&format!("{name}_{h}x{w}"), dtype);
                let gap: f64 = (out - expected).abs().max().into_scalar();
                eprintln!("{name} 37x37 to {h}x{w} in {dtype:?}: off by at most {gap:.2e}");
                worst = worst.max(gap);
            }
        }
        worst
    }

    /// Both rules are torch's bicubic `interpolate` on `DINOv2-S`'s 37x37
    /// table, to a 16:9 input's 37x66 grid and to a smaller 19x27, against
    /// the float64 fixture (`gen_pos_embed_resample_fixtures.py`). In f32
    /// on wgpu, a max abs diff of `1.7e-6` to the size (burn's bicubic,
    /// which takes its coordinates in f32) and `4.8e-7` by scale and offset,
    /// held to `1e-5`; in f64 on the CPU, `1.9e-14` (the coordinates'
    /// rounding, up to 36), held to `1e-12`. The two rules differ by up to
    /// `0.38` (37x66) and `1.08` (19x27) on this unit-normal table.
    #[cfg(feature = "store")]
    #[test]
    #[serial_test::serial]
    fn test_both_rules_are_torchs() {
        use crate::support::testing::{
            NamedBound,
            guarded_performance_device,
        };

        let (device, _memory) = guarded_performance_device();
        let worst = worst_against_torch(&device, DType::F32);
        NamedBound::new("bicubic f32 against torch", 1e-5).assert_holds(
            "the resampled position table",
            worst,
            &device,
        );
        let cpu = cpu_device();
        if !cpu.supports_dtype(DType::F64) {
            return;
        }
        let worst = worst_against_torch(&cpu, DType::F64);
        NamedBound::new("bicubic f64 against torch", 1e-12).assert_holds(
            "the resampled position table",
            worst,
            &cpu,
        );
    }

    /// At its own grid the table is returned as it is, by every rule
    /// (`ScaleOffset`'s scale would move it).
    #[test]
    fn test_own_grid_is_the_table() {
        let device = cpu_device();
        let table: Tensor<3> =
            Tensor::random([1, 12, 2], burn::tensor::Distribution::Default, &device);
        for rule in [PosEmbedResample::Fixed, RULES[0].1, RULES[1].1] {
            assert_tensors_close(
                &rule.resample(table.clone(), [3, 4], [3, 4]),
                &table,
                IDENTICAL,
            );
        }
    }

    /// Each row of a rule's weights sums to one: a constant table stays
    /// constant.
    #[test]
    fn test_weights_sum_to_one() {
        for (input, output) in [(37, 66), (37, 19), (3, 4), (1, 5)] {
            let weights = scale_offset_weights(input, output, 0.1);
            for row in weights.chunks_exact(input) {
                let sum: f64 = row.iter().sum();
                assert!((sum - 1.0).abs() < 1e-12, "{input} to {output}: {sum}");
            }
        }
    }

    /// A fixed table at another grid panics.
    #[test]
    #[should_panic(expected = "the model runs at its own size")]
    fn test_fixed_refuses_another_grid() {
        let device = cpu_device();
        let table: Tensor<3> = Tensor::zeros([1, 4, 2], &device);
        let _ = PosEmbedResample::Fixed.resample(table, [2, 2], [2, 3]);
    }

    /// A negative or non-finite offset is `Constraint`.
    #[test]
    fn test_illegal_offsets() {
        for offset in [-0.1, f64::NAN, f64::INFINITY] {
            ErrorMatcher::constraint()
                .constraint_on("PosEmbedResample", "offset")
                .assert_err(&PosEmbedResample::ScaleOffset { offset }.try_validate());
        }
        for rule in [PosEmbedResample::Fixed, RULES[0].1, RULES[1].1] {
            rule.try_validate().unwrap();
        }
    }
}
