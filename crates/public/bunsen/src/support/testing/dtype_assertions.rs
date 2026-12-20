//! The dtype traits' shared test helper.

use burn::{
    prelude::*,
    tensor::{
        DType,
        FloatDType,
    },
};

use crate::burner::module::{
    CoercesInput,
    ResultDType,
};

/// Asserts `block` coerces its own float input ([`CoercesInput`]): `forward`
/// on `input` at an off dtype gives what it gives at the block's
/// [`preferred_dtype`](crate::burner::module::InputDTypes::preferred_dtype),
/// to within `atol`, each result in the dtype the block's [`ResultDType`]
/// says for its input.
///
/// The off dtype is bf16 for a block that prefers f32 or f64, and f32 for one
/// that prefers a half dtype. The input is rounded through the half dtype
/// first, so both runs see the same values; a block that coerces then runs
/// the same computation twice. Build the block and the input on the CPU
/// device ([`cpu_device`](super::cpu_device)), which computes in every float
/// dtype, so the off run is meaningful wherever the suite runs.
///
/// # Panics
/// If the two results differ by more than `atol` anywhere, or either is not
/// in the dtype [`ResultDType::result_dtype`] gives.
pub fn assert_coerces_input<B: CoercesInput + ResultDType, const D: usize, const E: usize>(
    block: &B,
    input: Tensor<D>,
    forward: impl Fn(&B, Tensor<D>) -> Tensor<E>,
    atol: f64,
) {
    let preferred = block.preferred_dtype();
    let half = match preferred {
        FloatDType::F16 | FloatDType::BF16 => preferred,
        _ => FloatDType::BF16,
    };
    let off = if half == preferred {
        FloatDType::F32
    } else {
        FloatDType::BF16
    };
    let x = input.cast(DType::from(half));
    let at_preferred = forward(block, x.clone().cast(DType::from(preferred)));
    let at_off = forward(block, x.cast(DType::from(off)));
    for (input, result) in [(preferred, &at_preferred), (off, &at_off)] {
        assert_eq!(
            result.dtype(),
            DType::from(block.result_dtype(input)),
            "the result of a {input:?} input"
        );
    }
    let gap = (at_preferred.cast(DType::F32) - at_off.cast(DType::F32))
        .abs()
        .max()
        .into_scalar::<f32>();
    assert!(
        f64::from(gap) <= atol,
        "a {off:?} input is {gap} from a {preferred:?} one, over {atol}: the block does not \
         coerce its input"
    );
}

#[cfg(test)]
mod tests {
    use burn::nn::LinearConfig;
    use serial_test::serial;

    use super::*;
    use crate::{
        burner::module::{
            DTypeMapper,
            DTypeWrapped,
        },
        support::testing::cpu_device,
    };

    /// The gap is the largest elementwise difference, whatever the dtype; the
    /// bound is a fraction of the reference's largest magnitude, here 4.
    #[test]
    fn test_close_to_largest() {
        let device = cpu_device();
        let expected = Tensor::<1>::from_data([1.0f32, -4.0, 0.001], &device);
        let actual = Tensor::<1>::from_data([1.1f32, -4.0, 0.1], &device).cast(DType::BF16);
        let gap = max_abs_gap(actual.clone(), expected.clone());
        assert!((gap - 0.1).abs() < 0.01, "{gap}");
        let fraction = gap_to_largest(actual.clone(), expected.clone());
        assert!((fraction - 0.025).abs() < 0.0025, "{fraction}");
        assert_close_to_largest("toy", actual, expected, 0.05);
    }

    /// A gap over the fraction of the largest magnitude panics, naming the gap,
    /// the fraction, and the largest value.
    #[test]
    #[should_panic(expected = "toy: off by 0.5, over 0.05 of the largest value 4")]
    fn test_close_to_largest_refuses() {
        let device = cpu_device();
        let expected = Tensor::<1>::from_data([1.0f32, -4.0], &device);
        let actual = Tensor::<1>::from_data([1.5f32, -4.0], &device);
        assert_close_to_largest("toy", actual, expected, 0.05);
    }

    /// A wrapped bf16 layer coerces; the bare layer fed an f32 input does not
    /// (burn-flex refuses the mixed op).
    #[test]
    #[serial]
    fn test_assert_coerces_input() {
        let device = cpu_device();
        let linear = LinearConfig::new(3, 2)
            .init(&device)
            .map(&mut DTypeMapper::new(DType::BF16));
        let x = Tensor::<2>::from_data([[0.5f32, -1.0, 2.0]], (&device, DType::F32));
        let wrapped = DTypeWrapped::new(linear.clone());
        assert_coerces_input(
            &wrapped,
            x.clone(),
            |b, x| b.call(x, |m, x| m.forward(x)),
            0.0,
        );

        struct Bare(burn::nn::Linear);
        impl crate::burner::module::InputDTypes for Bare {
            fn preferred_dtype(&self) -> FloatDType {
                FloatDType::BF16
            }
        }
        impl CoercesInput for Bare {}
        impl ResultDType for Bare {
            fn result_dtype(
                &self,
                _input: FloatDType,
            ) -> FloatDType {
                FloatDType::BF16
            }
        }
        let bare = Bare(linear);
        let refused = std::panic::catch_unwind(core::panic::AssertUnwindSafe(|| {
            assert_coerces_input(&bare, x, |b, x| b.0.forward(x), 0.0)
        }));
        assert!(
            refused.is_err(),
            "a block that does not coerce fails the check"
        );
    }
}

/// The fraction of the reference's largest magnitude a toy's bf16 run may be
/// off by: bf16 keeps 8 bits of significand (a relative step of `2^-8`, about
/// 0.4%), and a toy's few layers compound that to well under 5%. A kit that
/// measured its own gap checks against that instead.
///
/// Measured over the dense language-model toys (Llama's, Gemma's and
/// Qwen3's, [`gap_to_largest`] of their bf16 logits): worst 0.0238, Qwen3's
/// `toy`, alike on the CPU and on CUDA; so the bound is about twice the worst.
/// wgpu runs no bf16 matmul.
pub const BF16_TOY_FRACTION: f32 = 0.05;

/// The fraction of the reference's largest magnitude a mixture-of-experts
/// toy's bf16 run may be off by, past [`BF16_TOY_FRACTION`]: in bf16 a
/// token's routing can flip, and rounding moves the gap more.
///
/// Measured ([`gap_to_largest`] of the bf16 logits, alike on the CPU and on
/// CUDA; wgpu runs no bf16 matmul): Qwen3's expert toys 0.0423 (`toy_moe`) and
/// 0.0632 (`toy_moe_unnormalized`, the worst), `OLMoE`'s 0.0111 (`olmoe_toy`)
/// and 0.0547 (`olmoe_toy_gqa`); so the bound is about 1.6 times the worst.
/// `transformers`' own bf16 runs land 7.1% and 3.9% (Qwen3's, each flipping
/// one token's experts at layer 2) and 1.3% and 2.2% (`OLMoE`'s, whose router
/// logits are far enough apart that bf16 routes as float64 does) off their
/// float64 ones.
pub const BF16_MOE_TOY_FRACTION: f32 = 0.1;

/// The largest elementwise gap between `actual`, of any float dtype, and
/// `expected`, in `f32`.
pub fn max_abs_gap<const D: usize>(
    actual: Tensor<D>,
    expected: Tensor<D>,
) -> f32 {
    (actual.cast(DType::F32) - expected.cast(DType::F32))
        .abs()
        .max()
        .into_scalar::<f32>()
}

/// The largest elementwise gap between `actual`, of any float dtype, and
/// `expected`, as a fraction of `expected`'s largest magnitude: `max |actual -
/// expected| / max |expected|`, what [`assert_close_to_largest`] holds to its
/// `fraction`. A bound's measurement.
pub fn gap_to_largest<const D: usize>(
    actual: Tensor<D>,
    expected: Tensor<D>,
) -> f32 {
    let scale = expected.clone().abs().max().into_scalar::<f32>();
    max_abs_gap(actual, expected) / scale
}

/// Asserts `actual`, of any float dtype, is within `fraction` of `expected`'s
/// largest magnitude everywhere: `max |actual - expected| <= fraction * max
/// |expected|`. The check for a model run in a narrower dtype against its
/// `f32` answers, where an elementwise relative tolerance fails on the
/// smallest values.
///
/// # Panics
/// When the gap is over the bound; the message names `what` and both.
#[track_caller]
pub fn assert_close_to_largest<const D: usize>(
    what: &str,
    actual: Tensor<D>,
    expected: Tensor<D>,
    fraction: f32,
) {
    let scale = expected.clone().abs().max().into_scalar::<f32>();
    let gap = max_abs_gap(actual, expected);
    assert!(
        gap <= fraction * scale,
        "{what}: off by {gap}, over {fraction} of the largest value {scale}"
    );
}
