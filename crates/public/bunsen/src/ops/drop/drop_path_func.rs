//! Stochastic depth, as a function.

use burn::{
    prelude::Tensor,
    tensor::{
        Device,
        Distribution,
    },
};

use crate::support::validators;

/// Stochastic depth: zeros whole batch rows at random.
///
/// Each row of the leading (batch) axis is kept or zeroed as a unit, with
/// probability `drop_prob` of being zeroed; applied to a residual branch, this
/// skips the branch for that sample. Returns `x` unchanged unless `training`
/// is set and `drop_prob > 0`. The mask is drawn in f32 and cast to `x`'s
/// dtype, so a half-precision `x` meets a mask of its own dtype.
///
/// The [`DropPath`] module wraps this, passing `training` from whether
/// autodiff is enabled.
///
/// Paper: [Deep Networks with Stochastic Depth][ref:huang2016] (Huang et al.,
/// 2016).
///
/// # Arguments
///
/// * `x`: a `[batch, ...]` input tensor.
/// * `drop_prob`: Probability of dropping a path.
/// * `training`: Whether the model is in training mode.
/// * `scale_by_keep`: Whether to scale the output by `1 / (1 - drop_prob)`
///
/// # Returns
///
/// * Output tensor with the same shape as the input tensor.
///
/// # Panics
///
/// If `drop_prob` is not in `[0, 1]`.
///
/// [`DropPath`]: crate::blocks::images::drop::drop_path::DropPath
///
/// [ref:huang2016]: https://arxiv.org/abs/1603.09382
#[must_use]
pub fn drop_path<const D: usize>(
    x: Tensor<D>,
    drop_prob: f64,
    training: bool,
    scale_by_keep: bool,
) -> Tensor<D> {
    _drop_path_sample(
        x,
        drop_prob,
        training,
        scale_by_keep,
        |shape, keep_prob, device| {
            Tensor::<D>::random(shape, Distribution::Bernoulli(keep_prob), device)
        },
    )
}

/// Internal implementation of `DropPath`.
///
/// Deferred to a separate function to allow for testing sampling.
///
/// # Arguments
///
/// * `x`: Input tensor.
/// * `drop_prob`: Probability of dropping a path.
/// * `training`: Whether the model is in training mode.
/// * `scale_by_keep`: Whether to scale the output by `1 / (1 - drop_prob)`
/// * `sample`: Sampling function to generate the random tensor.
///
/// # Returns
///
/// * Output tensor with the same shape as the input tensor.
#[inline(always)]
#[must_use]
fn _drop_path_sample<const D: usize>(
    x: Tensor<D>,
    drop_prob: f64,
    training: bool,
    scale_by_keep: bool,
    sample: fn([usize; D], f64, &Device) -> Tensor<D>,
) -> Tensor<D> {
    validators::expect_probability(drop_prob);

    if !training || drop_prob == 0.0 {
        return x;
    }

    let keep_prob = 1.0 - drop_prob;

    // One draw per item of the batch, broadcast over the rest.
    let [batch] = crate::contracts::unpack_shape_contract!(["batch", ...], &x.dims(), &["batch"]);
    let mut shape = [1; D];
    shape[0] = batch;

    let random_tensor = sample(shape, keep_prob, &x.device());

    let random_tensor = if keep_prob > 0.0 && scale_by_keep {
        random_tensor.div_scalar(keep_prob)
    } else {
        random_tensor
    };

    let dtype = x.dtype();
    x * random_tensor.cast(dtype)
}

#[cfg(test)]
mod tests {
    use burn::{
        prelude::Tensor,
        tensor::{
            DType,
            Distribution,
        },
    };

    use super::*;
    use crate::support::testing::{
        cpu_device,
        seeded_tensor,
    };

    /// `drop_path` outside training is the identity; in training, its own
    /// Bernoulli draw keeps or zeroes each row whole, a kept row scaled by
    /// `1 / keep_prob`.
    #[test]
    fn test_drop_path_wrapper() {
        let device = cpu_device();
        let x = seeded_tensor::<3>(101, [8, 2, 4], Distribution::Uniform(0.5, 1.0), &device);

        let res = drop_path(x.clone(), 0.5, false, true);
        res.to_data().assert_eq(&x.to_data(), true);

        let res = drop_path(x.clone(), 0.5, true, true);
        let rows = |t: &Tensor<3>| -> Vec<Vec<f32>> {
            t.to_data_as::<f32>()
                .try_into_vec::<f32>()
                .unwrap()
                .chunks(8)
                .map(<[f32]>::to_vec)
                .collect()
        };
        for (got, row) in rows(&res).iter().zip(rows(&x)) {
            let dropped = got.iter().all(|&v| v == 0.0);
            let kept = got
                .iter()
                .zip(&row)
                .all(|(&g, &r)| (g - r / 0.5).abs() < 1e-6);
            assert!(dropped || kept, "{got:?} from {row:?}");
        }
    }

    /// The `[3, 2, 4]` input the `_drop_path_sample` tests drop rows of.
    fn sample_input(device: &Device) -> Tensor<3> {
        seeded_tensor::<3>(102, [3, 2, 4], Distribution::Uniform(0.0, 1.0), device)
    }

    /// Outside training, `_drop_path_sample` returns the input untouched,
    /// drawing no mask.
    #[test]
    fn test_drop_path_sample_is_identity_outside_training() {
        let device = cpu_device();
        let x = sample_input(&device);

        // No-op case: not training and drop_prob = 0.0
        let training = false;
        let drop_prob = 0.0;
        let scale_by_keep = false;
        let res = _drop_path_sample(x.clone(), drop_prob, training, scale_by_keep, |_, _, _| {
            unreachable!("nothing can drop, so no mask is drawn")
        });
        res.to_data().assert_eq(&x.to_data(), true);
    }

    /// In training at a zero drop probability, `_drop_path_sample` returns
    /// the input untouched, drawing no mask.
    #[test]
    fn test_drop_path_sample_is_identity_at_zero_drop_prob() {
        let device = cpu_device();
        let x = sample_input(&device);

        // No-op case: training, but drop_prob = 0.0
        let training = true;
        let drop_prob = 0.0;
        let scale_by_keep = false;
        let res = _drop_path_sample(x.clone(), drop_prob, training, scale_by_keep, |_, _, _| {
            unreachable!("nothing can drop, so no mask is drawn")
        });
        res.to_data().assert_eq(&x.to_data(), true);
    }

    /// In training, `_drop_path_sample` draws one `[batch, 1, 1]` keep mask
    /// at `1 - drop_prob` and multiplies each row by it, unscaled.
    #[test]
    fn test_drop_path_sample_masks_rows() {
        let device = cpu_device();
        let x = sample_input(&device);

        // Training, but no scaling
        let training = true;
        let drop_prob = 0.5;
        let scale_by_keep = false;
        let res = _drop_path_sample(
            x.clone(),
            drop_prob,
            training,
            scale_by_keep,
            |shape, keep_prob, device| {
                assert_eq!(shape, [3, 1, 1]);
                assert_eq!(keep_prob, 0.5);
                Tensor::<3>::from_data([[[1.0]], [[0.0]], [[1.0]]], device)
            },
        );
        res.to_data().assert_eq(
            &(x.clone() * Tensor::<3>::from_data([[[1.0]], [[0.0]], [[1.0]]], &device)).to_data(),
            true,
        );
    }

    /// With `scale_by_keep`, `_drop_path_sample` divides the kept rows by the
    /// keep probability.
    #[test]
    fn test_drop_path_sample_scales_by_keep() {
        let device = cpu_device();
        let x = sample_input(&device);

        // Training, with scaling
        let training = true;
        let drop_prob = 0.5;
        let keep_prob = 1.0 - drop_prob;
        let scale_by_keep = true;
        let res = _drop_path_sample(
            x.clone(),
            drop_prob,
            training,
            scale_by_keep,
            |shape, keep_prob, device| {
                assert_eq!(shape, [3, 1, 1]);
                assert_eq!(keep_prob, 0.5);
                Tensor::<3>::from_data([[[1.0]], [[0.0]], [[1.0]]], device)
            },
        );
        res.to_data().assert_eq(
            &(x.clone() * Tensor::<3>::from_data([[[1.0]], [[0.0]], [[1.0]]], &device))
                .div_scalar(keep_prob)
                .to_data(),
            true,
        );
    }

    /// In a half dtype on the performance device, the mask meets the input in
    /// its own dtype: each row is zeroed or doubled (`1 / keep_prob`, exact),
    /// and the output keeps the input's dtype.
    #[test]
    fn test_drop_path_keeps_a_half_dtype() {
        use crate::{
            burner::dtypes::{
                DTypeUsage,
                dtype_usage,
            },
            support::testing::performance_device,
        };

        let device = performance_device();
        for dtype in [DType::F16, DType::BF16] {
            if !dtype_usage(&device, dtype).contains(DTypeUsage::Arithmetic) {
                continue;
            }
            let x = seeded_tensor::<3>(103, [16, 2, 4], Distribution::Uniform(0.5, 1.0), &device)
                .cast(dtype);
            let got = drop_path(x.clone(), 0.5, true, true);
            assert_eq!(got.dtype(), dtype);
            let rows = |t: Tensor<3>| -> Vec<Vec<f32>> {
                t.cast(DType::F32)
                    .to_data()
                    .try_into_vec::<f32>()
                    .unwrap()
                    .chunks(8)
                    .map(<[f32]>::to_vec)
                    .collect()
            };
            for (got, row) in rows(got).iter().zip(rows(x)) {
                let dropped = got.iter().all(|&v| v == 0.0);
                let kept = got.iter().zip(&row).all(|(&g, &r)| g == 2.0 * r);
                assert!(dropped || kept, "{dtype:?}: {got:?} from {row:?}");
            }
        }
    }
}
