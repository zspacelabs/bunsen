//! Per-channel normalisation, as torchvision's `Normalize`.

use alloc::{
    format,
    string::ToString,
};

use burn::{
    Tensor,
    tensor::TensorData,
};

use crate::errors::{
    BunsenResult,
    ConstraintError,
    Rule,
};

/// Normalises each channel of each image: `(x - mean[c]) / std[c]`, as
/// torchvision's `Normalize` computes it (a subtraction, then a division, in
/// the images' dtype).
///
/// See the [errors convention](crate::errors#convention-try_x-and-x);
/// [`normalize`] is the panicking twin.
///
/// # Arguments
/// - `images`: a `[batch, channels, height, width]` batch.
/// - `mean`, `std`: one value per channel.
///
/// # Returns
/// The `[batch, channels, height, width]` normalised batch.
///
/// # Errors
/// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) when `mean` or `std`
/// does not hold one value per channel, or a `std` value is not a positive
/// finite number.
pub fn try_normalize(
    images: Tensor<4>,
    mean: &[f32],
    std: &[f32],
) -> BunsenResult<Tensor<4>> {
    let [_batch, channels, _height, _width] = crate::contracts::unpack_shape_contract!(
        ["batch", "channels", "height", "width"],
        &images,
        &["batch", "channels", "height", "width"],
    );
    for (field, len) in [("mean", mean.len()), ("std", std.len())] {
        if len != channels {
            return Err(ConstraintError::new(
                "try_normalize",
                field,
                Rule::Relation {
                    lhs: (format!("{field}.len()"), len.to_string()),
                    op: "==",
                    rhs: ("the images' channels".into(), channels.to_string()),
                },
            )
            .into());
        }
    }
    if let Some(s) = std.iter().find(|s| !(s.is_finite() && **s > 0.0)) {
        return Err(ConstraintError::out_of_range("try_normalize", "std", s, "> 0, finite").into());
    }
    let (device, dtype) = (images.device(), images.dtype());
    let per_channel = |values: &[f32]| {
        Tensor::<1>::from_data(TensorData::new(values.to_vec(), [channels]), &device)
            .cast(dtype)
            .reshape([1, channels, 1, 1])
    };
    Ok((images - per_channel(mean)) / per_channel(std))
}

/// Normalises each channel of each image: `(x - mean[c]) / std[c]`.
///
/// The panicking twin of [`try_normalize`].
///
/// # Panics
/// With [`try_normalize`]'s error report.
pub fn normalize(
    images: Tensor<4>,
    mean: &[f32],
    std: &[f32],
) -> Tensor<4> {
    try_normalize(images, mean, std).unwrap_or_else(|e| panic!("{e:#}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        errors::testing::ErrorMatcher,
        support::testing::cpu_device,
    };

    /// Each channel by its own mean and std, bit for bit as the two f32
    /// operations give it.
    #[test]
    fn test_normalize_is_per_channel() {
        let device = cpu_device();
        let pixels = [[0.25f32, 1.0], [0.5, 0.0]];
        let images = Tensor::<3>::from_floats([pixels], &device).reshape([1, 2, 1, 2]);
        let (mean, std) = ([0.485f32, 0.456], [0.229f32, 0.224]);
        let out = normalize(images, &mean, &std);
        let want: Vec<f32> = (0..2)
            .flat_map(|c| pixels[c].map(|x| (x - mean[c]) / std[c]))
            .collect();
        out.to_data()
            .assert_eq(&TensorData::new(want, [1, 2, 1, 2]), true);
    }

    /// `try_normalize` refuses a mean whose length is not the channel count,
    /// naming `mean`.
    #[test]
    fn test_try_normalize_rejects_a_mismatched_mean() {
        let device = cpu_device();
        let images = Tensor::<4>::zeros([1, 3, 2, 2], &device);
        ErrorMatcher::constraint()
            .constraint_on("try_normalize", "mean")
            .assert_err(&try_normalize(images, &[0.5], &[0.5; 3]));
    }

    /// `try_normalize` refuses a zero std, naming `std`.
    #[test]
    fn test_try_normalize_rejects_a_zero_std() {
        let device = cpu_device();
        let images = Tensor::<4>::zeros([1, 1, 2, 2], &device);
        ErrorMatcher::constraint()
            .constraint_on("try_normalize", "std")
            .assert_err(&try_normalize(images, &[0.5], &[0.0]));
    }
}
