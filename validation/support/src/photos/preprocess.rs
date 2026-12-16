//! bunsen's own preprocessing of a photo, against the reference's input.

use bunsen::{
    errors::{
        BunsenError,
        BunsenResult,
        WithOkOrPanic,
    },
    kits::images::support::{
        eval::try_eval_input_with_geometry,
        transform::ImageEvalTransformConfig,
    },
    support::{
        images::try_open_image,
        testing::tensor_to_vec_as,
    },
};
use bunsen_test_images::ImageFixture;
use burn::Tensor;

use super::PhotoHeader;

/// How far bunsen's own preprocessing of a photo is from the reference's
/// input of it: `|bunsen - reference|` over every value.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PreprocessGap {
    /// The mean.
    pub mean: f32,
    /// The largest.
    pub max: f32,
}

impl PreprocessGap {
    /// The larger of each.
    pub fn max(
        self,
        other: Self,
    ) -> Self {
        Self {
            mean: self.mean.max(other.mean),
            max: self.max.max(other.max),
        }
    }
}

/// bunsen's own preprocessing of `photo` under `transform`, against the
/// reference's `input` of it (`[1, 3, h, w]`), whose `header` is the
/// fixture's: the photo's size the header's, the input's size the
/// reference's, and the gap between their values.
///
/// # Errors
/// - As [`try_open_image`] and [`try_eval_input_with_geometry`].
/// - [`Mismatch`](bunsen::errors::BunsenErrorCategory::Mismatch) when the
///   photo's size is not the header's, or bunsen's input's size is not the
///   reference's.
pub fn try_preprocess_gap(
    what: &str,
    transform: &ImageEvalTransformConfig,
    photo: &ImageFixture,
    header: &PhotoHeader,
    input: &Tensor<4>,
) -> BunsenResult<PreprocessGap> {
    let image = try_open_image(photo.path())?;
    let (ours, geometry) = try_eval_input_with_geometry(transform, &image, &input.device())?;
    if geometry.source != header.source_hw {
        return Err(BunsenError::mismatch(format!(
            "{what}: the photo is {:?}, the fixture's {:?}",
            geometry.source, header.source_hw
        )));
    }
    if ours.dims()[1..] != input.dims()[2..] {
        return Err(BunsenError::mismatch(format!(
            "{what}: bunsen's input is {:?}, the reference's {:?}",
            ours.dims(),
            input.dims()
        )));
    }
    let (ours, theirs) = (
        tensor_to_vec_as::<f32, _>(&ours),
        tensor_to_vec_as::<f32, _>(input),
    );
    let diffs: Vec<f32> = ours
        .iter()
        .zip(&theirs)
        .map(|(a, b)| (a - b).abs())
        .collect();
    Ok(PreprocessGap {
        mean: diffs.iter().sum::<f32>() / diffs.len() as f32,
        max: diffs.iter().copied().fold(0f32, f32::max),
    })
}

/// [`try_preprocess_gap`], panicking on its errors.
///
/// # Panics
/// As [`try_preprocess_gap`] errs.
#[track_caller]
pub fn preprocess_gap(
    what: &str,
    transform: &ImageEvalTransformConfig,
    photo: &ImageFixture,
    header: &PhotoHeader,
    input: &Tensor<4>,
) -> PreprocessGap {
    try_preprocess_gap(what, transform, photo, header, input).ok_or_panic()
}

#[cfg(test)]
mod tests {
    use bunsen::{
        errors::BunsenErrorCategory,
        support::testing::cpu_device,
    };

    use super::*;
    use crate::photos::PHOTOS;

    /// bunsen's own input against itself has no gap; against a header of
    /// another size, it mismatches.
    #[test]
    fn test_preprocess_gap() {
        let transform = ImageEvalTransformConfig::new();
        let photo = &PHOTOS[0];
        let image = try_open_image(photo.path()).unwrap();
        let (ours, geometry) =
            try_eval_input_with_geometry(&transform, &image, &cpu_device()).unwrap();
        let input = ours.unsqueeze::<4>();
        let mut header = PhotoHeader {
            stem: photo.stem().to_string(),
            source_hw: geometry.source,
            input_hw: geometry.input,
            input_sha256: String::new(),
        };
        let gap = preprocess_gap("self", &transform, photo, &header, &input);
        assert_eq!(gap, PreprocessGap::default());
        header.source_hw = [1, 1];
        let e = try_preprocess_gap("other", &transform, photo, &header, &input).unwrap_err();
        assert_eq!(e.category(), BunsenErrorCategory::Mismatch, "{e}");
    }
}
