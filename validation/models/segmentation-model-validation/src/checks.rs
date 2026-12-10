//! The checks every segmentation test shares: a photo's logits and class
//! map against its fixture, the card against the release file's facts, and
//! the tolerances.

use bunsen::{
    blocks::images::models::dense_prediction::DensePredictionModel,
    kits::images::{
        segmentation::driver::try_segment,
        support::{
            card::ImageModelCard,
            dense::ImageDensePredictor,
        },
    },
    support::testing::TestBackend,
};
use burn::{
    Tensor,
    tensor::{
        DType,
        Device,
        TensorData,
    },
};

use crate::{
    PhotoFixture,
    RowFixture,
    input_key,
    inputs_path,
    read_inputs,
    weights_cache,
};

/// How far a value may be from the reference's float64 one:
/// `|bunsen - reference| <= absolute + relative * |reference|`.
#[derive(Debug, Clone, Copy)]
pub struct Tolerance {
    /// The relative part.
    pub relative: f32,
    /// The absolute part.
    pub absolute: f32,
}

impl Tolerance {
    /// Whether `actual` is within the tolerance of `expected`. A NaN never is.
    pub fn holds(
        &self,
        actual: f32,
        expected: f32,
    ) -> bool {
        (actual - expected).abs() <= self.absolute + self.relative * expected.abs()
    }
}

/// The tolerances of one precision.
#[derive(Debug, Clone, Copy)]
pub struct Tolerances {
    /// A class's logit mean or mean absolute value over the map.
    pub logit_mean: Tolerance,
    /// The largest share of a class map's pixels, off the reference's near
    /// ties, whose class is not the reference's.
    pub class_map: f64,
}

/// float32, on wgpu (and every backend but CUDA).
///
/// Measured on the rows (2026-12-09, card 1): at most 9.5e-6 on a class's
/// logit mean (`yolo26x-sem`); every class map pixel off the near ties the
/// reference's. The logit bound is about five times the largest.
pub const F32: Tolerances = Tolerances {
    logit_mean: Tolerance {
        relative: 0.0,
        absolute: 5e-5,
    },
    class_map: 0.0,
};

/// float32 on CUDA, whose TF32 matmuls round to a 10-bit mantissa: the rows'
/// attention runs through them.
///
/// Measured on the rows (2026-12-09, card 1): at most 3.9e-4 on a class's
/// logit mean (`yolo26l-sem`); every class map pixel off the near ties the
/// reference's. The logit bound is about four times the largest; the class
/// map's allows a few pixels of a map.
pub const CUDA_F32: Tolerances = Tolerances {
    logit_mean: Tolerance {
        relative: 0.0,
        absolute: 1.5e-3,
    },
    class_map: 1e-5,
};

/// The float32 tolerances of `device`'s backend: [`CUDA_F32`] on CUDA,
/// [`F32`] elsewhere.
pub fn f32_tolerances(device: &Device) -> Tolerances {
    match TestBackend::of(device) {
        TestBackend::Cuda => CUDA_F32,
        _ => F32,
    }
}

/// How far bunsen's own preprocessing may be from the reference's input:
/// the mean over every value, and the largest, in `[0, 1]` units. The two
/// decode the JPEG with different libraries (`image` and `OpenCV`'s `libjpeg`)
/// and resize in different arithmetic (float and `OpenCV`'s fixed point).
///
/// Measured on the photos at 1024 (2026-12-09): 1.4e-3 on average on the
/// worst photo, 0.0157 (4 levels of 255) at most; every input the
/// reference's size. The bounds are about three times the mean and six
/// levels.
pub const PREPROCESS: (f32, f32) = (5e-3, 0.025);

/// A tensor's values as `f32`s.
pub fn host<const D: usize>(x: Tensor<D>) -> Vec<f32> {
    x.cast(DType::F32)
        .into_data()
        .convert::<f32>()
        .try_into_vec::<f32>()
        .unwrap()
}

/// The worst `|a - e|` of `actual` against `expected`, and how many are out
/// of `tolerance`.
pub fn compare(
    actual: &[f32],
    expected: &[f32],
    tolerance: Tolerance,
) -> (f32, usize) {
    assert_eq!(actual.len(), expected.len(), "lengths");
    let mut worst = 0f32;
    let mut misses = 0;
    for (a, e) in actual.iter().zip(expected) {
        let d = (a - e).abs();
        worst = worst.max(if d.is_nan() { f32::INFINITY } else { d });
        misses += usize::from(!tolerance.holds(*a, *e));
    }
    (worst, misses)
}

/// The worst differences of one photo's checks.
#[derive(Debug, Clone, Copy, Default)]
pub struct Worst {
    /// A class's logit mean or mean absolute value.
    pub logit_mean: f32,
    /// The share of the class map's pixels, off the near ties, not the
    /// reference's class.
    pub class_map: f64,
}

impl Worst {
    /// The larger of each.
    pub fn max(
        self,
        other: Self,
    ) -> Self {
        Self {
            logit_mean: self.logit_mean.max(other.logit_mean),
            class_map: self.class_map.max(other.class_map),
        }
    }
}

/// The share of `ours`' pixels, off `near_ties`, whose class is not
/// `theirs`'.
pub fn class_map_disagreement(
    ours: &[u32],
    theirs: &[u8],
    near_ties: &[usize],
) -> f64 {
    assert_eq!(ours.len(), theirs.len(), "map sizes");
    let mut tie = vec![false; ours.len()];
    for &i in near_ties {
        tie[i] = true;
    }
    let (mut counted, mut differ) = (0usize, 0usize);
    for ((&a, &b), &tie) in ours.iter().zip(theirs).zip(&tie) {
        if !tie {
            counted += 1;
            differ += usize::from(a != u32::from(b));
        }
    }
    differ as f64 / counted.max(1) as f64
}

/// One photo, on the reference's input: the class logits' statistics, and
/// the class map through the driver, against the fixture.
///
/// # Panics
/// When a check is out of `tol`.
pub fn check_photo(
    what: &str,
    model: &dyn ImageDensePredictor,
    card: &ImageModelCard,
    photo: &PhotoFixture,
    input: Tensor<4>,
    tol: &Tolerances,
) -> Worst {
    let segmentation = card.segmentation.as_ref().expect("a segmentation card");
    let mut dense = model.forward_dense(input.clone());
    let [logits]: [Tensor<4>; 1] = dense
        .take(&segmentation.class_set)
        .expect("the class logits")
        .maps
        .try_into()
        .expect("one class-logit map");
    let [_, _, h, w] = logits.dims();
    assert_eq!([h, w], photo.logits_hw, "{what}: the logit map's size");
    let logits = logits.cast(DType::F32).flatten::<3>(2, 3);
    let (w1, m1) = compare(
        &host(logits.clone().mean_dim(2)),
        &photo.logit_mean,
        tol.logit_mean,
    );
    let (w2, m2) = compare(
        &host(logits.abs().mean_dim(2)),
        &photo.logit_mean_abs,
        tol.logit_mean,
    );
    assert_eq!(
        m1 + m2,
        0,
        "{what}: logit means out (max {:.3e})",
        w1.max(w2)
    );

    let geometry = card
        .transform
        .try_geometry(photo.source_hw)
        .expect("the photo's geometry");
    assert_eq!(geometry.input, photo.input_hw, "{what}: the input's size");
    let [map] = try_segment(model, card, input, &[geometry])
        .expect("segment")
        .try_into()
        .expect("one map");
    assert_eq!(map.size, photo.source_hw, "{what}: the map's size");
    let disagreement = class_map_disagreement(&map.indices, &photo.class_map, &photo.near_ties);
    assert!(
        disagreement <= tol.class_map,
        "{what}: {disagreement:.3e} of the class map off the near ties is not the reference's"
    );
    println!(
        "{what}: logit means {:.2e}; class map {disagreement:.2e} off {} near ties",
        w1.max(w2),
        photo.near_ties.len()
    );
    Worst {
        logit_mean: w1.max(w2),
        class_map: disagreement,
    }
}

/// The card's facts against the release file's, as the fixture records them.
pub fn check_card(
    row: &str,
    model: &DensePredictionModel,
    card: &ImageModelCard,
    fixture: &RowFixture,
) {
    let labels = card.labels.as_ref().expect("labels");
    let names: Vec<&str> = (0..labels.len()).map(|i| labels.name(i)).collect();
    assert_eq!(names, fixture.names, "{row}: the class names");
    let segmentation = card.segmentation.as_ref().expect("a segmentation card");
    assert_eq!(
        model
            .dense_set_strides(&segmentation.class_set)
            .expect("the class set's strides"),
        vec![[8, 8]],
        "{row}: the logits' stride"
    );
    assert_eq!(
        card.transform.size, [fixture.predictor.imgsz; 2],
        "{row}: the predictor's size"
    );
    assert!(
        fixture.predictor.rect,
        "{row}: the predictor pads to a stride multiple"
    );
    assert_eq!(
        input_key(&card.transform),
        fixture.input_key,
        "{row}: the card's transform is the fixture's"
    );
}

/// The reference's input of each photo on `device`, checked against the
/// fixture's digests.
pub fn photo_inputs(
    row: &str,
    fixture: &RowFixture,
    device: &Device,
) -> Vec<Tensor<4>> {
    let cache = weights_cache();
    read_inputs(&inputs_path(&cache, &fixture.input_key))
        .into_iter()
        .zip(&fixture.photos)
        .map(|((values, shape, sha), photo)| {
            assert_eq!(
                sha, photo.input_sha256,
                "{row} {}: the local input is the fixture's",
                photo.stem
            );
            assert_eq!([shape[2], shape[3]], photo.input_hw, "{row} {}", photo.stem);
            Tensor::<4>::from_data(TensorData::new(values, shape), device)
        })
        .collect()
}
