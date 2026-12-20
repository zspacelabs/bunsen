//! `MapExpAffine2d`: a map's per-channel affine, exponentiated.

use alloc::format;

use burn::{
    config::Config,
    module::{
        Initializer,
        Module,
        Param,
    },
    prelude::Tensor,
    tensor::Device,
};

use crate::{
    burner::module::ModuleInit,
    errors::{
        BunsenResult,
        ConstraintError,
    },
};

/// [`MapExpAffine2d`] Meta: the map's channels.
///
/// Implemented by [`MapExpAffine2dConfig`] and [`MapExpAffine2d`].
pub trait MapExpAffine2dMeta {
    /// The map's channels: one scale and one shift each.
    fn channels(&self) -> usize;
}

/// [`MapExpAffine2d`] Config: the channels, and an optional clamp of the
/// input.
///
/// Implements [`MapExpAffine2dMeta`].
#[derive(Config, Debug)]
pub struct MapExpAffine2dConfig {
    /// The map's channels: one scale and one shift each.
    pub channels: usize,

    /// The `[low, high]` the input is clamped to before the affine; none
    /// when unset.
    #[config(default = "None")]
    pub clamp: Option<[f64; 2]>,
}

impl MapExpAffine2dMeta for MapExpAffine2dConfig {
    fn channels(&self) -> usize {
        self.channels
    }
}

impl ModuleInit<MapExpAffine2d> for MapExpAffine2dConfig {
    /// Builds the step: scale 1, shift 0 (the plain `exp`).
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for no channels,
    /// or a clamp whose low end is above its high end (or not a number).
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<MapExpAffine2d> {
        const OWNER: &str = "MapExpAffine2dConfig";
        if self.channels == 0 {
            return Err(ConstraintError::zero_or_empty(OWNER, "channels").into());
        }
        if let Some([low, high]) = self.clamp
            && low
                .partial_cmp(&high)
                .is_none_or(core::cmp::Ordering::is_gt)
        {
            return Err(ConstraintError::custom(
                OWNER,
                "clamp",
                format!("[{low}, {high}]: a low end at most the high end"),
            )
            .into());
        }
        Ok(MapExpAffine2d {
            scale: Initializer::Ones.init([self.channels], device),
            shift: Initializer::Zeros.init([self.channels], device),
            clamp: self.clamp,
        })
    }
}

/// `exp(scale · clamp(x) + shift)`, per channel: a log-space regression's
/// output, its calibration the scale and shift.
///
/// Built by [`MapExpAffine2dConfig`].
/// Implements [`MapExpAffine2dMeta`].
///
/// ## Discussion
///
/// YOLO26's depth head reads its log-depth this way, clamped to `[-4, 5]`.
///
/// ## Architecture
#[doc = architecture_doc!("depth_outputs/summary")]
///
/// See [Depth Outputs][mp:depth_outputs] for the rest: relative inverse and
/// metric depth, least-squares scale and shift, this calibrated exponential
/// beside the sigmoid and ReLU tails, the resize back to the source, and a
/// clip's windows.
///
/// [mp:depth_outputs]: https://zspacelabs.ai/bunsen/book/modelopedia/d-depth.html
#[derive(Module, Debug)]
pub struct MapExpAffine2d {
    /// Each channel's scale.
    pub scale: Param<Tensor<1>>,

    /// Each channel's shift.
    pub shift: Param<Tensor<1>>,

    /// The `[low, high]` the input is clamped to; none when unset.
    #[module(skip)]
    pub clamp: Option<[f64; 2]>,
}

impl MapExpAffine2dMeta for MapExpAffine2d {
    fn channels(&self) -> usize {
        self.scale.dims()[0]
    }
}

impl MapExpAffine2d {
    /// Applies the step.
    ///
    /// # Arguments
    ///
    /// - `input`: `[batch, channels, height, width]`.
    ///
    /// # Returns
    ///
    /// `[batch, channels, height, width]`, positive.
    pub fn forward(
        &self,
        input: Tensor<4>,
    ) -> Tensor<4> {
        let channels = self.channels();
        crate::contracts::assert_shape_contract!(
            ["batch", "channels", "height", "width"],
            &input.dims(),
            &[("channels", channels)]
        );
        let x = match self.clamp {
            Some([low, high]) => input.clamp(low, high),
            None => input,
        };
        // The calibration meets the input in the input's dtype: a load may
        // keep it wider than the activations, and a mixed op is refused (or,
        // on some backends, silently wrong).
        let dtype = x.dtype();
        let scale = self.scale.val().cast(dtype).reshape([1, channels, 1, 1]);
        let shift = self.shift.val().cast(dtype).reshape([1, channels, 1, 1]);
        (x * scale + shift).exp()
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use burn::tensor::{
        DType,
        Distribution,
        TensorData,
        Tolerance,
    };
    use serial_test::serial;

    use super::*;
    use crate::{
        errors::testing::ErrorMatcher,
        support::testing::{
            ROUNDING,
            assert_meta,
            assert_tensors_close,
            cpu_device,
            seeded_tensor,
            tensor_to_vec_as,
        },
    };

    /// Each value is `exp(scale_c · clamp(x) + shift_c)`, its channel's.
    #[test]
    #[serial]
    fn test_forward() {
        let device = cpu_device();
        let mut step: MapExpAffine2d = MapExpAffine2dConfig::new(2)
            .with_clamp(Some([-1.0, 0.5]))
            .init(&device);
        step.scale = Param::from_data(TensorData::new(vec![1.0f32, 2.0], [2]), &device);
        step.shift = Param::from_data(TensorData::new(vec![0.0f32, -0.25], [2]), &device);
        let x = seeded_tensor::<4>(3, [2, 2, 3, 4], Distribution::Normal(0.0, 2.0), &device);
        let y = step.forward(x.clone());
        let (x, y) = (
            tensor_to_vec_as::<f32, 4>(&x),
            tensor_to_vec_as::<f32, 4>(&y),
        );
        for (k, (x, y)) in x.iter().zip(&y).enumerate() {
            let channel = (k / 12) % 2;
            let [scale, shift] = [[1.0, 0.0], [2.0, -0.25]][channel];
            let want = (scale * x.clamp(-1.0, 0.5) + shift).exp();
            assert!((y - want).abs() <= 1e-6 * want, "{k}: {y} vs {want}");
        }
    }

    /// An f32 calibration meets an f16 input in f16: no mixed op, the output
    /// f16 and within f16's rounding of the f32 result.
    #[test]
    #[serial]
    fn test_f32_calibration_with_half_input() {
        let device = cpu_device();
        let mut step: MapExpAffine2d = MapExpAffine2dConfig::new(2).init(&device);
        step.scale = Param::from_data(TensorData::new(vec![1.0f32, 0.5], [2]), &device);
        step.shift = Param::from_data(TensorData::new(vec![0.25f32, -0.5], [2]), &device);
        let x = seeded_tensor::<4>(5, [1, 2, 3, 3], Distribution::Normal(0.0, 1.0), &device);
        let reference = step.forward(x.clone());
        let half = step.forward(x.cast(DType::F16));
        assert_eq!(half.dtype(), DType::F16);
        // f16 keeps 11 bits of significand: an input rounded by up to `5e-4`
        // relative moves `exp` of it by up to `5e-4 · |x|` relative.
        assert_tensors_close(&half, &reference, Tolerance::rel_abs(5e-3, 1e-3));
    }

    /// Unclamped and freshly built, it is the plain `exp`; the config and
    /// the step answer the meta alike.
    #[test]
    #[serial]
    fn test_identity_calibration() {
        let device = cpu_device();
        let config = MapExpAffine2dConfig::new(3);
        let step: MapExpAffine2d = config.init(&device);
        assert_meta!([config, step] => { channels: 3 });
        let x = seeded_tensor::<4>(4, [1, 3, 2, 2], Distribution::Default, &device);
        assert_tensors_close(&step.forward(x.clone()), &x.exp(), ROUNDING);
    }

    /// No channels, and a reversed clamp, are `Constraint`.
    #[test]
    fn test_illegal() {
        let device = cpu_device();
        ErrorMatcher::constraint()
            .constraint_on("MapExpAffine2dConfig", "channels")
            .assert_err(&ModuleInit::<MapExpAffine2d>::try_init(
                &MapExpAffine2dConfig::new(0),
                &device,
            ));
        ErrorMatcher::constraint()
            .constraint_on("MapExpAffine2dConfig", "clamp")
            .assert_err(&ModuleInit::<MapExpAffine2d>::try_init(
                &MapExpAffine2dConfig::new(1).with_clamp(Some([1.0, -1.0])),
                &device,
            ));
    }
}
