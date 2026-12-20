//! `MapScale2d`: a feature map times a fixed scale.

use alloc::format;

use burn::{
    config::Config,
    module::Module,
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

/// [`MapScale2d`] Meta: the scale.
///
/// Implemented by [`MapScale2dConfig`] and [`MapScale2d`].
pub trait MapScale2dMeta {
    /// The constant every value is multiplied by.
    fn scale(&self) -> f64;
}

/// [`MapScale2d`] Config: the scale.
///
/// Implements [`MapScale2dMeta`].
#[derive(Config, Debug)]
pub struct MapScale2dConfig {
    /// The constant every value is multiplied by: finite.
    pub scale: f64,
}

impl MapScale2dMeta for MapScale2dConfig {
    fn scale(&self) -> f64 {
        self.scale
    }
}

impl ModuleInit<MapScale2d> for MapScale2dConfig {
    /// Builds the step (it has no parameters).
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for a
    /// scale that is not finite.
    fn try_init(
        &self,
        _device: &Device,
    ) -> BunsenResult<MapScale2d> {
        if !self.scale.is_finite() {
            return Err(ConstraintError::custom(
                "MapScale2dConfig",
                "scale",
                format!("{}: a finite scale", self.scale),
            )
            .into());
        }
        Ok(MapScale2d { scale: self.scale })
    }
}

/// A feature map times a fixed scale: every value, every channel, by the
/// same constant. It has no parameters; the scale is configuration.
///
/// Built by [`MapScale2dConfig`].
/// Implements [`MapScale2dMeta`].
///
/// ## Discussion
///
/// A bounded regression's output range: a sigmoid's `(0, 1)` times the
/// largest value, as a metric depth head reads its depth in metres.
///
/// ## Architecture
#[doc = architecture_doc!("depth_outputs/summary")]
///
/// See [Depth Outputs][mp:depth_outputs] for the rest: relative inverse and
/// metric depth, least-squares scale and shift, the bounded metric head (a
/// sigmoid, then this scale) beside the exponential and ReLU tails, the
/// resize back to the source, and a clip's windows.
///
/// [mp:depth_outputs]: https://zspacelabs.ai/bunsen/book/modelopedia/d-depth.html
#[derive(Module, Debug)]
pub struct MapScale2d {
    /// The constant every value is multiplied by.
    #[module(skip)]
    pub scale: f64,
}

impl MapScale2dMeta for MapScale2d {
    fn scale(&self) -> f64 {
        self.scale
    }
}

impl MapScale2d {
    /// Applies the step.
    ///
    /// # Arguments
    ///
    /// - `input`: `[batch, channels, height, width]`.
    ///
    /// # Returns
    ///
    /// `[batch, channels, height, width]`, each value times the scale, in the
    /// input's dtype.
    pub fn forward(
        &self,
        input: Tensor<4>,
    ) -> Tensor<4> {
        input.mul_scalar(self.scale)
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::{
        DType,
        Distribution,
    };
    use serial_test::serial;

    use super::*;
    use crate::{
        errors::testing::ErrorMatcher,
        support::testing::{
            assert_meta,
            cpu_device,
            seeded_tensor,
            tensor_to_vec_as,
        },
    };

    /// Each value is the input's times the scale, in the input's dtype; the
    /// config and the step answer the meta alike.
    #[test]
    #[serial]
    fn test_forward() {
        let device = cpu_device();
        let config = MapScale2dConfig::new(20.0);
        let step: MapScale2d = config.init(&device);
        assert_meta!([config, step] => { scale: 20.0 });
        let x = seeded_tensor::<4>(3, [2, 3, 4, 5], Distribution::Default, &device);
        let y = step.forward(x.clone());
        assert_eq!(y.dims(), [2, 3, 4, 5]);
        for (x, y) in tensor_to_vec_as::<f32, 4>(&x)
            .iter()
            .zip(tensor_to_vec_as::<f32, 4>(&y))
        {
            assert_eq!(y, x * 20.0);
        }
        let half = step.forward(x.cast(DType::F16));
        assert_eq!(half.dtype(), DType::F16);
    }

    /// A scale that is not finite is `Constraint`.
    #[test]
    fn test_illegal() {
        let device = cpu_device();
        for scale in [f64::NAN, f64::INFINITY] {
            ErrorMatcher::constraint()
                .constraint_on("MapScale2dConfig", "scale")
                .assert_err(&ModuleInit::<MapScale2d>::try_init(
                    &MapScale2dConfig::new(scale),
                    &device,
                ));
        }
    }
}
