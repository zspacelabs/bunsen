//! [`DropBlock2d`]: `DropBlock` as a module.
//!
//! The tensor operation is [`drop_block_2d`], configured by a
//! [`DropBlockOptions`]; [`DropBlock2d`] holds the options and decides when
//! it runs.
//!
//! ## Discussion
//!
//! Based upon [DropBlock (Ghiasi et al., 2018)][ref:ghiasi2018];
//! inspired also by the `python-image-models` implementation.
//!
//! [ref:ghiasi2018]: https://arxiv.org/abs/1810.12890

use burn::{
    config::Config,
    module::Module,
    prelude::{
        Device,
        Tensor,
    },
};

#[doc(inline)]
pub use crate::ops::drop::DropBlockOptions;
use crate::{
    burner::module::ModuleInit,
    errors::BunsenResult,
    ops::drop::drop_block_2d,
};

/// Config for [`DropBlock2d`].
#[derive(Config, Debug)]
pub struct DropBlock2dConfig {
    /// The options for the drop block algorithm.
    #[config(default = "DropBlockOptions::default()")]
    pub options: DropBlockOptions,
}

impl From<DropBlockOptions> for DropBlock2dConfig {
    fn from(options: DropBlockOptions) -> Self {
        Self { options }
    }
}

/// The module; it has no parameters, so `device` is unused.
impl ModuleInit<DropBlock2d> for DropBlock2dConfig {
    fn try_init(
        &self,
        _device: &Device,
    ) -> BunsenResult<DropBlock2d> {
        Ok(DropBlock2d {
            options: self.options.clone(),
        })
    }
}

/// `DropBlock2d`
///
/// A module that applies drop block (when training).
///
/// Built by [`DropBlock2dConfig`].
///
/// ## Discussion
///
/// Based upon [DropBlock (Ghiasi et al., 2018)][ref:ghiasi2018];
/// inspired also by the `python-image-models` implementation.
///
/// [ref:ghiasi2018]: https://arxiv.org/abs/1810.12890
#[derive(Module, Debug)]
pub struct DropBlock2d {
    /// The options for the drop block algorithm.
    #[module(skip)]
    pub options: DropBlockOptions,
}

impl DropBlock2d {
    /// When training, applies `drop_block_2d` to the tensor;
    /// otherwise, or at a drop probability of 0, is a no-op pass-through.
    ///
    /// # Arguments
    ///
    /// - `tensor` - the input.
    ///
    /// # Returns
    ///
    /// A tensor of the same shape, type, and device.
    pub fn forward(
        &self,
        tensor: Tensor<4>,
    ) -> Tensor<4> {
        if tensor.device().is_autodiff() && self.options.drop_prob != 0.0 {
            drop_block_2d(tensor.clone(), &self.options)
        } else {
            tensor
        }
    }
}

#[cfg(test)]
mod tests {
    use serial_test::serial;

    use super::*;
    use crate::support::testing::{
        assert_scalar_close,
        cpu_device,
    };

    /// The expected drop ratio of a `drop_prob = 0.1`, `[2, 3]`-kernel drop
    /// block over `[_, 3, 100, 100]` ones (whole blocks only, batchwise noise),
    /// and a band about it. Computed with numpy, not measured here: gamma is
    /// `0.1 * 100 * 100 / 6 / (99 * 98)`, about 0.01718; a pixel drops with
    /// probability `1 - (1 - gamma)^c`, `c` the whole blocks over it (6 inside,
    /// fewer at the edges), which averages 0.09587. A simulation of the
    /// sampling gives a standard deviation of 0.0041, so the band is 6 of them:
    /// a run that drops nothing fails.
    const DROP_RATIO_P01_K2X3: (f64, f64) = (0.09587, 0.025);

    /// Outside training, a drop block is the identity.
    #[test]
    #[serial]
    fn test_module_inference() {
        let device = cpu_device();

        let config = DropBlock2dConfig::new();

        let module = config.init(&device);

        let batch_size = 2;
        let channels = 3;
        let height = 100;
        let width = height;
        let shape = [batch_size, channels, height, width];

        let tensor: Tensor<4> = Tensor::ones(shape, &device);

        assert_eq!(tensor.device().is_autodiff(), false);
        let result = module.forward(tensor.clone());

        // Not under training; so a no-op.
        result.to_data().assert_eq(&tensor.to_data(), false);
    }

    /// Under training, a `drop_prob = 0.1`, `[2, 3]`-kernel drop block drops
    /// the expected share of ones (`DROP_RATIO_P01_K2X3`) and rescales the kept
    /// values so the mean stays one.
    #[test]
    #[serial]
    fn test_module_training() {
        let device = cpu_device().autodiff();

        let drop_prob = 0.1;

        let config = DropBlock2dConfig::new().with_options(
            DropBlockOptions::default()
                .with_drop_prob(drop_prob)
                .with_kernel([2, 3]),
        );

        let module = config.init(&device);

        let batch_size = 2;
        let channels = 3;
        let height = 100;
        let width = height;
        let shape = [batch_size, channels, height, width];

        let tensor: Tensor<4> = Tensor::ones(shape, &device);

        assert_eq!(tensor.device().is_autodiff(), true);
        let drop = module.forward(tensor.clone());

        // Count all 1.0; which are the non-dropped values.
        let numel = drop.shape().num_elements();

        // They've all been rescaled upwards.
        let keep_count = drop
            .clone()
            .greater_elem(1.0)
            .int()
            .sum()
            .into_scalar::<i64>() as usize;
        let drop_count = numel - keep_count;
        let drop_ratio = drop_count as f64 / numel as f64;
        let (expected, band) = DROP_RATIO_P01_K2X3;
        assert!(
            (drop_ratio - expected).abs() < band,
            "drop ratio {drop_ratio}, expected {expected} +- {band} (drop_prob {drop_prob})"
        );

        let total = drop.sum().into_scalar::<f64>();
        let norm = total / numel as f64;
        assert_scalar_close(norm, 1.0, 0.01);
    }
}
