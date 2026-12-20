//! [`DropPath`]: stochastic depth as a module.
//!
//! The tensor operation is
//! [`ops::drop::drop_path`](crate::ops::drop::drop_path); [`DropPath`] holds
//! its settings and decides when it runs.
//!
//! ## Discussion
//!
//! Paper: [Deep Networks with Stochastic Depth][ref:huang2016] (Huang et al.,
//! 2016).
//!
//! Inspired by the python implementation from the timm library:
//! <https://github.com/huggingface/pytorch-image-models/blob/main/timm/layers/drop.py>
//!
//! [ref:huang2016]: https://arxiv.org/abs/1603.09382

use burn::{
    config::Config,
    module::Module,
    prelude::{
        Device,
        Tensor,
    },
};

use crate::{
    burner::module::ModuleInit,
    errors::{
        BunsenResult,
        ResultContext,
    },
    ops::drop::drop_path,
    support::validators,
};

/// Common introspection interface for `DropPath` module.
pub trait DropPathMeta {
    /// Returns the drop probability.
    fn drop_prob(&self) -> f64;

    /// Returns the keep probability, which is `1.0 - drop_prob`.
    fn keep_prob(&self) -> f64 {
        1.0 - self.drop_prob()
    }

    /// Returns whether the output is scaled by `1 / (1 - drop_prob)`.
    fn scale_by_keep(&self) -> bool;
}

/// Configuration for the [`DropPath`] module.
#[derive(Config, Debug)]
pub struct DropPathConfig {
    /// Probability of dropping a path.
    #[config(default = 0.0)]
    pub drop_prob: f64,

    /// Whether to scale the output by `1 / (1 - drop_prob)`.
    #[config(default = true)]
    pub scale_by_keep: bool,
}

impl DropPathMeta for DropPathConfig {
    fn drop_prob(&self) -> f64 {
        self.drop_prob
    }

    fn scale_by_keep(&self) -> bool {
        self.scale_by_keep
    }
}

/// The module; it has no parameters, so `device` is unused.
///
/// # Errors
/// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for a `drop_prob`
/// outside `[0, 1]`.
impl ModuleInit<DropPath> for DropPathConfig {
    fn try_init(
        &self,
        _device: &Device,
    ) -> BunsenResult<DropPath> {
        Ok(DropPath {
            drop_prob: validators::try_probability(self.drop_prob).context("drop_prob")?,
            scale_by_keep: self.scale_by_keep,
        })
    }
}

/// The `DropPath` module.
///
/// Burn Module that implements the `DropPath` (Stochastic Depth)
/// regularization.
///
/// Built by [`DropPathConfig`].
#[derive(Module, Debug)]
pub struct DropPath {
    /// Probability of dropping a path.
    pub drop_prob: f64,

    /// Whether to scale the output by `1 / (1 - drop_prob)`.
    pub scale_by_keep: bool,
}

impl DropPathMeta for DropPath {
    fn drop_prob(&self) -> f64 {
        self.drop_prob
    }

    fn scale_by_keep(&self) -> bool {
        self.scale_by_keep
    }
}

impl DropPath {
    /// Applies `drop_path` pass on the input tensor.
    #[must_use]
    pub fn forward<const D: usize>(
        &self,
        input: Tensor<D>,
    ) -> Tensor<D> {
        let training = input.device().is_autodiff();
        drop_path(input, self.drop_prob, training, self.scale_by_keep)
    }

    /// Applies an inner function under conditional stochastic
    /// residual/depth-skip connection.
    ///
    /// This is used for stochastic depth in the transformer block.
    ///
    /// # Arguments
    ///
    /// * `x` - `[B, D]` input tensor.
    /// * `f` - Function to apply on the input tensor.
    ///
    /// # Returns
    ///
    /// The result of the function application, with a stochastic skip
    /// connection applied.
    #[inline]
    #[must_use]
    pub fn with_skip<const D: usize, F>(
        &self,
        x: Tensor<D>,
        f: F,
    ) -> Tensor<D>
    where
        F: FnOnce(Tensor<D>) -> Tensor<D>,
    {
        x.clone() + self.forward(f(x))
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::Distribution;
    use serial_test::serial;

    use super::*;
    use crate::{
        errors::testing::{
            ErrorMatcher,
            text,
        },
        support::testing::{
            cpu_device,
            seeded_tensor,
        },
    };

    /// A `drop_prob` outside `[0, 1]` is refused, naming the field.
    #[test]
    #[serial]
    fn test_init_refuses_a_bad_probability() {
        let err = DropPathConfig::new()
            .with_drop_prob(1.5)
            .try_init(&cpu_device());
        ErrorMatcher::constraint()
            .display(text::contains("drop_prob"))
            .assert_err(&err);
    }

    /// Drop path is the identity on a device that doesn't train; on one that
    /// does (autodiff), each item is kept whole, scaled by `1 / keep_prob`,
    /// or zeroed whole.
    #[test]
    #[serial]
    fn test_drop_path() {
        let config = DropPathConfig {
            drop_prob: 0.5,
            scale_by_keep: true,
        };
        let shape = [8, 3, 4, 5];
        let items = |t: &Tensor<4>| -> Vec<Vec<f32>> {
            t.to_data_as::<f32>()
                .try_into_vec::<f32>()
                .unwrap()
                .chunks(3 * 4 * 5)
                .map(<[f32]>::to_vec)
                .collect()
        };

        let device = cpu_device();
        let input = seeded_tensor::<4>(101, shape, Distribution::Uniform(0.5, 1.0), &device);
        let output = config.init(&device).forward(input.clone());
        output.to_data().assert_eq(&input.to_data(), true);

        let device = cpu_device().autodiff();
        let input = seeded_tensor::<4>(101, shape, Distribution::Uniform(0.5, 1.0), &device);
        let output = config.init(&device).forward(input.clone());
        for (got, item) in items(&output).iter().zip(items(&input)) {
            let dropped = got.iter().all(|&v| v == 0.0);
            let kept = got
                .iter()
                .zip(&item)
                .all(|(&g, &x)| (g - x / 0.5).abs() < 1e-6);
            assert!(dropped || kept, "{got:?} from {item:?}");
        }
    }

    /// The config and the module report `drop_prob`, `keep_prob` and
    /// `scale_by_keep` alike.
    #[test]
    #[serial]
    fn test_droppath_module() {
        let drop_prob = 0.2;
        let config = DropPathConfig::new().with_drop_prob(drop_prob);

        assert_eq!(config.drop_prob(), 0.2);
        assert_eq!(config.keep_prob(), 1.0 - drop_prob);
        assert!(config.scale_by_keep());

        let module = config.init(&cpu_device());
        assert_eq!(module.drop_prob(), 0.2);
        assert_eq!(module.keep_prob(), 1.0 - drop_prob);
        assert!(module.scale_by_keep());
    }
}
