//! `MapDrop2d`: a drop block at a step's regularizer site.

use alloc::vec;

use burn::{
    config::Config,
    module::Module,
    prelude::Tensor,
    tensor::Device,
};

use crate::{
    blocks::{
        images::{
            attention::FrameSelfAttention,
            drop::drop_block::DropBlock2d,
        },
        maps::{
            FrameAttentionRun,
            MapSeq2d,
            MapSeq2dConfig,
            MapSeq2dMeta,
            MapStep2dConfig,
        },
    },
    burner::module::ModuleInit,
    errors::{
        BunsenResult,
        ConstraintError,
        ResultContext,
    },
    ops::drop::DropBlockOptions,
};

/// A drop block that is off: a drop probability of 0.
fn off() -> DropBlockOptions {
    DropBlockOptions::default().with_drop_prob(0.0)
}

/// [`MapDrop2d`] Config: the steps it wraps, and the drop block's options.
///
/// Its channels and geometry are its steps'.
#[derive(Config, Debug)]
pub struct MapDrop2dConfig {
    /// The wrapped steps; the drop block applies at the last one's
    /// regularizer site ([`MapStep2d::map_forward`](super::MapStep2d::map_forward)).
    pub inner: MapSeq2dConfig,

    /// The drop block's options; a drop probability of 0 (the default) is off.
    #[config(default = "off()")]
    pub options: DropBlockOptions,
}

impl MapDrop2dConfig {
    /// A drop block at `step`'s regularizer site, off until its options are
    /// set.
    pub fn around(step: MapStep2dConfig) -> Self {
        Self::new(MapSeq2dConfig::new(vec![step]))
    }

    /// Checks the wrapped steps: a valid sequence whose last step is not
    /// itself a drop.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause.
    pub fn try_validate(&self) -> BunsenResult<()> {
        self.inner.try_validate().context("inner")?;
        if let Some(MapStep2dConfig::Drop(_)) = self.inner.steps.last() {
            return Err(ConstraintError::custom(
                "MapDrop2dConfig",
                "inner",
                "a drop around a drop: its regularizer site is the inner drop's",
            )
            .into());
        }
        Ok(())
    }
}

impl ModuleInit<MapDrop2d> for MapDrop2dConfig {
    /// Builds the steps and the drop block.
    ///
    /// # Errors
    ///
    /// As [`try_validate`](MapDrop2dConfig::try_validate), and as the steps'
    /// `try_init`.
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<MapDrop2d> {
        self.try_validate()?;
        Ok(MapDrop2d {
            inner: self.inner.try_init(device)?,
            drop: DropBlock2d {
                options: self.options.clone(),
            },
        })
    }
}

/// A drop block at a step's regularizer site: the wrapped steps run in
/// order, and the drop block applies where the last one puts a regularizer
/// ([`MapStep2d::map_forward`](super::MapStep2d::map_forward)): between a
/// conv block's norm and its
/// activation (split attention's conv's too), else on the step's output.
/// Training only; the identity at a drop probability of 0.
///
/// Built by [`MapDrop2dConfig`]; its channels and geometry are its steps'.
///
/// ## Discussion
///
/// timm's residual units drop blocks after their spatial mixer's norm: a
/// conv net's unit wraps its mixer in one, and its drop-block setters find
/// it there.
#[derive(Module, Debug)]
pub struct MapDrop2d {
    /// The wrapped steps.
    pub inner: MapSeq2d,

    /// The drop block.
    pub drop: DropBlock2d,
}

impl MapDrop2d {
    /// Applies the steps, the drop block at the last one's regularizer site.
    ///
    /// # Arguments
    ///
    /// - `input`: `[batch, channels, height, width]`.
    ///
    /// # Returns
    ///
    /// The steps' output, as [`MapSeq2d::forward`]'s.
    pub fn forward(
        &self,
        input: Tensor<4>,
    ) -> Tensor<4> {
        self.forward_with_frame_attention(input, &mut FrameSelfAttention::forward)
    }

    /// Applies the steps and the drop block, each frame attention in the
    /// steps run by `attend` ([`MapSeq2d::map_forward_with_frame_attention`]).
    ///
    /// # Arguments
    ///
    /// - `input`: `[batch, channels, height, width]`.
    /// - `attend`: runs each frame attention on its input.
    ///
    /// # Returns
    ///
    /// As [`Self::forward`].
    pub fn forward_with_frame_attention(
        &self,
        input: Tensor<4>,
        attend: &mut FrameAttentionRun<'_>,
    ) -> Tensor<4> {
        self.inner
            .map_forward_with_frame_attention(input, |x| self.drop.forward(x), attend)
    }

    /// The drop with `options` in place of its own.
    pub fn with_options(
        self,
        options: &DropBlockOptions,
    ) -> Self {
        Self {
            drop: DropBlock2d {
                options: options.clone(),
            },
            ..self
        }
    }
}

#[cfg(test)]
mod tests {
    use burn::{
        nn::{
            BatchNormConfig,
            PaddingConfig2d,
            conv::Conv2dConfig,
        },
        tensor::Distribution,
    };
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::{
            activation::BunsenActivationConfig,
            conv::ConvBlock2dConfig,
            maps::{
                MapResidual2dConfig,
                MapStep2d,
            },
        },
        ops::drop::drop_block_2d,
        support::testing::{
            guarded_performance_device,
            seeded_tensor,
        },
    };

    /// A `3x3` conv block on 4 channels, a batch norm and a sigmoid: a site
    /// between them that a drop moves to `sigmoid(0) = 0.5`, not 0.
    fn conv() -> MapStep2dConfig {
        MapStep2dConfig::Conv(
            ConvBlock2dConfig::new(
                Conv2dConfig::new([4, 4], [3, 3])
                    .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                    .with_bias(false),
            )
            .with_norm(Some(BatchNormConfig::new(0).into()))
            .with_act(Some(BunsenActivationConfig::Sigmoid))
            .match_norm_features(),
        )
    }

    /// Options that drop: 3x3 blocks at a drop probability of 0.5.
    fn dropping() -> DropBlockOptions {
        DropBlockOptions::default()
            .with_drop_prob(0.5)
            .with_block_size(3)
    }

    /// In training, the drop block lands between the conv block's norm and
    /// its activation: under the same seed, the drop's output is
    /// `act(drop_block(norm(conv(x))))`, composed here from the block's parts,
    /// and differs from the block's own output.
    #[test]
    #[serial]
    fn test_drops_at_the_conv_blocks_regularizer_site() {
        let (device, _memory) = guarded_performance_device();
        let device = device.autodiff();
        let drop: MapDrop2d = MapDrop2dConfig::around(conv())
            .with_options(dropping())
            .init(&device);
        let x = seeded_tensor::<4>(41, [2, 4, 16, 16], Distribution::Default, &device);

        device.seed(7);
        let got = drop.forward(x.clone());

        let MapStep2d::Conv(block) = &drop.inner.steps[0] else {
            panic!("a conv block");
        };
        let plain = block.forward(x.clone());
        device.seed(7);
        let z = block.variant.forward(&block.conv, x);
        let z = block.norm.as_ref().expect("a norm").forward(z);
        let z = drop_block_2d(z, &dropping());
        let expected = block.act.as_ref().expect("an activation").forward(z);

        let max_diff =
            |a: &Tensor<4>, b: &Tensor<4>| (a.clone() - b.clone()).abs().max().into_scalar::<f32>();
        assert!(
            max_diff(&got, &expected) < 1e-5,
            "the drop is not at the site: {}",
            max_diff(&got, &expected)
        );
        assert!(
            max_diff(&got, &plain) > 0.1,
            "nothing dropped: the check is vacuous"
        );
    }

    /// Outside training the drop is the identity: its output is its block's.
    #[test]
    #[serial]
    fn test_is_inert_outside_training() {
        let (device, _memory) = guarded_performance_device();
        let drop: MapDrop2d = MapDrop2dConfig::around(conv())
            .with_options(dropping())
            .init(&device);
        let x = seeded_tensor::<4>(42, [2, 4, 16, 16], Distribution::Default, &device);
        let MapStep2d::Conv(block) = &drop.inner.steps[0] else {
            panic!("a conv block");
        };
        drop.forward(x.clone())
            .to_data()
            .assert_eq(&block.forward(x).to_data(), true);
    }

    /// `with_drop_block` reaches every drop, nested ones included: a drop
    /// around a residual whose path holds a drop. `drops` and `residuals`
    /// find them in forward order.
    #[test]
    #[serial]
    fn test_setters_reach_nested_drops() {
        let (device, _memory) = guarded_performance_device();
        let inner = MapStep2dConfig::Drop(MapDrop2dConfig::around(conv()));
        let residual =
            MapStep2dConfig::Residual(MapResidual2dConfig::new(MapSeq2dConfig::new(vec![inner])));
        let outer: MapSeq2d = MapSeq2dConfig::new(vec![MapStep2dConfig::Drop(
            MapDrop2dConfig::around(residual),
        )])
        .init(&device);
        assert_eq!(outer.drops().len(), 2);
        assert_eq!(outer.residuals().len(), 1);

        let set = outer.with_drop_block(&dropping());
        let probs: Vec<f64> = set
            .drops()
            .iter()
            .map(|d| d.drop.options.drop_prob)
            .collect();
        assert_eq!(probs, [0.5, 0.5]);

        let mut seen = 0;
        let mapped = set.map_residuals(&mut |r| {
            seen += 1;
            r.with_drop_path_prob(0.25)
        });
        assert_eq!(seen, 1);
        let rates: Vec<f64> = mapped
            .residuals()
            .iter()
            .map(|r| r.drop_path.as_ref().map_or(0.0, |d| d.drop_prob))
            .collect();
        assert_eq!(rates, [0.25]);
    }
}
