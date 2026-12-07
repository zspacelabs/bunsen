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
        images::drop::drop_block::DropBlock2d,
        maps::{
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
    /// [`Illegal`](crate::errors::BunsenErrorKind::Illegal), with a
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
        self.inner.map_forward(input, |x| self.drop.forward(x))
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
