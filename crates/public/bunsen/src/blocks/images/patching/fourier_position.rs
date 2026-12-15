//! # Fourier position encoding
//!
//! [`FourierPositionEncoding`] is a position embedding of a patch grid that
//! is computed, not looked up: each cell's sine and cosine features of its
//! row and column ([`fourier_grid_features`]), projected to the token width
//! by a learnt `1x1` conv. Only the projection is learnt.
//!
//! ## Discussion
//!
//! This is `XCiT`'s `PositionalEncodingFourier`, its projection timm's
//! `token_projection`.

use burn::{
    config::Config,
    module::Module,
    nn::conv::{
        Conv2d,
        Conv2dConfig,
    },
    prelude::Tensor,
    tensor::{
        Device,
        FloatDType,
    },
};

use crate::{
    burner::module::ModuleInit,
    errors::{
        BunsenResult,
        ConstraintError,
    },
    ops::embedding::fourier_grid_features,
};

/// [`FourierPositionEncoding`] Meta: the grid, the token width, and the
/// features per axis.
///
/// Implemented by [`FourierPositionEncodingConfig`] and
/// [`FourierPositionEncoding`].
pub trait FourierPositionEncodingMeta {
    /// The `[height, width]` of the patch grid.
    fn grid(&self) -> [usize; 2];

    /// The token width.
    fn d_model(&self) -> usize;

    /// The features per axis.
    fn hidden_dim(&self) -> usize;

    /// The patch tokens it covers: the grid's cells.
    fn n_patches(&self) -> usize {
        let [h, w] = self.grid();
        h * w
    }
}

/// [`FourierPositionEncoding`]'s config: the grid, the token width, and the
/// features' count and temperature.
///
/// Implements [`FourierPositionEncodingMeta`].
#[derive(Config, Debug)]
pub struct FourierPositionEncodingConfig {
    /// The `[height, width]` of the patch grid.
    pub grid: [usize; 2],

    /// The token width.
    pub d_model: usize,

    /// The features per axis; even.
    #[config(default = 32)]
    pub hidden_dim: usize,

    /// The base of the features' wavelengths.
    #[config(default = 10000.0)]
    pub temperature: f32,
}

impl FourierPositionEncodingMeta for FourierPositionEncodingConfig {
    fn grid(&self) -> [usize; 2] {
        self.grid
    }

    fn d_model(&self) -> usize {
        self.d_model
    }

    fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }
}

impl ModuleInit<FourierPositionEncoding> for FourierPositionEncodingConfig {
    /// Builds the projection, and computes the grid's features.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for an empty
    /// grid, a zero width, or an odd or zero `hidden_dim`.
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<FourierPositionEncoding> {
        let [h, w] = self.grid;
        for (field, value) in [("grid", h * w), ("d_model", self.d_model)] {
            if value == 0 {
                return Err(
                    ConstraintError::zero_or_empty("FourierPositionEncodingConfig", field).into(),
                );
            }
        }
        if self.hidden_dim == 0 || !self.hidden_dim.is_multiple_of(2) {
            return Err(ConstraintError::custom(
                "FourierPositionEncodingConfig",
                "hidden_dim",
                alloc::format!(
                    "{} features per axis: a sine and a cosine each, so even and nonzero",
                    self.hidden_dim
                ),
            )
            .into());
        }
        Ok(FourierPositionEncoding {
            projection: Conv2dConfig::new([2 * self.hidden_dim, self.d_model], [1, 1]).init(device),
            features: fourier_grid_features(self.grid, self.hidden_dim, self.temperature, device),
        })
    }
}

/// A Fourier position encoding of a patch grid: its cells' Fourier features,
/// projected to the token width. Built by
/// [`FourierPositionEncodingConfig`].
/// Implements [`FourierPositionEncodingMeta`].
#[derive(Module, Debug)]
pub struct FourierPositionEncoding {
    /// The `1x1` conv from the `2 * hidden_dim` features to the token width.
    pub projection: Conv2d,

    /// The grid's Fourier features, `[1, 2 * hidden_dim, height, width]` in
    /// f32: a constant, not a parameter (it moves with the module, and is in
    /// no record).
    pub features: Tensor<4>,
}

impl FourierPositionEncodingMeta for FourierPositionEncoding {
    fn grid(&self) -> [usize; 2] {
        let [_, _, h, w] = self.features.dims();
        [h, w]
    }

    fn d_model(&self) -> usize {
        self.projection.weight.dims()[0]
    }

    fn hidden_dim(&self) -> usize {
        self.features.dims()[1] / 2
    }
}

impl FourierPositionEncoding {
    /// The encoding of every cell of the grid, row by row.
    ///
    /// # Returns
    ///
    /// `[1, grid_h * grid_w, d_model]`, in the projection's dtype.
    pub fn forward(&self) -> Tensor<3> {
        let dtype = FloatDType::from(self.projection.weight.val().dtype());
        self.projection
            .forward(self.features.clone().cast(dtype))
            .flatten::<3>(2, 3)
            .swap_dims(1, 2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        errors::testing::ErrorMatcher,
        support::testing::{
            assert_meta,
            cpu_device,
        },
    };

    /// An empty grid, a zero width, and an odd or zero feature count are
    /// `Constraint`; the encoding is one token per cell, and only its
    /// projection is a parameter; the config and the encoding answer the meta
    /// alike.
    #[test]
    fn test_fourier_position_encoding() {
        let device = cpu_device();
        for (config, field) in [
            (FourierPositionEncodingConfig::new([0, 4], 16), "grid"),
            (FourierPositionEncodingConfig::new([3, 4], 0), "d_model"),
            (
                FourierPositionEncodingConfig::new([3, 4], 16).with_hidden_dim(5),
                "hidden_dim",
            ),
            (
                FourierPositionEncodingConfig::new([3, 4], 16).with_hidden_dim(0),
                "hidden_dim",
            ),
        ] {
            ErrorMatcher::constraint()
                .message_contains(field)
                .assert_err(&config.try_init(&device));
        }
        let config = FourierPositionEncodingConfig::new([3, 4], 16);
        let encoding = config.init(&device);
        assert_meta!([config, encoding] => {
            grid: [3, 4],
            d_model: 16,
            hidden_dim: 32,
            n_patches: 12,
        });
        assert_eq!(encoding.num_params(), 64 * 16 + 16);
        assert_eq!(encoding.forward().dims(), [1, 12, 16]);
    }

    /// The encoding is timm's `PositionalEncodingFourier`, over a grid that
    /// is not square.
    #[cfg(feature = "store")]
    #[test]
    fn test_fourier_position_encoding_is_timms() {
        use burn::module::Param;

        use crate::support::testing::{
            ToyFixture,
            assert_io_close,
            testdata,
        };

        let device = cpu_device();
        let fixture = ToyFixture::load_io(testdata!("xcit/fourier_position.safetensors"), &device);
        let mut encoding = FourierPositionEncodingConfig::new([3, 4], 16).init(&device);
        encoding.projection.weight = Param::from_tensor(fixture.io("pos.token_projection.weight"));
        encoding.projection.bias =
            Some(Param::from_tensor(fixture.io("pos.token_projection.bias")));
        assert_io_close("fourier", encoding.forward(), fixture.io::<3>("y"));
    }
}
