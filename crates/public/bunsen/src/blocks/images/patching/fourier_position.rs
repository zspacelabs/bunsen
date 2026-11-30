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

/// [`FourierPositionEncoding`]'s config: the grid, the token width, and the
/// features' count and temperature.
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

impl ModuleInit<FourierPositionEncoding> for FourierPositionEncodingConfig {
    /// Builds the projection, and computes the grid's features.
    ///
    /// # Errors
    ///
    /// [`Illegal`](crate::errors::BunsenErrorKind::Illegal) for an empty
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
#[derive(Module, Debug)]
pub struct FourierPositionEncoding {
    /// The `1x1` conv from the `2 * hidden_dim` features to the token width.
    pub projection: Conv2d,

    /// The grid's Fourier features, `[1, 2 * hidden_dim, height, width]` in
    /// f32: a constant, not a parameter (it moves with the module, and is in
    /// no record).
    pub features: Tensor<4>,
}

impl FourierPositionEncoding {
    /// The token width.
    pub fn d_model(&self) -> usize {
        self.projection.weight.dims()[0]
    }

    /// The patch tokens it covers.
    pub fn n_patches(&self) -> usize {
        let [_, _, h, w] = self.features.dims();
        h * w
    }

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
        support::testing::cpu_device,
    };

    /// An empty grid, a zero width, and an odd or zero feature count are
    /// `Illegal`; the encoding is one token per cell, and only its projection
    /// is a parameter.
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
            ErrorMatcher::illegal()
                .message_contains(field)
                .assert_err(&config.try_init(&device));
        }
        let encoding = FourierPositionEncodingConfig::new([3, 4], 16).init(&device);
        assert_eq!((encoding.d_model(), encoding.n_patches()), (16, 12));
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
