//! `ConstantPad2d`: a feature map padded with a constant.

use burn::{
    config::Config,
    module::Module,
    prelude::Tensor,
};

/// [`ConstantPad2d`] Config: each side's padding and the fill value.
#[derive(Config, Debug)]
pub struct ConstantPad2dConfig {
    /// The rows above, the columns left, the rows below and the columns
    /// right, in that order (as `PaddingConfig2d::Explicit`'s).
    pub padding: [usize; 4],

    /// The fill value.
    #[config(default = 0.0)]
    pub value: f64,
}

impl ConstantPad2dConfig {
    /// The same padding on every side.
    pub fn uniform(
        padding: usize,
        value: f64,
    ) -> Self {
        Self::new([padding; 4]).with_value(value)
    }

    /// Builds the pad (it has no parameters).
    pub fn init(&self) -> ConstantPad2d {
        ConstantPad2d {
            padding: self.padding,
            value: self.value,
        }
    }
}

/// A feature map padded with a constant on each side. Built by
/// [`ConstantPad2dConfig`].
#[derive(Module, Debug)]
pub struct ConstantPad2d {
    /// The rows above, the columns left, the rows below and the columns
    /// right.
    #[module(skip)]
    pub padding: [usize; 4],

    /// The fill value.
    #[module(skip)]
    pub value: f64,
}

impl ConstantPad2d {
    /// The output resolution for an input resolution: each side grown by
    /// its padding.
    pub fn output_resolution(
        &self,
        input_resolution: [usize; 2],
    ) -> [usize; 2] {
        let [top, left, bottom, right] = self.padding;
        [
            input_resolution[0] + top + bottom,
            input_resolution[1] + left + right,
        ]
    }

    /// Pads the map.
    ///
    /// # Arguments
    ///
    /// - `input`: `[batch, channels, height, width]`.
    ///
    /// # Returns
    ///
    /// `[batch, channels, top + height + bottom, left + width + right]`.
    pub fn forward(
        &self,
        input: Tensor<4>,
    ) -> Tensor<4> {
        let [top, left, bottom, right] = self.padding;
        input.pad((left, right, top, bottom), self.value as f32)
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::{
        DType,
        TensorData,
    };
    use serial_test::serial;

    use super::*;
    use crate::support::testing::cpu_device;

    /// Each side gets its own padding, filled with the value.
    #[test]
    #[serial]
    fn test_pads_each_side() {
        let device = cpu_device();
        let pad = ConstantPad2dConfig::new([1, 0, 0, 2])
            .with_value(-1.0)
            .init();
        let x = Tensor::<4>::from_data([[[[5.0f32, 6.0]]]], (&device, DType::F32));
        assert_eq!(pad.output_resolution([1, 2]), [2, 4]);
        pad.forward(x).into_data().assert_eq(
            &TensorData::from([[[[-1.0f32, -1.0, -1.0, -1.0], [5.0, 6.0, -1.0, -1.0]]]]),
            true,
        );
    }
}
