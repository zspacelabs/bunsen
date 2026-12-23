//! [`ScalarQuantizationBottleneck`]: a latent rounded to fixed levels.

use burn::{
    nn::{
        Linear,
        LinearConfig,
    },
    prelude::*,
};

use crate::{
    burner::module::ModuleInit,
    errors::{
        BunsenResult,
        ConstraintError,
    },
};

/// Common meta for [`ScalarQuantizationBottleneck`] and
/// [`ScalarQuantizationBottleneckConfig`].
pub trait ScalarQuantizationBottleneckMeta {
    /// The input width, `d_input`.
    fn d_input(&self) -> usize;

    /// The latent's width, `d_latent`: the channels quantized.
    fn d_latent(&self) -> usize;

    /// The output width, `d_output`.
    fn d_output(&self) -> usize;

    /// The levels each side of zero, `s`: a channel takes one of the `2s + 1`
    /// values `k / s`, `k` in `-s..=s`.
    fn scale(&self) -> usize;
}

/// Config for [`ScalarQuantizationBottleneck`].
#[derive(Config, Debug)]
pub struct ScalarQuantizationBottleneckConfig {
    /// The input width, `d_input`.
    pub d_input: usize,

    /// The latent's width, `d_latent`: the channels quantized.
    pub d_latent: usize,

    /// The levels each side of zero, `s`, at least 1.
    pub scale: usize,

    /// The output width; `None`, `d_input`.
    #[config(default = "None")]
    pub d_output: Option<usize>,
}

impl ScalarQuantizationBottleneckMeta for ScalarQuantizationBottleneckConfig {
    fn d_input(&self) -> usize {
        self.d_input
    }

    fn d_latent(&self) -> usize {
        self.d_latent
    }

    fn d_output(&self) -> usize {
        self.d_output.unwrap_or(self.d_input)
    }

    fn scale(&self) -> usize {
        self.scale
    }
}

/// The bottleneck; both projections with a bias, burn's default
/// initialization.
impl ModuleInit<ScalarQuantizationBottleneck> for ScalarQuantizationBottleneckConfig {
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for a
    /// zero width or scale.
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<ScalarQuantizationBottleneck> {
        for (field, value) in [
            ("d_input", self.d_input),
            ("d_latent", self.d_latent),
            ("d_output", self.d_output()),
            ("scale", self.scale),
        ] {
            if value == 0 {
                return Err(ConstraintError::zero_or_empty(
                    "ScalarQuantizationBottleneckConfig",
                    field,
                )
                .into());
            }
        }
        Ok(ScalarQuantizationBottleneck {
            in_proj: LinearConfig::new(self.d_input, self.d_latent).init(device),
            out_proj: LinearConfig::new(self.d_latent, self.d_output()).init(device),
            scale: self.scale,
        })
    }
}

/// A scalar quantization bottleneck: the input projected to a narrow latent
/// and squashed into `(-1, 1)`, each channel rounded to the nearest of the
/// `2s + 1` levels `k / s`, `k` in `-s..=s`, and projected back:
///
/// ```text
/// levels    = tanh(in_proj(x)) · s
/// quantized = round(levels) / s
/// y         = out_proj(quantized)
/// ```
///
/// [`levels`](Self::levels) is the pre-round `levels`, which says how near
/// each channel lies to a rounding boundary. The rounding is burn's
/// [`round`](Tensor::round), half to even; a level reaches `±s` only where
/// `tanh` saturates.
///
/// There is no straight-through gradient: this is the inference forward.
///
/// Built by [`ScalarQuantizationBottleneckConfig`].
///
/// ## Discussion
///
/// This is the finite scalar quantization (FSQ) bottleneck of `VoxCPM`'s
/// language model (`ScalarQuantizationLayer`), and of the Caramel-2 TTS model
/// built from it (`BottleneckQuantizer`), every channel at one scale.
#[derive(Module, Debug)]
pub struct ScalarQuantizationBottleneck {
    /// The projection to the latent, `d_input → d_latent`.
    pub in_proj: Linear,

    /// The projection back, `d_latent → d_output`.
    pub out_proj: Linear,

    /// The levels each side of zero, `s`.
    pub scale: usize,
}

impl ScalarQuantizationBottleneckMeta for ScalarQuantizationBottleneck {
    fn d_input(&self) -> usize {
        self.in_proj.weight.dims()[0]
    }

    fn d_latent(&self) -> usize {
        self.in_proj.weight.dims()[1]
    }

    fn d_output(&self) -> usize {
        self.out_proj.weight.dims()[1]
    }

    fn scale(&self) -> usize {
        self.scale
    }
}

impl ScalarQuantizationBottleneck {
    /// The bottleneck over `x`'s last axis.
    ///
    /// # Arguments
    /// - `x`: a `[..., d_input]` input.
    ///
    /// # Returns
    /// A `[..., d_output]` result, its leading axes `x`'s.
    pub fn forward<const D: usize>(
        &self,
        x: Tensor<D>,
    ) -> Tensor<D> {
        let y = self.out_proj.forward(self.quantize_levels(self.levels(x)));
        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            [..., "d_output"],
            &y.dims(),
            &[("d_output", self.d_output())]
        );
        y
    }

    /// The pre-round levels, `tanh(in_proj(x)) · s`, each in `[-s, s]`.
    ///
    /// # Arguments
    /// - `x`: a `[..., d_input]` input.
    ///
    /// # Returns
    /// A `[..., d_latent]` tensor, its leading axes `x`'s.
    pub fn levels<const D: usize>(
        &self,
        x: Tensor<D>,
    ) -> Tensor<D> {
        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            [..., "d_input"],
            &x.dims(),
            &[("d_input", self.d_input())]
        );
        let levels = self.in_proj.forward(x).tanh().mul_scalar(self.scale as f64);
        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            [..., "d_latent"],
            &levels.dims(),
            &[("d_latent", self.d_latent())]
        );
        levels
    }

    /// Levels rounded, half to even, and scaled to the latent's `[-1, 1]`:
    /// `round(levels) / s`.
    fn quantize_levels<const D: usize>(
        &self,
        levels: Tensor<D>,
    ) -> Tensor<D> {
        levels.round().div_scalar(self.scale as f64)
    }
}

#[cfg(test)]
mod tests {
    use alloc::{
        collections::BTreeSet,
        vec::Vec,
    };

    use burn::module::Param;
    use serial_test::serial;

    use super::*;
    use crate::{
        errors::testing::ErrorMatcher,
        support::testing::{
            assert_meta,
            cpu_device,
            performance_device,
            tensor_to_vec_as,
        },
    };

    /// A `1 → 1` bottleneck at scale `s` whose projections are the identity:
    /// its levels are `tanh(x) · s`, its output the quantized latent.
    fn identity_bottleneck(
        scale: usize,
        device: &Device,
    ) -> ScalarQuantizationBottleneck {
        let mut bottleneck = ScalarQuantizationBottleneckConfig::new(1, 1, scale).init(device);
        for proj in [&mut bottleneck.in_proj, &mut bottleneck.out_proj] {
            proj.weight = Param::from_tensor(Tensor::ones([1, 1], device));
            proj.bias = Some(Param::from_tensor(Tensor::zeros([1], device)));
        }
        bottleneck
    }

    /// The config and the module built from it answer the meta alike.
    #[test]
    #[serial]
    fn test_meta() {
        let config = ScalarQuantizationBottleneckConfig::new(6, 4, 9).with_d_output(Some(5));
        let bottleneck = config.init(&cpu_device());
        assert_meta!([config, bottleneck] => { d_input: 6, d_latent: 4, d_output: 5, scale: 9 });

        let config = ScalarQuantizationBottleneckConfig::new(6, 4, 2);
        let bottleneck = config.init(&cpu_device());
        assert_meta!([config, bottleneck] => { d_input: 6, d_latent: 4, d_output: 6, scale: 2 });
    }

    /// A zero width or scale is refused.
    #[test]
    fn test_illegal_config() {
        let device = cpu_device();
        for (field, config) in [
            ("d_input", ScalarQuantizationBottleneckConfig::new(0, 4, 9)),
            ("d_latent", ScalarQuantizationBottleneckConfig::new(6, 0, 9)),
            (
                "d_output",
                ScalarQuantizationBottleneckConfig::new(6, 4, 9).with_d_output(Some(0)),
            ),
            ("scale", ScalarQuantizationBottleneckConfig::new(6, 4, 0)),
        ] {
            ErrorMatcher::constraint()
                .constraint_on("ScalarQuantizationBottleneckConfig", field)
                .assert_err(
                    &ModuleInit::<ScalarQuantizationBottleneck>::try_init(&config, &device)
                        .map(|_| ()),
                );
        }
    }

    /// Halves round to the even level, on both sides of zero, as `numpy` and
    /// MLX round (the toy fixture's `ties` are `mx.round`'s answers).
    #[test]
    #[serial]
    fn test_ties_round_to_even() {
        let device = performance_device();
        let bottleneck = identity_bottleneck(9, &device);
        let ties = [-8.5f32, -4.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 4.5, 8.5];
        let even = [-8.0f32, -4.0, -2.0, -2.0, -0.0, 0.0, 2.0, 2.0, 4.0, 8.0];
        let codes: Vec<f32> = tensor_to_vec_as::<f32, _>(
            &bottleneck
                .quantize_levels(Tensor::<1>::from_floats(ties, &device))
                .mul_scalar(9.0),
        );
        assert_eq!(codes, even);

        #[cfg(feature = "store")]
        {
            use crate::support::testing::{
                ToyFixture,
                testdata,
            };

            let fixture = ToyFixture::load(testdata!("voxcpm/fsq.safetensors"), &device);
            let codes: Vec<f32> = tensor_to_vec_as::<f32, _>(
                &bottleneck
                    .quantize_levels(fixture.io::<1>("ties.in"))
                    .mul_scalar(9.0),
            );
            assert_eq!(
                codes,
                tensor_to_vec_as::<f32, _>(&fixture.io::<1>("ties.out"))
            );
        }
    }

    /// Levels just either side of each rounding boundary `k + 1/2` round to
    /// `k` and `k + 1`; a saturating input takes `±s`, so the codes are the
    /// `2s + 1` integers in `-s..=s`.
    #[test]
    #[serial]
    fn test_level_boundaries() {
        let device = performance_device();
        let scale = 9;
        let s = scale as f64;
        let bottleneck = identity_bottleneck(scale, &device);
        // `tanh` is good to a few ulps; a boundary's neighbors are a
        // thousandth of a level away.
        let delta = 1e-3;
        let mut inputs = Vec::new();
        let mut expected = Vec::new();
        let half_codes = scale as i32;
        for k in -half_codes..half_codes {
            let boundary = f64::from(k) + 0.5;
            for (level, code) in [(boundary - delta, k), (boundary + delta, k + 1)] {
                inputs.push((level / s).atanh() as f32);
                expected.push(code as f32);
            }
        }
        inputs.extend([60.0, -60.0]);
        expected.extend([scale as f32, -(scale as f32)]);

        let x = Tensor::<1>::from_floats(inputs.as_slice(), &device).reshape([inputs.len(), 1]);
        let codes: Vec<f32> =
            tensor_to_vec_as::<f32, _>(&bottleneck.forward(x).mul_scalar(s).round());
        assert_eq!(codes, expected);
        let distinct: BTreeSet<i32> = codes.iter().map(|&c| c as i32).collect();
        assert_eq!(distinct, (-half_codes..=half_codes).collect());
    }

    /// The VoxCPM toy FSQ (8 channels at scale 9, from width 32), as
    /// caramel.py's `BottleneckQuantizer` computes it, from
    /// `testdata/voxcpm/fsq.safetensors`: the pre-round levels, the rounded
    /// codes (exactly), and the output.
    #[cfg(feature = "store")]
    #[test]
    #[serial]
    fn test_voxcpm_toy_fsq() {
        let device = performance_device();
        let (bottleneck, fixture) = toy_fsq(&device);
        let x = fixture.io::<2>("x");
        let levels = bottleneck.levels(x.clone());
        assert_eq!(
            tensor_to_vec_as::<f32, _>(&levels.clone().round()),
            tensor_to_vec_as::<f32, _>(&fixture.io::<2>("rounded")),
            "rounded"
        );
        fixture.assert_io("fsq", "levels", levels);
        fixture.assert_io("fsq", "y", bottleneck.forward(x));
    }

    /// The toy fixture's last row is large enough to saturate `tanh`: its
    /// levels are `±s` and stay so, finite, at any larger input.
    #[cfg(feature = "store")]
    #[test]
    #[serial]
    fn test_voxcpm_toy_fsq_saturates() {
        use crate::support::testing::assert_io_close;

        let device = performance_device();
        let (bottleneck, fixture) = toy_fsq(&device);
        let [n, _] = fixture.io::<2>("x").dims();
        let row = fixture.io::<2>("x").slice(s![n - 1.., ..]);
        let expected =
            tensor_to_vec_as::<f32, _>(&fixture.io::<2>("rounded").slice(s![n - 1.., ..]));
        assert!(expected.iter().all(|c| c.abs() == 9.0), "{expected:?}");
        for gain in [1.0, 1e3, 1e30] {
            let levels =
                tensor_to_vec_as::<f32, _>(&bottleneck.levels(row.clone().mul_scalar(gain)));
            for (level, code) in levels.iter().zip(&expected) {
                assert!((level - code).abs() <= 1e-5, "x{gain}: {levels:?}");
            }
            let y = tensor_to_vec_as::<f32, _>(&bottleneck.forward(row.clone().mul_scalar(gain)));
            assert!(y.iter().all(|v| v.is_finite()), "x{gain}: {y:?}");
        }
        assert_io_close(
            "fsq y, the saturating row",
            bottleneck.forward(row),
            fixture.io::<2>("y").slice(s![n - 1.., ..]),
        );
    }

    /// The toy FSQ, its weights loaded from the fixture.
    #[cfg(feature = "store")]
    fn toy_fsq(
        device: &Device
    ) -> (
        ScalarQuantizationBottleneck,
        crate::support::testing::ToyFixture,
    ) {
        use crate::{
            data::formats::apply_named_tensors,
            support::testing::{
                ToyFixture,
                testdata,
            },
        };

        let mut fixture = ToyFixture::load(testdata!("voxcpm/fsq.safetensors"), device);
        let mut bottleneck = ScalarQuantizationBottleneckConfig::new(32, 8, 9).init(device);
        let applied =
            apply_named_tensors(&mut bottleneck, fixture.take_weights(), |n| Some(n.into()))
                .expect("the toy FSQ's weights");
        assert_eq!(applied.applied.len(), 4, "{:?}", applied.applied);
        assert!(applied.unused.is_empty(), "{:?}", applied.unused);
        (bottleneck, fixture)
    }
}
