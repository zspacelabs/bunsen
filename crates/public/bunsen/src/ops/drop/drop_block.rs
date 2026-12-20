use core::ops::Range;

use burn::{
    Tensor,
    module::{
        Content,
        ModuleDisplay,
        ModuleDisplayDefault,
    },
    prelude::Float,
    tensor::{
        Device,
        Distribution,
        module::max_pool2d,
        ops::MaxPoolOptions,
    },
};
use serde::{
    Deserialize,
    Serialize,
};

use crate::{
    burner::tensor::Widening,
    contracts::unpack_shape_contract,
    ops::{
        conv::conv2d_kernel_midpoint_filter,
        drop::SizeSpec,
        noise::NoiseOptions,
    },
    support::validators::expect_probability,
};

/// Configuration for `DropBlock`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DropBlockOptions {
    /// The drop probability.
    pub drop_prob: f64,

    /// The block size.
    pub kernel: [SizeSpec; 2],

    /// The gamma scale.
    pub gamma_scale: f64,

    /// Whether to compute batchwise conv selection noise.
    /// The alternative is to compute per-image/channel noise.
    /// This results in a speedup proportional to the batchsize.
    pub batchwise: bool,

    /// Should color drop be coupled, or independent?
    pub couple_channels: bool,

    /// Permits partial conv at the edges.
    /// This results in a significant speedup when using noise.
    pub partial_edge_blocks: bool,

    /// The noise configuration.
    pub noise: Option<NoiseOptions>,
}

impl ModuleDisplay for DropBlockOptions {}

impl ModuleDisplayDefault for DropBlockOptions {
    fn content(
        &self,
        content: Content,
    ) -> Option<Content> {
        Some(
            content
                .add("drop_prob", &self.drop_prob)
                .add("kernel", format!("{:?}", self.kernel).as_str())
                .add("gamma_scale", &self.gamma_scale)
                .add("batchwise", &self.batchwise)
                .add("couple_channels", &self.couple_channels)
                .add("partial_edge_blocks", &self.partial_edge_blocks)
                .add("noise_cfg", &self.noise),
        )
    }
}

impl Default for DropBlockOptions {
    fn default() -> Self {
        Self {
            drop_prob: 0.1,
            kernel: [7.into(); 2],
            gamma_scale: 1.0,
            noise: None,
            batchwise: true,
            couple_channels: false,
            partial_edge_blocks: false,
        }
    }
}

impl DropBlockOptions {
    /// Extends the options with the given drop probability.
    ///
    /// # Arguments
    ///
    /// - `drop_prob` - the drop probability.
    ///
    /// # Panics
    ///
    /// If the `drop_prob` is not in `[0.0, 1.0]`.
    pub fn with_drop_prob(
        self,
        drop_prob: f64,
    ) -> Self {
        Self {
            drop_prob: expect_probability(drop_prob),
            ..self
        }
    }

    /// Sets the symmetric kernel block size.
    ///
    /// This is equivalent to `.with_kernel([block_size; 2])`
    ///
    /// # Arguments
    ///
    /// - `block_size` - the symmetric kernel size.
    pub fn with_block_size<S>(
        self,
        block_size: S,
    ) -> Self
    where
        S: Into<SizeSpec>,
    {
        Self {
            kernel: [block_size.into(); 2],
            ..self
        }
    }

    /// Sets the kernel size.
    ///
    /// # Arguments
    ///
    /// - `kernel` - the kernel size.
    pub fn with_kernel<S>(
        self,
        kernel: [S; 2],
    ) -> Self
    where
        S: Into<SizeSpec>,
    {
        let [x, y] = kernel;
        let kernel = [x.into(), y.into()];
        Self { kernel, ..self }
    }

    /// Sets the gamma scale.
    pub fn with_gamma_scale(
        self,
        gamma_scale: f64,
    ) -> Self {
        Self {
            gamma_scale,
            ..self
        }
    }

    /// Sets whether to use noise.
    pub fn with_noise<N>(
        self,
        noise_cfg: N,
    ) -> Self
    where
        N: Into<Option<NoiseOptions>>,
    {
        Self {
            noise: noise_cfg.into(),
            ..self
        }
    }

    /// Sets if batchwise noise should be used.
    ///
    /// When `batchwise` is enabled, the entire batch shares the same noise;
    /// otherwise, each image gets its own noise.
    ///
    /// Depending on the batchsize, this could be a significant speedup.
    ///
    /// # Arguments
    ///
    /// - `batchwise` - the mode.
    pub fn with_batchwise(
        self,
        batchwise: bool,
    ) -> Self {
        Self { batchwise, ..self }
    }

    /// Sets if channels should be coupled.
    pub fn with_couple_channels(
        self,
        couple_channels: bool,
    ) -> Self {
        Self {
            couple_channels,
            ..self
        }
    }

    /// Sets if partial edge conv should be used.
    ///
    /// Partial edge conv are conv which overlap the edge;
    /// and are smaller than the full kernel; but not performing
    /// the edge-check saves compute time.
    ///
    /// # Arguments
    ///
    /// - `partial_edge_blocks`: the mode.
    pub fn with_partial_edge_blocks(
        self,
        partial_edge_blocks: bool,
    ) -> Self {
        Self {
            partial_edge_blocks,
            ..self
        }
    }

    /// Clips the kernel to fit within the shape.
    ///
    /// # Arguments
    ///
    /// - `shape`: the shape of the target image.
    ///
    /// # Returns
    ///
    /// The dimension-wise clipped kernel shape.
    #[inline]
    pub fn clipped_kernel(
        &self,
        shape: [usize; 2],
    ) -> [usize; 2] {
        let [h, w] = shape;
        let [kh, kw] = self.kernel;
        let kh = kh.resolve(h);
        let kw = kw.resolve(w);
        [core::cmp::min(h, kh), core::cmp::min(w, kw)]
    }

    /// Computes the adjusted gamma rate.
    ///
    /// Gamma is the adjusted probability that any given point is the midpoint
    /// of a dropped block; given the desired `drop_rate`, the block size, and
    /// the input size.
    ///
    /// # Arguments
    ///
    /// - `shape`: the shape of the target tensor.
    #[inline]
    pub fn gamma(
        &self,
        shape: [usize; 2],
    ) -> f64 {
        let [h, w] = shape;
        let [kh, kw] = self.clipped_kernel(shape);

        (self.gamma_scale * self.drop_prob * ((h * w) as f64))
            / ((kh * kw) as f64)
            / (((h - kh + 1) * (w - kw + 1)) as f64)
    }

    /// Computes the gamma noise for the given noise batch shape.
    ///
    /// # Args
    ///
    /// - `shape`: the target noise batch shape.
    ///
    /// # Returns
    ///
    /// Gamma noise, sampled at ``self.gamma([h, w])`` rate.
    pub fn gamma_noise(
        &self,
        noise_shape: [usize; 4],
        device: &Device,
    ) -> Tensor<4> {
        let [_, _, h, w] = noise_shape;
        let gamma = self.gamma([h, w]);
        Tensor::random(noise_shape, Distribution::Bernoulli(gamma), device)
    }
}

/// Converts drop block gamma noise to a selection filter.
///
/// This is a deterministic internal component of `drop_block`.
///
/// # Arguments
///
/// * `selected_blocks` - Input selection noise; `1.0` at the midpoints of
///   selected conv to drop, `0.0` everywhere else. Expected to be gamma noise.
/// * `kernel_shape` - the shape of the kernel.
/// * `partial_edge_blocks` - permit partial conv at the edges, faster.
pub fn drop_block_2d_drop_filter_(
    selected_blocks: Tensor<4>,
    kernel_shape: [usize; 2],
    partial_edge_blocks: bool,
) -> Tensor<4> {
    let [_, _, h, w] = unpack_shape_contract!(["b", "c", "h", "w"], &selected_blocks.dims());
    let [kh, kw] = kernel_shape;

    assert!(
        kh <= h && kw <= w,
        "Kernel size ({kh}, {kw}) is larger than input size ({h}, {w})",
    );

    let dtype = selected_blocks.dtype();
    let device = &selected_blocks.device();

    let mut selection = selected_blocks;

    if !partial_edge_blocks {
        selection = selection
            * conv2d_kernel_midpoint_filter::<Float>([h, w], kernel_shape, device)
                .unsqueeze_dims::<4>(&[0, 1])
                .cast(dtype);
    }

    selection = max_pool2d(
        selection,
        MaxPoolOptions::new(kernel_shape)
            .with_stride([1, 1])
            .with_padding([kh / 2, kw / 2]),
    );

    // Clip even-kernel padding artifacts.
    if (kh % 2) == 0 || (kw % 2) == 0 {
        let mut ranges: [Range<usize>; 4] = selection.shape().into_ranges().try_into().unwrap();
        ranges[2].start = ((kh % 2) == 0) as usize;
        ranges[3].start = ((kw % 2) == 0) as usize;

        selection = selection.slice(ranges);
    }

    selection
}

/// `drop_block_2d`
///
/// Drops block kernels from a tensor; many options.
///
/// Dropped values can be resampled from a noise distribution,
/// kept values can be re-normalized.
/// The drop probability, block size, and several performance/quality tradeoffs
/// can be configured.
///
/// Based upon [DropBlock (Ghiasi, et al., 2018)][ref:ghiasi2018];
/// inspired also by the `python-image-models` implementation.
///
/// # Arguments
///
/// * `tensor` - the tensor to operate on, `[batch, channels, height, width]`.
/// * `options` - the algorithm options.
///
/// # Returns
///
/// A `[batch, channels, height, width]` tensor.
///
/// [ref:ghiasi2018]: https://arxiv.org/abs/1810.12890
pub fn drop_block_2d(
    tensor: Tensor<4>,
    options: &DropBlockOptions,
) -> Tensor<4> {
    if options.drop_prob == 0.0 {
        // This is a no-op.
        return tensor;
    }

    let [b, c, h, w] = crate::contracts::unpack_shape_contract!(
        ["batch", "channels", "height", "width"],
        &tensor.dims()
    );
    let kernel = options.clipped_kernel([h, w]);

    let t_shape = tensor.shape();
    let device = &tensor.device();
    let dtype = tensor.dtype();

    let noise_shape = [
        if options.batchwise { 1 } else { b },
        if options.couple_channels { 1 } else { c },
        h,
        w,
    ];

    let gamma_noise = options.gamma_noise(noise_shape, device);

    let drop_filter: Tensor<4> =
        drop_block_2d_drop_filter_(gamma_noise, kernel, options.partial_edge_blocks).cast(dtype);
    let keep_filter: Tensor<4> = 1.0 - drop_filter.clone();

    if let Some(noise_cfg) = &options.noise {
        // Fill in the dropped regions with sampled noise.
        let noise: Tensor<4> = noise_cfg.noise(noise_shape, device).cast(dtype);
        let noise = noise * drop_filter;

        let y = tensor * keep_filter.expand(t_shape.clone()) + noise.expand(t_shape);
        drop_block_2d_output(y, [b, c, h, w])
    } else {
        // Rescale to normalize to 1.0. The scaled mask is built widened to
        // f32 and narrowed once: when every block drops, the scale
        // (`count / 1e-7`) overflows `f16`, and `0 * inf` would be NaN.
        let scaled_keep = Widening::F32.around(dtype, |scope| {
            let keep_filter = scope.widen(keep_filter);
            let count = keep_filter.shape().num_elements() as f32;
            let norm_scale = count / keep_filter.clone().sum().add_scalar(1e-7);
            keep_filter * norm_scale.unsqueeze::<4>()
        });

        drop_block_2d_output(tensor * scaled_keep.expand(t_shape), [b, c, h, w])
    }
}

/// `y`, checked to be [`drop_block_2d`]'s input shape, `[batch, channels,
/// height, width]`.
fn drop_block_2d_output(
    y: Tensor<4>,
    [b, c, h, w]: [usize; 4],
) -> Tensor<4> {
    #[cfg(any(debug_assertions, test))]
    crate::contracts::assert_shape_contract_periodically!(
        ["batch", "channels", "height", "width"],
        &y.dims(),
        &[("batch", b), ("channels", c), ("height", h), ("width", w)]
    );
    #[cfg(not(any(debug_assertions, test)))]
    let _ = [b, c, h, w];
    y
}

#[cfg(test)]
mod tests {
    use burn::{
        module::DisplaySettings,
        prelude::TensorData,
        tensor::DType,
    };
    use serial_test::serial;

    use super::*;
    use crate::support::testing::{
        assert_scalar_close,
        cpu_device,
        guarded_performance_device,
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

    /// `DropBlockOptions` defaults to `drop_prob` 0.1, a fixed 7x7 kernel,
    /// gamma scale 1, uncoupled channels, no noise and batchwise sampling; each
    /// `with_` setter sets its field.
    #[test]
    fn test_drop_block_options() {
        let options = DropBlockOptions::default();
        assert_eq!(options.drop_prob, 0.1);
        assert_eq!(options.kernel, [SizeSpec::Fixed(7); 2]);
        assert_eq!(options.gamma_scale, 1.0);
        assert_eq!(options.couple_channels, false);
        assert!(options.noise.is_none());
        assert_eq!(options.batchwise, true);

        let options = options.with_couple_channels(true);
        assert_eq!(options.couple_channels, true);

        let options = options.with_drop_prob(0.2);
        assert_eq!(options.drop_prob, 0.2);

        let options = options.with_block_size(0.25);
        assert_eq!(options.kernel, [SizeSpec::Ratio(0.25); 2]);

        let options = options.with_gamma_scale(0.5);
        assert_eq!(options.gamma_scale, 0.5);

        let options = options.with_batchwise(false);
        assert_eq!(options.batchwise, false);
    }

    /// `DropBlockOptions` displays every field, its nested noise options
    /// included.
    #[test]
    fn test_drop_block_options_display() {
        let options = DropBlockOptions::default().with_noise(NoiseOptions::default());
        let settings = DisplaySettings::default();

        assert_eq!(
            options.format(settings),
            indoc::indoc! {r#"
                DropBlockOptions {
                  drop_prob: 0.1
                  kernel: [Fixed(7), Fixed(7)]
                  gamma_scale: 1
                  batchwise: true
                  couple_channels: false
                  partial_edge_blocks: false
                  noise_cfg: NoiseOptions {
                      distribution: Distribution::Default
                      clamp: None
                    }
                }"#
            }
        )
    }

    /// `gamma` is `gamma_scale * drop_prob * h * w`, over the clipped kernel's
    /// area and its count of whole-block positions.
    #[test]
    fn test_gamma() {
        let options = DropBlockOptions::default()
            .with_drop_prob(0.1)
            .with_gamma_scale(1.2)
            .with_kernel([2, 3]);

        let shape = [7, 9];
        let [h, w] = shape;
        let [kh, kw] = options.clipped_kernel(shape);

        let total_size = (h * w) as f64;

        let gamma = options.gamma([h, w]);

        let expected = (options.gamma_scale * options.drop_prob * total_size)
            / ((kh * kw) as f64)
            / (((h - kh + 1) * (w - kw + 1)) as f64);

        assert_eq!(gamma, expected);
    }

    /// `drop_block_2d_drop_filter_` grows each selected seed into a
    /// kernel-sized block; with partial edge blocks, a seed at the edge keeps
    /// its clipped block, which is otherwise dropped.
    #[test]
    #[serial]
    fn test_drop_block_2d_drop_filter() {
        let (device, _memory) = guarded_performance_device();

        let selected_blocks: Tensor<4> = Tensor::<2>::from_data(
            [
                [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            &device,
        )
        .unsqueeze_dims::<4>(&[0, 1]);

        // No partial edge conv.
        let drop_filter = drop_block_2d_drop_filter_(selected_blocks.clone(), [2, 3], false);
        drop_filter.squeeze_dims::<2>(&[0, 1]).to_data().assert_eq(
            &TensorData::from([
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ]),
            false,
        );

        // Partial edge conv.
        let drop_filter = drop_block_2d_drop_filter_(selected_blocks.clone(), [2, 3], true);
        drop_filter.squeeze_dims::<2>(&[0, 1]).to_data().assert_eq(
            &TensorData::from([
                [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ]),
            false,
        );
    }

    /// `drop_block_2d` at a zero drop probability returns the input.
    #[test]
    #[serial]
    fn test_drop_block_2d_no_op() {
        let (device, _memory) = guarded_performance_device();

        let shape = [2, 3, 7, 9];
        let tensor: Tensor<4> = Tensor::ones(shape, &device);

        let drop_prob = 0.0;

        let drop = drop_block_2d(
            tensor.clone(),
            &DropBlockOptions::default()
                .with_drop_prob(drop_prob)
                .with_kernel([2, 3]),
        );

        drop.to_data().assert_eq(&tensor.to_data(), false);
    }

    /// A whole-image block at probability 1 has gamma 1 and drops an f16 input
    /// to all zeros.
    #[test]
    #[serial]
    fn test_drop_block_2d_dropping_everything_in_f16_gives_zeros() {
        let (device, _memory) = guarded_performance_device();

        let tensor = Tensor::<4>::ones([2, 3, 10, 10], &device).cast(DType::F16);

        // A whole-image block at probability 1 has gamma 1: every block drops.
        let options = DropBlockOptions::default()
            .with_drop_prob(1.0)
            .with_kernel([10, 10]);
        assert_eq!(options.gamma([10, 10]), 1.0);

        let drop = drop_block_2d(tensor.clone(), &options);

        drop.cast(DType::F32)
            .to_data()
            .assert_eq(&tensor.zeros_like().cast(DType::F32).to_data(), true);
    }

    /// Without noise, `drop_block_2d` drops near the expected ratio and
    /// rescales what it keeps, so the mean stays 1.
    #[test]
    #[serial]
    fn test_drop_block_2d_with_norm() {
        let (device, _memory) = guarded_performance_device();

        let shape = [2, 3, 100, 100];
        let tensor: Tensor<4> = Tensor::ones(shape, &device);

        let drop_prob = 0.1;

        let drop = drop_block_2d(
            tensor,
            &DropBlockOptions::default()
                .with_partial_edge_blocks(false)
                .with_drop_prob(drop_prob)
                .with_kernel([2, 3]),
        );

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

    /// With noise, `drop_block_2d` replaces dropped pixels with noise below 1
    /// at the expected ratio, and keeps the rest at exactly 1.
    #[test]
    #[serial]
    fn test_drop_block_2d_with_noise() {
        let (device, _memory) = guarded_performance_device();

        let shape = [2, 3, 100, 100];
        let tensor: Tensor<4> = Tensor::ones(shape, &device);

        let drop_prob = 0.1;

        let drop = drop_block_2d(
            tensor,
            &DropBlockOptions::default()
                .with_noise(NoiseOptions::default())
                .with_partial_edge_blocks(false)
                .with_drop_prob(drop_prob)
                .with_kernel([2, 3]),
        );

        // Count all 1.0; which are the non-dropped values.
        let numel = drop.shape().num_elements();

        // This should be an exact match; the Distribution::Default is [0.0,
        // 1.0); and will never generate a 1.0.
        let keep_count = drop.equal_elem(1.0).int().sum().into_scalar::<i64>() as usize;

        let drop_count = numel - keep_count;

        let drop_ratio = drop_count as f64 / numel as f64;

        let (expected, band) = DROP_RATIO_P01_K2X3;
        assert!(
            (drop_ratio - expected).abs() < band,
            "drop ratio {drop_ratio}, expected {expected} +- {band} (drop_prob {drop_prob})"
        );
    }

    /// An f64 tensor's normalized mask is built in f64: with nothing dropped
    /// from 16 values, the scale `16 / (16 + 1e-7)` is below one, where in
    /// f32 the sum rounds back to 16 and the scale to exactly one.
    #[test]
    fn test_drop_block_2d_norm_keeps_f64() {
        let device = cpu_device();
        assert!(device.supports_dtype(DType::F64));
        let tensor = Tensor::<4>::ones([1, 1, 4, 4], (&device, DType::F64));
        // One candidate block, dropped with probability about 1e-12.
        let options = DropBlockOptions::default()
            .with_drop_prob(1e-12)
            .with_kernel([4, 4]);

        let drop = drop_block_2d(tensor.clone(), &options);
        assert_eq!(drop.dtype(), DType::F64);
        let scale = 16.0 / (16.0 + 1e-7);
        assert!(scale < 1.0);
        drop.into_data()
            .assert_eq(&tensor.mul_scalar(scale).into_data(), true);
    }
}
