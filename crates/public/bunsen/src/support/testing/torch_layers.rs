use burn::{
    module::Param,
    nn::{
        Linear,
        LinearConfig,
    },
    prelude::Tensor,
};

/// A [`Linear`] of a torch `nn.Linear`'s weight, `[out, in]` (transposed to
/// burn's `[in, out]`), and its bias, if it has one: a module test's layer,
/// loaded from a fixture's state dict by hand.
///
/// ```
/// use bunsen::support::testing::{
///     cpu_device,
///     torch_linear,
/// };
/// use burn::prelude::Tensor;
///
/// let device = cpu_device();
/// let weight =
///     Tensor::<2>::from_data([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], &device);
/// let fc = torch_linear(weight, None);
/// assert_eq!(fc.weight.dims(), [3, 2]);
/// assert!(fc.bias.is_none());
/// ```
pub fn torch_linear(
    weight: Tensor<2>,
    bias: Option<Tensor<1>>,
) -> Linear {
    let [out, input] = weight.dims();
    let mut fc = LinearConfig::new(input, out)
        .with_bias(bias.is_some())
        .init(&weight.device());
    fc.weight = Param::from_tensor(weight.transpose());
    fc.bias = bias.map(Param::from_tensor);
    fc
}

/// A `[height, width]` map, row-major, resized on the host as torch's
/// `interpolate(mode="bilinear", align_corners=False)` resizes it, without
/// antialiasing: output pixel `d` reads source position
/// `(d + 0.5) · in / out - 0.5`, floored at 0, between its two neighbours
/// (the last edge-clamped). A test's reference for a device resize.
///
/// ```
/// use bunsen::support::testing::torch_bilinear_resize;
///
/// // Doubling `[0, 1]` reads positions -0.25 (floored to 0), 0.25, 0.75 and
/// // 1.25 (clamped to the last).
/// let out = torch_bilinear_resize(&[0.0, 1.0], [1, 2], [1, 4]);
/// assert_eq!(out, vec![0.0, 0.25, 0.75, 1.0]);
/// ```
pub fn torch_bilinear_resize(
    map: &[f32],
    [ih, iw]: [usize; 2],
    [oh, ow]: [usize; 2],
) -> alloc::vec::Vec<f32> {
    let source = |dst: usize, input: usize, output: usize| {
        let s = ((dst as f32 + 0.5) * input as f32 / output as f32 - 0.5).max(0.0);
        let i0 = (s.floor() as usize).min(input - 1);
        let i1 = (i0 + 1).min(input - 1);
        (i0, i1, s - i0 as f32)
    };
    let mut out = alloc::vec::Vec::with_capacity(oh * ow);
    for y in 0..oh {
        let (y0, y1, ly) = source(y, ih, oh);
        for x in 0..ow {
            let (x0, x1, lx) = source(x, iw, ow);
            let at = |yy: usize, xx: usize| map[yy * iw + xx];
            let top = at(y0, x0) * (1.0 - lx) + at(y0, x1) * lx;
            let bottom = at(y1, x0) * (1.0 - lx) + at(y1, x1) * lx;
            out.push(top * (1.0 - ly) + bottom * ly);
        }
    }
    out
}

/// A `[height, width]` map, row-major, resized on the host as torch's
/// `interpolate(mode="bilinear", align_corners=True)` resizes it: output
/// pixel `d` reads source position `d · (in - 1) / (out - 1)` (0 for an
/// output side of 1), between its two neighbours, so the corner pixels of
/// input and output coincide. A test's reference for a device resize.
///
/// ```
/// use bunsen::support::testing::torch_bilinear_resize_corners;
///
/// // `[0, 3]` to 4 reads positions 0, 1/3, 2/3 and 1.
/// let out = torch_bilinear_resize_corners(&[0.0, 3.0], [1, 2], [1, 4]);
/// assert_eq!(out, vec![0.0, 1.0, 2.0, 3.0]);
/// ```
pub fn torch_bilinear_resize_corners(
    map: &[f32],
    [ih, iw]: [usize; 2],
    [oh, ow]: [usize; 2],
) -> alloc::vec::Vec<f32> {
    let source = |dst: usize, input: usize, output: usize| {
        let scale = if output > 1 {
            (input - 1) as f64 / (output - 1) as f64
        } else {
            0.0
        };
        let s = dst as f64 * scale;
        let i0 = (s.floor() as usize).min(input - 1);
        let i1 = (i0 + 1).min(input - 1);
        (i0, i1, (s - i0 as f64) as f32)
    };
    let mut out = alloc::vec::Vec::with_capacity(oh * ow);
    for y in 0..oh {
        let (y0, y1, ly) = source(y, ih, oh);
        for x in 0..ow {
            let (x0, x1, lx) = source(x, iw, ow);
            let at = |yy: usize, xx: usize| map[yy * iw + xx];
            let top = at(y0, x0) * (1.0 - lx) + at(y0, x1) * lx;
            let bottom = at(y1, x0) * (1.0 - lx) + at(y1, x1) * lx;
            out.push(top * (1.0 - ly) + bottom * ly);
        }
    }
    out
}
