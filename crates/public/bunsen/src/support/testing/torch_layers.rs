use alloc::vec::Vec;

use burn::{
    module::Param,
    nn::{
        Linear,
        LinearConfig,
    },
    prelude::Tensor,
};

use crate::support::math::{
    bicubic_taps,
    bilinear_taps,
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
/// `interpolate(mode="bilinear", align_corners=..)` resizes it, without
/// antialiasing: each output pixel between the two neighbours around its
/// source position on each axis, as [`bilinear_taps`] places it (half-pixel
/// centres, or the corners aligned). A test's reference for a device resize.
///
/// ```
/// use bunsen::support::testing::torch_bilinear_resize;
///
/// // Doubling `[0, 1]` half-pixel reads positions -0.25 (floored to 0),
/// // 0.25, 0.75 and 1.25 (clamped to the last).
/// let out = torch_bilinear_resize(&[0.0, 1.0], [1, 2], [1, 4], false);
/// assert_eq!(out, vec![0.0, 0.25, 0.75, 1.0]);
/// // `[0, 3]` to 4 corner-aligned reads positions 0, 1/3, 2/3 and 1.
/// let out = torch_bilinear_resize(&[0.0, 3.0], [1, 2], [1, 4], true);
/// assert_eq!(out, vec![0.0, 1.0, 2.0, 3.0]);
/// ```
pub fn torch_bilinear_resize(
    map: &[f32],
    [ih, iw]: [usize; 2],
    [oh, ow]: [usize; 2],
    align_corners: bool,
) -> Vec<f32> {
    let (rows, cols) = (
        bilinear_taps(ih, oh, align_corners),
        bilinear_taps(iw, ow, align_corners),
    );
    let at = |y: usize, x: usize| map[y * iw + x];
    let mut out = Vec::with_capacity(oh * ow);
    for &(y0, y1, ly) in &rows {
        for &(x0, x1, lx) in &cols {
            let top = at(y0, x0) * (1.0 - lx) + at(y0, x1) * lx;
            let bottom = at(y1, x0) * (1.0 - lx) + at(y1, x1) * lx;
            out.push(top * (1.0 - ly) + bottom * ly);
        }
    }
    out
}

/// A `[height, width]` map, row-major, resized on the host as torch's
/// `interpolate(mode="bicubic", align_corners=False)` resizes it, without
/// antialiasing: each output pixel the four by four neighbours around its
/// half-pixel source position, as [`bicubic_taps`] weighs them (the edges
/// replicated), in `f64`. A test's reference for a device resize.
///
/// ```
/// use bunsen::support::testing::torch_bicubic_resize;
///
/// // A constant stays constant; an identity resize is the map.
/// let out = torch_bicubic_resize(&[2.0; 6], [2, 3], [5, 4]);
/// assert!(out.iter().all(|v| (v - 2.0).abs() < 1e-6));
/// let map = [0.0, 1.0, 4.0, 9.0];
/// assert_eq!(torch_bicubic_resize(&map, [2, 2], [2, 2]), map.to_vec());
/// ```
pub fn torch_bicubic_resize(
    map: &[f32],
    [ih, iw]: [usize; 2],
    [oh, ow]: [usize; 2],
) -> Vec<f32> {
    let rows = bicubic_taps(ih, oh, ih as f64 / oh as f64);
    let cols = bicubic_taps(iw, ow, iw as f64 / ow as f64);
    let mut out = Vec::with_capacity(oh * ow);
    for (ys, wys) in &rows {
        for (xs, wxs) in &cols {
            let mut v = 0.0;
            for (&y, wy) in ys.iter().zip(wys) {
                for (&x, wx) in xs.iter().zip(wxs) {
                    v += f64::from(map[y * iw + x]) * wy * wx;
                }
            }
            out.push(v as f32);
        }
    }
    out
}
