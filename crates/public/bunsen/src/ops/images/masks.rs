//! Instance masks: mask coefficients over prototypes, cut to boxes.

use burn::{
    Tensor,
    tensor::{
        Bool,
        DType,
        Int,
        module::interpolate,
        ops::{
            InterpolateMode,
            InterpolateOptions,
        },
    },
};

use crate::contracts::{
    assert_shape_contract,
    unpack_shape_contract,
};

/// Each detection's instance mask at `size`: its coefficients' combination of
/// the prototypes (a logit per prototype pixel), resized bilinearly to `size`
/// (half-pixel centres, no antialiasing), set where the logit is above 0,
/// and cut to its box.
///
/// Computed in f32 whatever the inputs' dtype.
///
/// # Arguments
///
/// - `coefficients`: `[n, c]`, each detection's mask coefficients.
/// - `prototypes`: `[c, h_p, w_p]`, the mask prototypes of the detections'
///   image.
/// - `boxes`: `[n, 4]`, each detection's corners `x1, y1, x2, y2` in `size`'s
///   pixels.
/// - `size`: `[height, width]` of the masks: the model's input.
///
/// # Returns
///
/// `[n, height, width]`: pixel `(y, x)` of mask `i` set when its logit there
/// is above 0 and `x1 <= x < x2`, `y1 <= y < y2` (pixel indices against the
/// box's corners as given, unrounded).
pub fn assemble_masks(
    coefficients: Tensor<2>,
    prototypes: Tensor<3>,
    boxes: Tensor<2>,
    size: [usize; 2],
) -> Tensor<3, Bool> {
    let [n, c] = unpack_shape_contract!(["n", "c"], &coefficients.dims());
    let [ph, pw] = unpack_shape_contract!(
        ["c", "ph", "pw"],
        &prototypes.dims(),
        &["ph", "pw"],
        &[("c", c)]
    );
    assert_shape_contract!(["n", "four"], &boxes.dims(), &[("n", n), ("four", 4)]);
    let [height, width] = size;

    let logits = coefficients
        .cast(DType::F32)
        .matmul(prototypes.cast(DType::F32).reshape([c, ph * pw]))
        .reshape([n, 1, ph, pw]);
    let logits = interpolate(
        logits,
        InterpolateOptions::new(InterpolateMode::Bilinear)
            .with_align_corners(false)
            .with_output_size(size),
    )
    .reshape([n, height, width]);

    let boxes = boxes.cast(DType::F32);
    let device = boxes.device();
    let corner = |i: usize| boxes.clone().narrow(1, i, 1);
    let columns = Tensor::<1, Int>::arange(0..width as i64, &device)
        .float()
        .reshape([1, width])
        .expand([n, width]);
    let rows = Tensor::<1, Int>::arange(0..height as i64, &device)
        .float()
        .reshape([1, height])
        .expand([n, height]);
    let within = |at: Tensor<2>, lo: Tensor<2>, hi: Tensor<2>| {
        let len = at.dims()[1];
        at.clone()
            .greater_equal(lo.expand([n, len]))
            .bool_and(at.lower(hi.expand([n, len])))
    };
    let in_columns = within(columns, corner(0), corner(2))
        .reshape([n, 1, width])
        .expand([n, height, width]);
    let in_rows = within(rows, corner(1), corner(3))
        .reshape([n, height, 1])
        .expand([n, height, width]);

    logits
        .greater_elem(0.0)
        .bool_and(in_columns)
        .bool_and(in_rows)
}

#[cfg(test)]
mod tests {
    use alloc::{
        vec,
        vec::Vec,
    };

    use burn::tensor::{
        Distribution,
        TensorData,
    };
    use serial_test::serial;

    use super::*;
    use crate::support::testing::{
        cpu_device,
        seeded_tensor,
    };

    fn host<const R: usize>(t: Tensor<R>) -> Vec<f32> {
        t.into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .unwrap()
    }

    fn host_bool(t: Tensor<3, Bool>) -> Vec<bool> {
        t.into_data()
            .convert::<bool>()
            .try_into_vec::<bool>()
            .unwrap()
    }

    /// Half-pixel bilinear on the host, as torch's `interpolate` computes it
    /// with `align_corners=False`: source `(dst + 0.5) · in / out - 0.5`,
    /// floored at 0, between its two neighbours (the last edge-clamped).
    fn host_bilinear(
        map: &[f32],
        [ih, iw]: [usize; 2],
        [oh, ow]: [usize; 2],
    ) -> Vec<f32> {
        let source = |dst: usize, input: usize, output: usize| {
            let s = ((dst as f32 + 0.5) * input as f32 / output as f32 - 0.5).max(0.0);
            let i0 = (s.floor() as usize).min(input - 1);
            let i1 = (i0 + 1).min(input - 1);
            (i0, i1, s - i0 as f32)
        };
        let mut out = Vec::with_capacity(oh * ow);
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

    /// On seeded coefficients and prototypes, each mask is the host's: the
    /// logits combined, resized half-pixel bilinearly, above 0, and inside its
    /// box by `x1 <= x < x2`, `y1 <= y < y2` on unrounded corners. Pixels
    /// whose resized logit is within a hair of 0 are skipped (either side is
    /// a rounding away).
    #[test]
    #[serial]
    fn test_masks_are_the_hosts() {
        let device = cpu_device();
        let (n, c, [ph, pw], [h, w]) = (3, 4, [5, 6], [20, 24]);
        let coefficients = seeded_tensor::<2>(1, [n, c], Distribution::Normal(0.0, 1.0), &device);
        let prototypes =
            seeded_tensor::<3>(2, [c, ph, pw], Distribution::Normal(0.0, 1.0), &device);
        let corners: Vec<[f32; 4]> = vec![
            [0.0, 0.0, 24.0, 20.0],
            [3.4, 2.5, 17.0, 11.6],
            [10.0, 10.0, 10.0, 15.0],
        ];
        let boxes = Tensor::<2>::from_data(TensorData::new(corners.concat(), [n, 4]), &device);

        let masks = assemble_masks(coefficients.clone(), prototypes.clone(), boxes, [h, w]);
        assert_eq!(masks.dims(), [n, h, w]);
        let got = host_bool(masks);

        let (k, p) = (host(coefficients), host(prototypes));
        let mut checked = 0;
        for (i, [x1, y1, x2, y2]) in corners.iter().copied().enumerate() {
            let logits: Vec<f32> = (0..ph * pw)
                .map(|q| (0..c).map(|j| k[i * c + j] * p[j * ph * pw + q]).sum())
                .collect();
            let resized = host_bilinear(&logits, [ph, pw], [h, w]);
            for y in 0..h {
                for x in 0..w {
                    let logit = resized[y * w + x];
                    if logit.abs() < 1e-4 {
                        continue;
                    }
                    let (fx, fy) = (x as f32, y as f32);
                    let inside = x1 <= fx && fx < x2 && y1 <= fy && fy < y2;
                    assert_eq!(
                        got[(i * h + y) * w + x],
                        logit > 0.0 && inside,
                        "mask {i} at ({y}, {x}): logit {logit}, inside {inside}"
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked > n * h * w * 9 / 10);
        // The empty box (x1 == x2) keeps nothing; the full one keeps every
        // positive logit.
        assert!(got[2 * h * w..].iter().all(|&b| !b));
        assert!(got[..h * w].iter().any(|&b| b));
    }
}
