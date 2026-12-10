//! A detection's instance mask.

use alloc::vec::Vec;

use crate::kits::images::support::transform::ImageGeometry;

/// A detection's instance mask, in its frame's pixels (the model input's, as
/// the driver makes it): the pixels of a span holding every set pixel (its
/// box's; outside it, nothing is set), row by row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstanceMask {
    /// The frame's `[height, width]`: the model input's, or the source
    /// image's.
    pub frame: [usize; 2],

    /// The span's top-left pixel in the frame, `[y, x]`.
    pub origin: [usize; 2],

    /// The span's `[height, width]`, within the frame.
    pub size: [usize; 2],

    /// The span's pixels, row-major: `size[0] · size[1]` of them.
    pub bits: Vec<bool>,
}

impl InstanceMask {
    /// The mask of a box `xyxy` (input pixels) from its dense input-sized
    /// mask: the span of pixels `(y, x)` with `x1 <= x < x2`, `y1 <= y < y2`,
    /// within the input.
    ///
    /// # Panics
    ///
    /// When `dense` is not `input[0] · input[1]` pixels.
    pub fn from_dense(
        dense: &[bool],
        input: [usize; 2],
        xyxy: [f32; 4],
    ) -> Self {
        let [height, width] = input;
        assert_eq!(
            dense.len(),
            height * width,
            "a dense mask of the input's size"
        );
        // The integer pixels `p` with `lo <= p < hi`, within `0..len`.
        let span = |lo: f32, hi: f32, len: usize| {
            let clip = |v: f32| (v.ceil().max(0.0) as usize).min(len);
            let (start, end) = (clip(lo), clip(hi));
            (start, end.max(start) - start)
        };
        let (y0, h) = span(xyxy[1], xyxy[3], height);
        let (x0, w) = span(xyxy[0], xyxy[2], width);
        let bits = (y0..y0 + h)
            .flat_map(|y| dense[y * width + x0..y * width + x0 + w].iter().copied())
            .collect();
        Self {
            frame: input,
            origin: [y0, x0],
            size: [h, w],
            bits,
        }
    }

    /// Whether frame pixel `(y, x)` is set.
    pub fn get(
        &self,
        y: usize,
        x: usize,
    ) -> bool {
        let ([y0, x0], [h, w]) = (self.origin, self.size);
        (y0..y0 + h).contains(&y) && (x0..x0 + w).contains(&x) && self.bits[(y - y0) * w + x - x0]
    }

    /// The set pixels' count.
    pub fn area(&self) -> usize {
        self.bits.iter().filter(|&&b| b).count()
    }

    /// Whether no pixel is set.
    pub fn is_empty(&self) -> bool {
        !self.bits.iter().any(|&b| b)
    }

    /// The mask in its source image's pixels, from a mask in the model
    /// input's (`geometry` the image's): each source pixel takes the input
    /// pixel under its centre (nearest), through the resize and the offset;
    /// a source pixel whose input pixel falls outside the input is unset.
    pub fn to_source(
        &self,
        geometry: &ImageGeometry,
    ) -> Self {
        let [src_h, src_w] = geometry.source;
        let scale = |axis: usize| geometry.resized[axis] as f64 / geometry.source[axis] as f64;
        // The input pixel under source pixel `s`'s centre, on `axis`.
        let to_input = |s: usize, axis: usize| {
            ((s as f64 + 0.5) * scale(axis)).floor() as i64 + geometry.offset[axis]
        };
        // The source pixels whose centres land in input pixels `lo..hi`.
        let range = |lo: usize, hi: usize, axis: usize, len: usize| {
            let back = |i: usize| (i as f64 - geometry.offset[axis] as f64) / scale(axis) - 0.5;
            let start = (back(lo).ceil().max(0.0) as usize).min(len);
            let end = ((back(hi).ceil().max(0.0)) as usize).min(len).max(start);
            (start, end - start)
        };
        let ([y0, x0], [h, w]) = (self.origin, self.size);
        let (sy, sh) = range(y0, y0 + h, 0, src_h);
        let (sx, sw) = range(x0, x0 + w, 1, src_w);
        let bits = (sy..sy + sh)
            .flat_map(|y| (sx..sx + sw).map(move |x| (y, x)))
            .map(|(y, x)| {
                let (iy, ix) = (to_input(y, 0), to_input(x, 1));
                iy >= 0 && ix >= 0 && self.get(iy as usize, ix as usize)
            })
            .collect();
        Self {
            frame: geometry.source,
            origin: [sy, sx],
            size: [sh, sw],
            bits,
        }
    }

    /// The mask over its whole frame, row-major: `frame[0] · frame[1]`
    /// pixels.
    pub fn to_dense(&self) -> Vec<bool> {
        let [height, width] = self.frame;
        (0..height)
            .flat_map(|y| (0..width).map(move |x| (y, x)))
            .map(|(y, x)| self.get(y, x))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    /// A box's span is its pixels `x1 <= x < x2`, `y1 <= y < y2` clipped to
    /// the input; the dense mask round-trips, cut to the span.
    #[test]
    fn test_span_and_round_trip() {
        let input = [4, 5];
        let dense: Vec<bool> = (0..20).map(|i| i % 3 != 0).collect();

        let mask = InstanceMask::from_dense(&dense, input, [1.2, 0.0, 4.0, 2.5]);
        // Columns 2, 3 (`1.2 <= x < 4`); rows 0, 1, 2 (`0 <= y < 2.5`).
        assert_eq!((mask.origin, mask.size), ([0, 2], [3, 2]));
        for y in 0..4 {
            for x in 0..5 {
                let inside = (2..4).contains(&x) && y < 3;
                assert_eq!(mask.get(y, x), inside && dense[y * 5 + x], "({y}, {x})");
            }
        }
        assert_eq!(mask.to_dense().iter().filter(|&&b| b).count(), mask.area());

        let whole = InstanceMask::from_dense(&dense, input, [-3.0, -1.0, 9.0, 7.0]);
        assert_eq!((whole.origin, whole.size), ([0, 0], [4, 5]));
        assert_eq!(whole.to_dense(), dense);

        let empty = InstanceMask::from_dense(&dense, input, [3.0, 1.0, 3.0, 3.0]);
        assert_eq!(empty.size, [2, 0]);
        assert!(empty.is_empty());
        assert_eq!(empty.to_dense(), vec![false; 20]);
    }

    /// A mask in a letterboxed input maps to its source pixel for pixel: each
    /// source pixel is the input pixel under its centre; a source the input's
    /// size, unpadded, maps to itself.
    #[test]
    fn test_to_source() {
        let geometry = ImageGeometry {
            source: [20, 30],
            resized: [16, 24],
            offset: [4, 4],
            input: [24, 32],
        };
        let dense: Vec<bool> = (0..24 * 32).map(|i| (i * 7 + i / 32) % 5 < 2).collect();
        let mask = InstanceMask::from_dense(&dense, [24, 32], [6.5, 5.0, 25.0, 19.2]);
        let source = mask.to_source(&geometry);
        assert_eq!(source.frame, [20, 30]);
        let mut set = 0;
        for y in 0..20 {
            for x in 0..30 {
                let iy = ((y as f64 + 0.5) * 16.0 / 20.0).floor() as usize + 4;
                let ix = ((x as f64 + 0.5) * 24.0 / 30.0).floor() as usize + 4;
                assert_eq!(source.get(y, x), mask.get(iy, ix), "({y}, {x})");
                set += usize::from(source.get(y, x));
            }
        }
        assert_eq!(set, source.area());
        assert!(set > 0);

        let same = ImageGeometry {
            source: [24, 32],
            resized: [24, 32],
            offset: [0, 0],
            input: [24, 32],
        };
        assert_eq!(mask.to_source(&same).to_dense(), mask.to_dense());
    }
}
