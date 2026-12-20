//! A detection's instance mask.

use alloc::{
    collections::BTreeMap,
    vec,
    vec::Vec,
};

use crate::kits::images::support::{
    source_map::SourceMap,
    transform::ImageGeometry,
};

/// A detection's instance mask, in its frame's pixels (the model input's, as
/// the driver makes it): the pixels of a span holding every set pixel (its
/// box's; outside it, nothing is set), row by row.
///
/// ## Architecture
#[doc = architecture_doc!("mask_prototypes/summary")]
///
/// See [Mask Prototypes][mp:mask_prototypes] for the rest: what prototypes
/// and coefficients learn, YOLO26's prototype head and coefficient towers,
/// the steps that assemble a mask and why the box cuts it, and the way back
/// to the source image.
///
/// [mp:mask_prototypes]: https://zspacelabs.ai/bunsen/book/modelopedia/d-masks.html
/// [ref:bolya2019yolact]: https://arxiv.org/abs/1904.02689
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstanceMask {
    /// The frame's `[height, width]`: the model input's, or the source
    /// image's.
    pub frame: [usize; 2],

    /// The span's top-left pixel in the frame, `[y, x]`.
    pub origin: [usize; 2],

    /// The span's pixels, at its `[height, width]`, within the frame.
    pub span: SourceMap<bool>,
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
            span: SourceMap::new([h, w], bits),
        }
    }

    /// Whether frame pixel `(y, x)` is set.
    pub fn get(
        &self,
        y: usize,
        x: usize,
    ) -> bool {
        let ([y0, x0], [h, w]) = (self.origin, self.span.size());
        (y0..y0 + h).contains(&y) && (x0..x0 + w).contains(&x) && self.span.get(y - y0, x - x0)
    }

    /// The set pixels' count.
    pub fn area(&self) -> usize {
        self.span.values().iter().filter(|&&b| b).count()
    }

    /// Whether no pixel is set.
    pub fn is_empty(&self) -> bool {
        !self.span.values().iter().any(|&b| b)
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
        let ([y0, x0], [h, w]) = (self.origin, self.span.size());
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
            span: SourceMap::new([sh, sw], bits),
        }
    }

    /// The mask's outlines, in its frame's pixel corners, `[x, y]`: every
    /// boundary between a set and an unset pixel (outside the frame counts as
    /// unset), as closed loops, each with its set pixels on its right (an
    /// object's outer boundary runs clockwise on screen; a hole's,
    /// anticlockwise). Two set pixels touching only at a corner share a loop,
    /// as 8-connected. A loop's vertices are its corners: where it turns; its
    /// last vertex joins its first.
    ///
    /// Filling the loops by the nonzero winding rule gives back the mask
    /// exactly.
    pub fn outlines(&self) -> Vec<Vec<[usize; 2]>> {
        // The directed edges, each from a corner, by the direction it runs:
        // 0 right, 1 down, 2 left, 3 up (y grows down).
        const STEP: [[i64; 2]; 4] = [[1, 0], [0, 1], [-1, 0], [0, -1]];
        let mut edges: BTreeMap<[usize; 2], Vec<usize>> = BTreeMap::new();
        let ([y0, x0], [h, w]) = (self.origin, self.span.size());
        let set = |y: i64, x: i64| y >= 0 && x >= 0 && self.get(y as usize, x as usize);
        for y in y0..y0 + h {
            for x in x0..x0 + w {
                if !self.get(y, x) {
                    continue;
                }
                let (yi, xi) = (y as i64, x as i64);
                // Each side open to an unset neighbour, run with the pixel on
                // the right: top rightward, right side down, bottom leftward,
                // left side up.
                for (open, from, dir) in [
                    (!set(yi - 1, xi), [x, y], 0),
                    (!set(yi, xi + 1), [x + 1, y], 1),
                    (!set(yi + 1, xi), [x + 1, y + 1], 2),
                    (!set(yi, xi - 1), [x, y + 1], 3),
                ] {
                    if open {
                        edges.entry(from).or_default().push(dir);
                    }
                }
            }
        }
        let mut loops = Vec::new();
        // Each loop starts at the least corner left (its leftmost, then
        // topmost): an extreme corner of a closed rectilinear loop, so a turn,
        // and no corner two edges leave.
        while let Some((&start, dirs)) = edges.iter().next() {
            let mut dir = dirs[0];
            let mut at = start;
            let mut corners = Vec::new();
            let mut last = None;
            loop {
                // Take `dir` from `at`.
                let out = edges
                    .get_mut(&at)
                    .expect("an edge leaves each corner reached");
                let i = out.iter().position(|&d| d == dir).expect("the edge chosen");
                out.swap_remove(i);
                if out.is_empty() {
                    edges.remove(&at);
                }
                if last != Some(dir) {
                    corners.push(at);
                }
                last = Some(dir);
                let [dx, dy] = STEP[dir];
                at = [(at[0] as i64 + dx) as usize, (at[1] as i64 + dy) as usize];
                // Where two edges leave (two pixels touching at a corner),
                // turn left: the loop keeps the two together.
                match edges.get(&at) {
                    None => break,
                    Some(out) => {
                        let left = (dir + 3) % 4;
                        dir = if out.contains(&left) {
                            left
                        } else if out.contains(&dir) {
                            dir
                        } else {
                            (dir + 1) % 4
                        };
                    }
                }
            }
            loops.push(corners);
        }
        loops
    }

    /// Sets `map`'s pixels to `value` where the mask is set; `map` is the
    /// frame's size.
    ///
    /// # Panics
    /// For a `map` of another size than the frame.
    pub fn paint<P: Copy>(
        &self,
        map: &mut SourceMap<P>,
        value: P,
    ) {
        assert_eq!(map.size(), self.frame, "a map of the mask's frame");
        let ([y0, x0], width) = (self.origin, self.frame[1]);
        let pixels = map.values_mut();
        for (row, bits) in self.span.rows().enumerate() {
            for (col, &bit) in bits.iter().enumerate() {
                if bit {
                    pixels[(y0 + row) * width + x0 + col] = value;
                }
            }
        }
    }

    /// One image's masks, best first, as a label map of `frame` (their
    /// shared frame): 0 where no mask is set, `i + 1` where mask `i` is, the
    /// better (the lower `i`) where two overlap: a 16-bit map, whose levels
    /// are an image under the `images` feature's renderings.
    ///
    /// # Panics
    /// For a mask of another frame; for more masks than a `u16` labels.
    pub fn label_map(
        frame: [usize; 2],
        masks: &[&InstanceMask],
    ) -> SourceMap<u16> {
        let labels = u16::try_from(masks.len()).expect("at most 65535 masks");
        let mut map = SourceMap::new(frame, vec![0; frame[0] * frame[1]]);
        // The worst first, so the better of two overlapping is painted last.
        for (mask, label) in masks.iter().zip(1..=labels).rev() {
            mask.paint(&mut map, label);
        }
        map
    }

    /// The mask over its whole frame: a map of the frame's size.
    pub fn to_dense(&self) -> SourceMap<bool> {
        let [height, width] = self.frame;
        let pixels = (0..height)
            .flat_map(|y| (0..width).map(move |x| (y, x)))
            .map(|(y, x)| self.get(y, x))
            .collect();
        SourceMap::new(self.frame, pixels)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A mask of a 4x5 frame: a 2x3 span at `(1, 1)`, its pixels `bits`.
    fn framed(bits: [bool; 6]) -> InstanceMask {
        InstanceMask {
            frame: [4, 5],
            origin: [1, 1],
            span: SourceMap::new([2, 3], bits.to_vec()),
        }
    }

    /// A mask paints its span's set pixels at its origin in its frame; a
    /// label map paints the worst first, leaving the better on top where two
    /// overlap.
    #[test]
    fn test_paint_and_label_map() {
        let a = framed([true, true, false, false, true, true]);
        let b = framed([true, false, true, true, true, false]);
        let mut map = SourceMap::new([4, 5], vec![0u8; 20]);
        a.paint(&mut map, 255);
        assert_eq!(
            map.values(),
            [
                0, 0, 0, 0, 0, //
                0, 255, 255, 0, 0, //
                0, 0, 255, 255, 0, //
                0, 0, 0, 0, 0,
            ]
        );
        assert_eq!(map, a.to_dense().map_values(|&set| u8::from(set) * 255));
        assert_eq!(
            InstanceMask::label_map([4, 5], &[&a, &b]).values(),
            [
                0, 0, 0, 0, 0, //
                0, 1, 1, 2, 0, //
                0, 2, 1, 1, 0, //
                0, 0, 0, 0, 0,
            ]
        );
        assert_eq!(
            InstanceMask::label_map([2, 3], &[]),
            SourceMap::new([2, 3], vec![0; 6])
        );
    }

    /// A map of another size than the frame is refused.
    #[test]
    #[should_panic(expected = "a map of the mask's frame")]
    fn test_paint_refuses_another_size() {
        framed([true; 6]).paint(&mut SourceMap::new([4, 4], vec![0u8; 16]), 1);
    }

    /// A box's span is its pixels `x1 <= x < x2`, `y1 <= y < y2` clipped to
    /// the input; the dense mask round-trips, cut to the span.
    #[test]
    fn test_span_and_round_trip() {
        let input = [4, 5];
        let dense: Vec<bool> = (0..20).map(|i| i % 3 != 0).collect();

        let mask = InstanceMask::from_dense(&dense, input, [1.2, 0.0, 4.0, 2.5]);
        // Columns 2, 3 (`1.2 <= x < 4`); rows 0, 1, 2 (`0 <= y < 2.5`).
        assert_eq!((mask.origin, mask.span.size()), ([0, 2], [3, 2]));
        for y in 0..4 {
            for x in 0..5 {
                let inside = (2..4).contains(&x) && y < 3;
                assert_eq!(mask.get(y, x), inside && dense[y * 5 + x], "({y}, {x})");
            }
        }
        assert_eq!(
            mask.to_dense().values().iter().filter(|&&b| b).count(),
            mask.area()
        );

        let whole = InstanceMask::from_dense(&dense, input, [-3.0, -1.0, 9.0, 7.0]);
        assert_eq!((whole.origin, whole.span.size()), ([0, 0], [4, 5]));
        assert_eq!(whole.to_dense(), SourceMap::new(input, dense.clone()));

        let empty = InstanceMask::from_dense(&dense, input, [3.0, 1.0, 3.0, 3.0]);
        assert_eq!(empty.span.size(), [2, 0]);
        assert!(empty.is_empty());
        assert_eq!(empty.to_dense().values(), vec![false; 20]);
    }

    /// Whether pixel `(y, x)`'s centre is inside `loops` by the nonzero
    /// winding rule: the signed count of the loops' vertical edges to its
    /// right, down counting one way and up the other.
    fn inside(
        loops: &[Vec<[usize; 2]>],
        y: usize,
        x: usize,
    ) -> bool {
        let (cy, cx) = (y as f64 + 0.5, x as f64 + 0.5);
        let mut winding = 0i64;
        for corners in loops {
            for (i, &[ax, ay]) in corners.iter().enumerate() {
                let [bx, by] = corners[(i + 1) % corners.len()];
                if ax == bx && (ax as f64) > cx {
                    let (lo, hi) = (ay.min(by) as f64, ay.max(by) as f64);
                    if lo < cy && cy < hi {
                        winding += if by > ay { 1 } else { -1 };
                    }
                }
            }
        }
        winding != 0
    }

    /// A single pixel is one clockwise square; a ring is an outer loop and a
    /// hole; two pixels touching at a corner share one loop; and on seeded
    /// masks the loops fill back to the mask, vertices only where they turn.
    #[test]
    fn test_outlines() {
        let one = InstanceMask::from_dense(
            &(0..12).map(|i| i == 5).collect::<Vec<_>>(),
            [3, 4],
            [0.0, 0.0, 4.0, 3.0],
        );
        assert_eq!(one.outlines(), vec![vec![[1, 1], [2, 1], [2, 2], [1, 2]]]);

        let ring: Vec<bool> = (0..25)
            .map(|i| {
                let (y, x) = (i / 5, i % 5);
                (1..4).contains(&y) && (1..4).contains(&x) && (y, x) != (2, 2)
            })
            .collect();
        let ring = InstanceMask::from_dense(&ring, [5, 5], [0.0, 0.0, 5.0, 5.0]);
        let loops = ring.outlines();
        assert_eq!(loops.len(), 2, "{loops:?}");
        assert!(loops.iter().all(|l| l.len() == 4));

        let diagonal = InstanceMask::from_dense(
            &(0..9).map(|i| i == 0 || i == 4).collect::<Vec<_>>(),
            [3, 3],
            [0.0, 0.0, 3.0, 3.0],
        );
        assert_eq!(diagonal.outlines().len(), 1, "8-connected: one loop");

        for seed in 0..20u64 {
            let mut state = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let dense: Vec<bool> = (0..9 * 11)
                .map(|_| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    (state >> 33) % 5 < 2
                })
                .collect();
            let mask = InstanceMask::from_dense(&dense, [9, 11], [1.0, 0.5, 10.2, 8.0]);
            let loops = mask.outlines();
            for y in 0..9 {
                for x in 0..11 {
                    assert_eq!(
                        inside(&loops, y, x),
                        mask.get(y, x),
                        "seed {seed} ({y}, {x})"
                    );
                }
            }
            for corners in &loops {
                for (i, &[ax, ay]) in corners.iter().enumerate() {
                    let [bx, by] = corners[(i + 1) % corners.len()];
                    let [cx, cy] = corners[(i + 2) % corners.len()];
                    assert!(ax == bx || ay == by, "axis-aligned");
                    let straight = (ax == bx && bx == cx) || (ay == by && by == cy);
                    assert!(!straight, "seed {seed}: {:?} is no turn", [bx, by]);
                }
            }
        }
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
