//! A clip's windows of depth maps, stitched into one depth per frame.

use alloc::{
    format,
    vec::Vec,
};

use num_traits::{
    AsPrimitive,
    Float,
};

use super::VideoDepthConfig;
use crate::{
    errors::{
        BunsenResult,
        ConstraintError,
        WithOkOrPanic,
    },
    kits::images::support::{
        card::DepthKind,
        source_map::SourceMap,
    },
};

/// A clip's windows of depth maps, stitched into one depth map per frame, as
/// Video Depth Anything's `infer_video_depth` stitches them
/// ([`VideoDepthConfig`] its schedule): the model's maps alone, at the
/// source's size, one window at a time; no model, no inputs.
///
/// Of each window but the first, for a relative [`DepthKind`]:
/// 1. the scale and shift that best map its first `align` maps (the re-fed
///    keyframes) onto the reference (least squares over every pixel, sums in
///    `f64`); a [`Metric`](DepthKind::Metric) model's maps keep theirs (scale
///    1, shift 0);
/// 2. every map from the `align`-th on scaled, shifted, and clamped at 0;
/// 3. the previous window's last `blend` frames blended linearly into its
///    `align..overlap` maps (the same frames, re-fed): the weight of the later
///    window's rising from 0 to 1;
/// 4. the reference becomes the first window's first keyframe, then this
///    window's other align keyframes, scaled, shifted and clamped.
///
/// The first window's maps are taken as they are, and its align keyframes
/// are the first reference.
///
/// A frame is final once no later window blends it: each window but the
/// last leaves its last `blend` frames waiting for the next
/// ([`take_tail`](Self::take_tail)). Window `w` makes final the frames from
/// `w · step + align` (0 for the first) to `w · step + frames - blend`,
/// `step` the config's [`step`](VideoDepthConfig::step); together, each
/// frame once, in order.
///
/// `T` is the maps' float: `f32` for a driver's depth maps, `f64` for a
/// check at full precision; each map's arithmetic is in `T`, as upstream's
/// is in its maps' float.
#[derive(Debug, Clone)]
pub struct VideoDepthStitcher<T> {
    frames: usize,
    keyframes: Vec<usize>,
    blend: usize,
    aligns: bool,
    windows: usize,
    size: [usize; 2],
    reference: Vec<SourceMap<T>>,
    tail: Vec<SourceMap<T>>,
}

/// The stitcher's name, in its errors.
const OWNER: &str = "VideoDepthStitcher";

impl<T> VideoDepthStitcher<T>
where
    T: Float + AsPrimitive<f64>,
    f64: AsPrimitive<T>,
{
    /// A stitcher of windows of `frames` maps by `config`'s schedule, of a
    /// model of `kind` depth: aligning each window on the last unless the
    /// kind is [`Metric`](DepthKind::Metric).
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Errors
    ///
    /// [`VideoDepthConfig::try_validate`]'s.
    pub fn try_new(
        config: &VideoDepthConfig,
        frames: usize,
        kind: DepthKind,
    ) -> BunsenResult<Self> {
        config.try_validate(frames)?;
        let aligns = match kind {
            DepthKind::Metric => false,
            DepthKind::RelativeInverse => true,
        };
        Ok(Self {
            frames,
            keyframes: config.keyframes.clone(),
            blend: config.blend,
            aligns,
            windows: 0,
            size: [0, 0],
            reference: Vec::new(),
            tail: Vec::new(),
        })
    }

    /// A stitcher, as [`try_new`](Self::try_new).
    ///
    /// # Panics
    ///
    /// With [`try_new`](Self::try_new)'s error report.
    pub fn new(
        config: &VideoDepthConfig,
        frames: usize,
        kind: DepthKind,
    ) -> Self {
        Self::try_new(config, frames, kind).ok_or_panic()
    }

    /// The windows stitched so far.
    pub fn windows(&self) -> usize {
        self.windows
    }

    /// Whether the stitcher aligns each window on the last (a relative
    /// model's).
    pub fn aligns(&self) -> bool {
        self.aligns
    }

    /// Stitches the next window's maps on: the frames final now, in order.
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Arguments
    ///
    /// - `maps`: the window's depth maps, one per frame of the window, in
    ///   order, at the source's size.
    ///
    /// # Returns
    ///
    /// The frames final now: the first window's but its last `blend`; each
    /// later window's, the last window's blended frames, then its own new
    /// ones but its last `blend`.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), a
    /// [`ConstraintError`] on `maps`, for other than one map per frame of
    /// the window, or a map of another size than the clip's first.
    pub fn try_push_window(
        &mut self,
        maps: Vec<SourceMap<T>>,
    ) -> BunsenResult<Vec<SourceMap<T>>> {
        if maps.len() != self.frames {
            return Err(ConstraintError::custom(
                OWNER,
                "maps",
                format!("a window of {} maps, not {}", self.frames, maps.len()),
            )
            .into());
        }
        if self.windows == 0 {
            self.size = maps[0].size();
        }
        if let Some((i, map)) = maps.iter().enumerate().find(|(_, m)| m.size() != self.size) {
            return Err(ConstraintError::custom(
                OWNER,
                format!("maps[{i}]"),
                format!(
                    "a clip's maps share one size: {:?}, not {:?}",
                    self.size,
                    map.size()
                ),
            )
            .into());
        }
        let align = self.keyframes.len() - self.blend;
        let overlap = self.keyframes.len();
        let held = self.frames - self.blend;
        self.windows += 1;

        if self.windows == 1 {
            self.reference = self.keyframes[..align]
                .iter()
                .map(|&k| maps[k].clone())
                .collect();
            let mut finals = maps;
            self.tail = finals.split_off(held);
            return Ok(finals);
        }

        let (scale, shift) = if self.aligns {
            least_squares_scale_and_shift(&maps[..align], &self.reference)
        } else {
            (1.0, 0.0)
        };
        let (scale, shift): (T, T) = (scale.as_(), shift.as_());
        let rescale = |map: &SourceMap<T>| {
            map.map_values(|&v| {
                let x = v * scale + shift;
                if x < T::zero() { T::zero() } else { x }
            })
        };

        let reference = self.keyframes[1..align]
            .iter()
            .map(|&k| rescale(&maps[k]))
            .collect::<Vec<_>>();
        self.reference.truncate(1);
        self.reference.extend(reference);

        let step = 1.0 / (self.blend - 1) as f64;
        let mut finals: Vec<SourceMap<T>> = self
            .tail
            .drain(..)
            .zip(&maps[align..overlap])
            .enumerate()
            .map(|(i, (pre, post))| {
                let w = match i {
                    0 => 0.0,
                    i if i == self.blend - 1 => 1.0,
                    i => i as f64 * step,
                };
                let (keep, take): (T, T) = ((1.0 - w).as_(), w.as_());
                let post = rescale(post);
                let values = pre
                    .values()
                    .iter()
                    .zip(post.values())
                    .map(|(&a, &b)| a * keep + b * take)
                    .collect();
                SourceMap::new(pre.size(), values)
            })
            .collect();
        finals.extend(maps[overlap..held].iter().map(rescale));
        self.tail = maps[held..].iter().map(rescale).collect();
        Ok(finals)
    }

    /// Stitches the next window's maps on, as
    /// [`try_push_window`](Self::try_push_window).
    ///
    /// # Panics
    ///
    /// With [`try_push_window`](Self::try_push_window)'s error report.
    pub fn push_window(
        &mut self,
        maps: Vec<SourceMap<T>>,
    ) -> Vec<SourceMap<T>> {
        self.try_push_window(maps).ok_or_panic()
    }

    /// The last window's last `blend` frames, taken: final when the clip
    /// ends with that window (no window blends them). A windowed driver's
    /// are the last window's fill, past the clip's end.
    pub fn take_tail(&mut self) -> Vec<SourceMap<T>> {
        core::mem::take(&mut self.tail)
    }
}

/// The scale and shift that best map `prediction` onto `target`, pixel for
/// pixel over all the maps: least squares, the sums in `f64`, as Video Depth
/// Anything's `compute_scale_and_shift` (with every pixel in its mask). A
/// singular system (every predicted pixel the same) gives scale 1, shift 0.
fn least_squares_scale_and_shift<T: AsPrimitive<f64>>(
    prediction: &[SourceMap<T>],
    target: &[SourceMap<T>],
) -> (f64, f64) {
    let [mut a_00, mut a_01, mut a_11, mut b_0, mut b_1] = [0.0f64; 5];
    for (p, t) in prediction.iter().zip(target) {
        for (&p, &t) in p.values().iter().zip(t.values()) {
            let (p, t): (f64, f64) = (p.as_(), t.as_());
            a_00 += p * p;
            a_01 += p;
            a_11 += 1.0;
            b_0 += p * t;
            b_1 += t;
        }
    }
    let det = a_00 * a_11 - a_01 * a_01;
    if det == 0.0 {
        return (1.0, 0.0);
    }
    (
        (a_11 * b_0 - a_01 * b_1) / det,
        (-a_01 * b_0 + a_00 * b_1) / det,
    )
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;
    use crate::errors::testing::ErrorMatcher;

    /// A window of 6 maps under a 3-keyframe schedule: 1 to align on, 2
    /// blended, a step of 3.
    fn small() -> VideoDepthConfig {
        VideoDepthConfig::new()
            .with_keyframes(vec![0, 4, 5])
            .with_blend(2)
    }

    /// `1x2` maps of the given values, one per frame.
    fn maps(values: &[[f64; 2]]) -> Vec<SourceMap<f64>> {
        values
            .iter()
            .map(|v| SourceMap::new([1, 2], v.to_vec()))
            .collect()
    }

    /// The least-squares fit recovers an exact affine map, and a flat
    /// prediction is singular: scale 1, shift 0.
    #[test]
    fn test_least_squares() {
        let p = maps(&[[1.0, 2.0], [3.0, 5.0]]);
        let t = maps(&[[2.5, 4.5], [6.5, 10.5]]);
        let (s, t0) = least_squares_scale_and_shift(&p, &t);
        assert!((s - 2.0).abs() < 1e-12 && (t0 - 0.5).abs() < 1e-12);
        let flat = maps(&[[1.0, 1.0]]);
        assert_eq!(
            least_squares_scale_and_shift(&flat, &maps(&[[3.0, 4.0]])),
            (1.0, 0.0)
        );
    }

    /// Two windows of a small schedule, by hand: the first's first 4 final,
    /// then the second scaled onto the reference, blended, clamped.
    #[test]
    fn test_two_windows_by_hand() {
        let mut stitcher = VideoDepthStitcher::new(&small(), 6, DepthKind::RelativeInverse);
        assert!(stitcher.aligns());
        let first = maps(&[
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
            [7.0, 8.0],
            [9.0, 10.0],
            [11.0, 12.0],
        ]);
        let out = stitcher.push_window(first.clone());
        assert_eq!(out, first[..4].to_vec());
        // The second window: twice the first's scale, less 1; its first map
        // is frame 0 re-fed, so the fit is exact (scale 0.5, shift 0.5).
        let second = maps(&[
            [1.0, 3.0],
            [17.0, 19.0],
            [21.0, 23.0],
            [-3.0, 1.0],
            [25.0, 27.0],
            [29.0, 31.0],
        ]);
        let out = stitcher.push_window(second);
        let fit = |v: f64| (v * 0.5 + 0.5).max(0.0);
        // Frames 4, 5 blended: weights 0 then 1 on the later window.
        assert_eq!(
            out,
            maps(&[[9.0, 10.0], [fit(21.0), fit(23.0)], [fit(-3.0), fit(1.0)],])
        );
        assert_eq!(out[2].values()[0], 0.0, "clamped at 0");
        assert_eq!(stitcher.windows(), 2);
        assert_eq!(
            stitcher.take_tail(),
            maps(&[[fit(25.0), fit(27.0)], [fit(29.0), fit(31.0)]])
        );
        assert!(stitcher.take_tail().is_empty());
    }

    /// A metric model's windows keep their scale; the blend still runs.
    #[test]
    fn test_metric_keeps_scale() {
        let mut stitcher = VideoDepthStitcher::new(&small(), 6, DepthKind::Metric);
        assert!(!stitcher.aligns());
        stitcher.push_window(maps(&[[1.0, 1.0]; 6]));
        let out = stitcher.push_window(maps(&[[3.0, 3.0]; 6]));
        assert_eq!(out, maps(&[[1.0, 1.0], [3.0, 3.0], [3.0, 3.0]]));
    }

    /// A window of the wrong count, or of maps of another size, is refused.
    #[test]
    fn test_push_refusals() {
        let mut stitcher = VideoDepthStitcher::new(&small(), 6, DepthKind::Metric);
        ErrorMatcher::constraint()
            .message_contains("a window of 6 maps, not 5")
            .assert_err(&stitcher.try_push_window(maps(&[[1.0, 1.0]; 5])));
        let mut mixed = maps(&[[1.0, 1.0]; 6]);
        mixed[3] = SourceMap::new([2, 1], vec![1.0, 1.0]);
        ErrorMatcher::constraint()
            .message_contains("maps[3]")
            .assert_err(&stitcher.try_push_window(mixed));
        ErrorMatcher::constraint().assert_err(&VideoDepthStitcher::<f32>::try_new(
            &small(),
            4,
            DepthKind::Metric,
        ));
    }
}
