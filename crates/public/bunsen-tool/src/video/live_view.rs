//! [`LiveDepthView`]: what `video depth live`'s window shows.

use bunsen::{
    errors::{
        BunsenError,
        BunsenResult,
    },
    kits::images::{
        depth::driver::DepthMap,
        support::card::DepthKind,
    },
};
use image::{
    GenericImage,
    RgbImage,
};
use serde::Serialize;

use crate::images::depth_color_preview;

/// What `video depth live`'s window shows of each frame.
#[derive(clap::ValueEnum, Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LiveDepthView {
    /// The depth alone, in colour.
    #[default]
    Depth,

    /// The camera's frame, and its depth beside it in colour.
    Dual,
}

impl LiveDepthView {
    /// Whether the view shows the camera's frames: a run keeps each frame
    /// until its depth map comes out.
    pub fn shows_frames(self) -> bool {
        self == Self::Dual
    }

    /// The `[height, width]` of the picture of a frame of `size`: the frame
    /// and its depth side by side, or the depth alone.
    pub fn size(
        self,
        [height, width]: [usize; 2],
    ) -> [usize; 2] {
        match self {
            Self::Dual => [height, 2 * width],
            Self::Depth => [height, width],
        }
    }

    /// The picture of `map`, of the model's `kind`, and for
    /// [`Dual`](Self::Dual) of the `frame` it is of: the depth in colour
    /// over the map's own range ([`depth_color_preview`], as `--maps color`
    /// writes it), near bright and warm; beside the frame, on its right
    /// ([`side_by_side`]).
    ///
    /// # Errors
    /// - [`Constraint`](bunsen::errors::BunsenErrorCategory::Constraint) for an
    ///   empty map;
    /// - [`Invariant`](bunsen::errors::BunsenErrorCategory::Invariant) for
    ///   [`Dual`](Self::Dual) with no `frame`.
    pub fn try_compose(
        self,
        frame: Option<&RgbImage>,
        map: &DepthMap,
        kind: DepthKind,
    ) -> BunsenResult<RgbImage> {
        let range = map
            .range()
            .ok_or_else(|| BunsenError::constraint("an empty depth map"))?;
        let depth = depth_color_preview(map, range, kind);
        match self {
            Self::Depth => Ok(depth),
            Self::Dual => {
                let frame = frame.ok_or_else(|| {
                    BunsenError::invariant("a depth map with no camera frame to show it beside")
                })?;
                Ok(side_by_side(frame, &depth))
            }
        }
    }
}

/// `left` and `right` side by side: as wide as both, as tall as the taller,
/// each at the top, black below the shorter.
pub fn side_by_side(
    left: &RgbImage,
    right: &RgbImage,
) -> RgbImage {
    let mut picture = RgbImage::new(
        left.width() + right.width(),
        left.height().max(right.height()),
    );
    picture
        .copy_from(left, 0, 0)
        .expect("the picture holds the left image");
    picture
        .copy_from(right, left.width(), 0)
        .expect("the picture holds the right image");
    picture
}

#[cfg(test)]
mod tests {
    use bunsen::errors::testing::ErrorMatcher;
    use clap::ValueEnum;
    use image::Rgb;

    use super::*;

    /// An image of `[height, width]` of one colour.
    fn filled(
        [height, width]: [u32; 2],
        color: [u8; 3],
    ) -> RgbImage {
        RgbImage::from_pixel(width, height, Rgb(color))
    }

    /// Side by side: the width of both, the height of the taller, the left at
    /// 0, the right after it, black under the shorter; odd sides too.
    #[test]
    fn test_side_by_side() {
        let red = [255, 0, 0];
        let blue = [0, 0, 255];
        for ([lh, lw], [rh, rw]) in [
            ([4, 6], [4, 6]),
            ([3, 5], [3, 5]),
            ([5, 3], [2, 7]),
            ([1, 1], [3, 1]),
        ] {
            let picture = side_by_side(&filled([lh, lw], red), &filled([rh, rw], blue));
            assert_eq!(picture.dimensions(), (lw + rw, lh.max(rh)));
            for (x, y, pixel) in picture.enumerate_pixels() {
                let expected = if x < lw {
                    if y < lh { red } else { [0; 3] }
                } else if y < rh {
                    blue
                } else {
                    [0; 3]
                };
                assert_eq!(pixel.0, expected, "({x}, {y}) of {lw}x{lh} | {rw}x{rh}");
            }
        }
    }

    /// The views' sizes, and names as `--view` takes them.
    #[test]
    fn test_view_sizes_and_names() {
        assert_eq!(LiveDepthView::Dual.size([480, 640]), [480, 1280]);
        assert_eq!(LiveDepthView::Depth.size([481, 641]), [481, 641]);
        assert!(LiveDepthView::Dual.shows_frames());
        assert!(!LiveDepthView::Depth.shows_frames());
        let names: Vec<String> = LiveDepthView::value_variants()
            .iter()
            .map(|v| v.to_possible_value().unwrap().get_name().to_string())
            .collect();
        assert_eq!(names, ["depth", "dual"]);
        assert_eq!(LiveDepthView::default(), LiveDepthView::Depth);
    }

    /// A view's picture: the colour preview alone, or beside the frame; the
    /// near end bright for both kinds; a dual view with no frame, and an
    /// empty map, refused.
    #[test]
    fn test_compose() {
        // 3x5, odd sides: depth 1 to 15 metres.
        let map = DepthMap::new([3, 5], (1..=15).map(|v| v as f32).collect());
        let frame = filled([3, 5], [9, 9, 9]);
        let depth = LiveDepthView::Depth
            .try_compose(None, &map, DepthKind::Metric)
            .unwrap();
        assert_eq!(depth.dimensions(), (5, 3));
        assert_eq!(
            depth,
            depth_color_preview(&map, [1.0, 15.0], DepthKind::Metric)
        );
        let dual = LiveDepthView::Dual
            .try_compose(Some(&frame), &map, DepthKind::Metric)
            .unwrap();
        assert_eq!(dual, side_by_side(&frame, &depth));

        ErrorMatcher::invariant().assert_err(&LiveDepthView::Dual.try_compose(
            None,
            &map,
            DepthKind::Metric,
        ));
        ErrorMatcher::constraint().assert_err(&LiveDepthView::Depth.try_compose(
            None,
            &DepthMap::new([0, 0], vec![]),
            DepthKind::Metric,
        ));
    }
}
