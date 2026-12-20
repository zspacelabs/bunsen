//! The depth map files the depth runs write, and a map's summary.

use std::path::Path;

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
    ImageBuffer,
    Luma,
    RgbImage,
};
use serde::Serialize;

use crate::images::output::{
    write_f32_safetensors,
    write_png,
};

/// A depth map file a depth run writes.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DepthOutput {
    /// A 16-bit greyscale PNG over the map's depth range.
    Png16,

    /// The depths as the model gives them, as safetensors.
    Raw,

    /// A colour preview.
    Color,
}

impl DepthOutput {
    /// The file's suffix, after the image's or frame's name:
    /// `.depth.png`, `.depth.safetensors` or `.depth.color.png`.
    pub fn suffix(self) -> &'static str {
        match self {
            Self::Png16 => ".depth.png",
            Self::Raw => ".depth.safetensors",
            Self::Color => ".depth.color.png",
        }
    }

    /// Writes `map`, of the model's `kind`, at `path` as this file: `png16`
    /// and `color` over the `summary`'s range, near dark in the one and
    /// bright in the other for every kind; `raw` as the f32 tensor `depth`
    /// (`[height, width]`), its metadata `metadata` (what the map is of),
    /// then the `kind` and, for a kind with one, the `unit`.
    ///
    /// # Errors
    /// The encoding's and the write's.
    pub fn try_write(
        self,
        path: &Path,
        map: &DepthMap,
        summary: &DepthSummary,
        kind: DepthKind,
        metadata: &[(&str, String)],
    ) -> BunsenResult<()> {
        match self {
            Self::Png16 => write_png(png16_levels(map, summary, kind), path),
            Self::Raw => {
                let mut metadata = metadata.to_vec();
                metadata.push(("kind", kind.name().to_string()));
                metadata.extend(kind.unit().map(|unit| ("unit", unit.to_string())));
                write_f32_safetensors(path, "depth", map.size().to_vec(), map.values(), &metadata)
            }
            Self::Color => write_png(
                depth_color_preview(map, [summary.least, summary.greatest], kind),
                path,
            ),
        }
    }
}

/// A depth map's depths, of the model's kind.
#[derive(Debug, Serialize, PartialEq)]
pub struct DepthSummary {
    /// The least: the nearest metric depth, a `png16` map's 0; the farthest
    /// inverse depth, its 65535.
    pub least: f32,

    /// The greatest: the farthest metric depth, a `png16` map's 65535; the
    /// nearest inverse depth, its 0.
    pub greatest: f32,

    /// The mean.
    pub mean: f32,

    /// The median: the middle depth (the upper of the two middle ones for an
    /// even count).
    pub median: f32,
}

impl DepthSummary {
    /// `map`'s summary.
    ///
    /// # Errors
    /// [`Constraint`](bunsen::errors::BunsenErrorCategory::Constraint) for an
    /// empty map.
    pub fn try_of(map: &DepthMap) -> BunsenResult<Self> {
        let (Some([least, greatest]), Some(mean)) = (map.range(), map.mean()) else {
            return Err(BunsenError::constraint("an empty depth map"));
        };
        let mut sorted = map.values().to_vec();
        let middle = sorted.len() / 2;
        let (_, median, _) = sorted.select_nth_unstable_by(middle, f32::total_cmp);
        Ok(Self {
            least,
            greatest,
            mean: mean as f32,
            median: *median,
        })
    }
}

/// `map`'s 16-bit levels over the `summary`'s range, near dark: a metric
/// depth's least 0, an inverse depth's greatest 0 (its values negated), so
/// the level grows with distance for every kind.
fn png16_levels(
    map: &DepthMap,
    summary: &DepthSummary,
    kind: DepthKind,
) -> ImageBuffer<Luma<u16>, Vec<u16>> {
    if kind.near_is_large() {
        map.map_values(|v| -v)
            .to_luma16_over([-summary.greatest, -summary.least])
    } else {
        map.to_luma16_over([summary.least, summary.greatest])
    }
}

/// `map`'s colour preview over its depth `range` (`[least, greatest]`, of
/// the model's `kind`), near bright and warm, far dark and cool: an inverse
/// depth's values as they are, a metric depth's inverses. `--maps color`'s
/// files, and `video depth live`'s view.
pub fn depth_color_preview(
    map: &DepthMap,
    [least, greatest]: [f32; 2],
    kind: DepthKind,
) -> RgbImage {
    if kind.near_is_large() {
        map.to_ramp_rgb([least, greatest])
    } else {
        let inverse = map.map_values(|d| d.recip());
        inverse.to_ramp_rgb([greatest.recip(), least.recip()])
    }
}

#[cfg(test)]
mod tests {
    use bunsen::kits::images::support::rendering::ramp_color;

    use super::*;

    /// A 2x3 map, 1 to 4 metres.
    fn map() -> DepthMap {
        DepthMap::new([2, 3], vec![1.0, 2.0, 4.0, 2.0, 1.0, 3.0])
    }

    /// The range, the mean, and the upper middle depth.
    #[test]
    fn test_summary_of() {
        assert_eq!(
            DepthSummary::try_of(&map()).unwrap(),
            DepthSummary {
                least: 1.0,
                greatest: 4.0,
                mean: 13.0 / 6.0,
                median: 2.0,
            }
        );
        let empty = DepthMap::new([0, 0], vec![]);
        assert!(DepthSummary::try_of(&empty).is_err());
    }

    /// The written files read back: the 16-bit PNG's levels, the raw depths
    /// in metres with the map's metadata, the kind and the unit.
    #[test]
    fn test_map_files_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let m = map();
        let summary = DepthSummary::try_of(&m).unwrap();
        let write = |output: DepthOutput| {
            let path = dir.path().join(format!("m{}", output.suffix()));
            output
                .try_write(
                    &path,
                    &m,
                    &summary,
                    DepthKind::Metric,
                    &[("image", "m.jpg".into())],
                )
                .unwrap();
            path
        };
        let png = write(DepthOutput::Png16);
        assert_eq!(png, dir.path().join("m.depth.png"));
        assert_eq!(
            image::open(&png).unwrap().into_luma16().into_raw(),
            vec![0, 21845, 65535, 21845, 0, 43690]
        );
        let raw = write(DepthOutput::Raw);
        let bytes = std::fs::read(&raw).unwrap();
        let (_, header) = safetensors::SafeTensors::read_metadata(&bytes).unwrap();
        let metadata = header.metadata().as_ref().unwrap();
        assert_eq!(
            (
                metadata["image"].as_str(),
                metadata["kind"].as_str(),
                metadata["unit"].as_str()
            ),
            ("m.jpg", "metric", "m")
        );
        let file = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        let depth = file.tensor("depth").unwrap();
        assert_eq!(depth.shape(), [2, 3]);
        let values: Vec<f32> = depth
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        assert_eq!(values, m.values());
        let color = write(DepthOutput::Color);
        assert_eq!(
            image::open(&color).unwrap().into_rgb8().dimensions(),
            (3, 2)
        );
    }

    /// Near is dark in a `png16` map, and bright in a preview, for both
    /// kinds: a metric map's least depth and an inverse map's greatest
    /// inverse depth are 0 and the warm end. The same scene as inverse
    /// depths (`1 / d`) keeps each pixel's order: farther is a higher level.
    #[test]
    fn test_near_is_dark_for_every_kind() {
        let metric = map();
        let inverse = metric.map_values(|d| d.recip());
        let levels = |m: &DepthMap, kind| {
            let summary = DepthSummary::try_of(m).unwrap();
            png16_levels(m, &summary, kind).into_raw()
        };
        assert_eq!(
            levels(&metric, DepthKind::Metric),
            vec![0, 21845, 65535, 21845, 0, 43690]
        );
        let flipped = levels(&inverse, DepthKind::RelativeInverse);
        assert_eq!(
            (flipped[0], flipped[4], flipped[2]),
            (0, 0, 65535),
            "{flipped:?}"
        );
        let order = |v: &[u16]| {
            let mut idx: Vec<usize> = (0..v.len()).collect();
            idx.sort_by_key(|&i| (v[i], i));
            idx
        };
        assert_eq!(order(&flipped), order(&levels(&metric, DepthKind::Metric)));

        let warm = ramp_color(1.0);
        for (m, kind) in [
            (&metric, DepthKind::Metric),
            (&inverse, DepthKind::RelativeInverse),
        ] {
            let preview = depth_color_preview(m, m.range().unwrap(), kind);
            assert_eq!(preview.get_pixel(0, 0).0, warm, "{kind:?}");
            assert_ne!(preview.get_pixel(2, 0).0, warm, "{kind:?}");
        }
    }
}
