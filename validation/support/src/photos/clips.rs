// The committed clip the video checks read, and its frames: extracted
// locally, checked against a fixture as a driver reads them.

use std::path::PathBuf;

use bunsen::{
    data::resources::ResourceCache,
    errors::{
        BunsenError,
        DigestMismatch,
        DigestOrigin,
    },
    kits::images::support::frames::ImageFrameSource,
};
use bunsen_fetch::sha256_of_bytes;
pub use bunsen_test_images::ClipFixture;

use super::PhotoFixtureLayout;

/// The clip every video fixture covers: a walk down a street, 50 frames of
/// 640x360 ([`bunsen_test_images::CALLE_MORELOS`]).
pub const CLIP: ClipFixture = bunsen_test_images::CALLE_MORELOS;

/// The SHA-256 of a frame's pixels: its `height x width x 3` 8-bit RGB
/// values, row-major (`numpy`'s `tobytes` of the frame's array).
pub fn frame_sha256(pixels: &[u8]) -> String {
    sha256_of_bytes(pixels)
}

impl PhotoFixtureLayout {
    /// Where `clip`'s frames are extracted, in `cache`'s data directory:
    /// `frame_0000.png` on, one per frame, made by the generator with
    /// `ffmpeg`; local, never committed. Named by the clip's stem and the
    /// first 16 hex digits of its SHA-256.
    pub fn frames_dir(
        &self,
        cache: &ResourceCache,
        clip: &ClipFixture,
    ) -> PathBuf {
        cache.disk().data_path(
            &["validation", self.area],
            format!("frames-{}-{}", clip.stem(), &clip.sha256[..16]),
        )
    }
}

/// `clip` as a fixture plan lists it: its stem, path, SHA-256, size and
/// frames, for the generator to read and check.
pub fn plan_clip(clip: &ClipFixture) -> serde_json::Value {
    serde_json::json!({
        "stem": clip.stem(),
        "path": clip.path(),
        "sha256": clip.sha256,
        "width": clip.width,
        "height": clip.height,
        "frames": clip.frames,
    })
}

/// A frame source whose frames are checked against a fixture's as they are
/// read: each frame's pixels' SHA-256 ([`frame_sha256`]) the fixture's for
/// its index, and no frame past the fixture's.
///
/// A frame that is not the fixture's is a
/// [`Mismatch`](bunsen::errors::BunsenErrorCategory::Mismatch) in its place,
/// with a [`DigestMismatch`] cause and `help`, so a driver reading the source
/// ends there.
pub struct CheckedFrames<S> {
    source: S,
    expected: Vec<String>,
    index: usize,
    help: String,
}

impl<S: ImageFrameSource> CheckedFrames<S> {
    /// `source`, its frames held to `expected`, in order; `help` says how to
    /// make the frames the fixture's.
    pub fn new(
        source: S,
        expected: Vec<String>,
        help: impl Into<String>,
    ) -> Self {
        Self {
            source,
            expected,
            index: 0,
            help: help.into(),
        }
    }

    /// The frames read so far.
    pub fn frames_read(&self) -> usize {
        self.index
    }
}

impl<S: ImageFrameSource> Iterator for CheckedFrames<S> {
    type Item = S::Item;

    fn next(&mut self) -> Option<Self::Item> {
        let item = self.source.next()?;
        let index = self.index;
        self.index += 1;
        let frame = match item {
            Ok(frame) => frame,
            Err(e) => return Some(Err(e)),
        };
        let found = frame_sha256(frame.as_raw());
        let error = match self.expected.get(index) {
            Some(expected) if *expected == found => return Some(Ok(frame)),
            Some(expected) => BunsenError::from(DigestMismatch::new(
                format!("frame {index}"),
                DigestOrigin::AtRest,
                expected,
                found,
            )),
            None => BunsenError::mismatch(format!(
                "frame {index}: the fixture has {} frames",
                self.expected.len()
            )),
        };
        Some(Err(error.with_help(self.help.clone())))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.source.size_hint()
    }
}

impl<S: ImageFrameSource> ImageFrameSource for CheckedFrames<S> {
    fn frames_left(&self) -> Option<usize> {
        self.source.frames_left()
    }

    fn frame_rate(&self) -> Option<f64> {
        self.source.frame_rate()
    }
}

#[cfg(test)]
mod tests {
    use bunsen::{
        errors::BunsenErrorCategory,
        kits::images::support::frames::ImageTensorFrames,
        support::testing::cpu_device,
    };
    use burn::Tensor;

    use super::*;

    /// Two `[2, 3, 1, 2]` frames of pixels `0.0` and `1.0`, and their
    /// digests.
    fn frames() -> (ImageTensorFrames, Vec<String>) {
        let device = cpu_device();
        let pixels = Tensor::<4>::cat(
            vec![
                Tensor::zeros([1, 3, 1, 2], &device),
                Tensor::ones([1, 3, 1, 2], &device),
            ],
            0,
        );
        let digests = vec![frame_sha256(&[0; 6]), frame_sha256(&[255; 6])];
        (ImageTensorFrames::try_new(pixels).unwrap(), digests)
    }

    /// The fixture's frames pass, counted; the source's count is kept.
    #[test]
    fn test_the_fixtures_frames_pass() {
        let (source, digests) = frames();
        let mut checked = CheckedFrames::new(source, digests, "make them");
        assert_eq!(checked.frames_left(), Some(2));
        assert!(checked.next().unwrap().is_ok());
        assert!(checked.next().unwrap().is_ok());
        assert!(checked.next().is_none());
        assert_eq!(checked.frames_read(), 2);
    }

    /// A frame not the fixture's, and a frame past its last, are
    /// `Mismatch`es in their places, with the help.
    #[test]
    fn test_other_frames_are_mismatches() {
        let (source, digests) = frames();
        let mut checked = CheckedFrames::new(source, vec![digests[1].clone()], "make them");
        let e = checked.next().unwrap().unwrap_err();
        assert_eq!(e.category(), BunsenErrorCategory::Mismatch, "{e:#}");
        assert!(format!("{e:#}").contains("make them"), "{e:#}");
        let e = checked.next().unwrap().unwrap_err();
        assert_eq!(e.category(), BunsenErrorCategory::Mismatch, "{e:#}");
        assert!(format!("{e:#}").contains("1 frames"), "{e:#}");
    }

    /// The clip's frames go under the crate's area, named by the clip.
    #[test]
    fn test_frames_dir() {
        let root = tempfile::tempdir().unwrap();
        let cache = ResourceCache::try_new(
            bunsen::data::resources::ResourceCacheOptions::default()
                .with_disk(
                    bunsen::data::cache::BunsenDiskCacheOptions::default()
                        .with_cache_dir(Some(root.path().join("cache")))
                        .with_data_dir(Some(root.path().join("data")))
                        .without_transfer_observers(),
                )
                .with_offline(true),
        )
        .unwrap();
        let layout = PhotoFixtureLayout {
            testdata: "/crate/testdata/x",
            area: "depth",
            plan_bin: "depth-fixture-plan",
            generator: "validation/tools/gen_vda_fixtures.py",
        };
        let dir = layout.frames_dir(&cache, &CLIP);
        assert!(
            dir.ends_with(format!(
                "validation/depth/frames-calle_morelos-{}",
                &CLIP.sha256[..16]
            )),
            "{}",
            dir.display()
        );
        assert_eq!(plan_clip(&CLIP)["frames"], 50);
    }
}
