//! Image files as a video's frames.

use std::{
    fs,
    path::{
        Path,
        PathBuf,
    },
};

use image::{
    ImageFormat,
    RgbImage,
};

use super::ImageFrameSource;
use crate::{
    errors::{
        BunsenResult,
        ConstraintError,
        sys_at,
    },
    support::images::try_open_image,
};

/// Image files as a video's frames, one file a frame, each decoded when it is
/// read: from a list ([`try_from_paths`](Self::try_from_paths)) or a
/// directory ([`try_from_dir`](Self::try_from_dir)).
///
/// An [`ImageFrameSource`] of a known length.
///
/// # Errors
/// Each item: [`try_open_image`]'s, which names the file; a file that went
/// missing after the list was made is an
/// [`Absent`](crate::errors::BunsenErrorCategory::Absent) in its place.
#[derive(Debug, Clone)]
pub struct ImageFileFrames {
    paths: Vec<PathBuf>,
    next: usize,
}

impl ImageFileFrames {
    /// The files at `paths`, in their order, each a frame.
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Errors
    /// - [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), a
    ///   [`ConstraintError`] on `paths`, for no paths;
    /// - [`Absent`](crate::errors::BunsenErrorCategory::Absent), naming it, for
    ///   a path that is not there (or another category, as [`sys_at`] sorts the
    ///   io failure).
    pub fn try_from_paths(paths: impl IntoIterator<Item = impl AsRef<Path>>) -> BunsenResult<Self> {
        let paths: Vec<PathBuf> = paths
            .into_iter()
            .map(|path| path.as_ref().to_path_buf())
            .collect();
        if paths.is_empty() {
            return Err(ConstraintError::zero_or_empty("ImageFileFrames", "paths").into());
        }
        for path in &paths {
            fs::metadata(path).map_err(sys_at("read", path))?;
        }
        Ok(Self { paths, next: 0 })
    }

    /// The image files in `dir`, in name order, each a frame: the files whose
    /// extension names an image format (`frame_00001.png`), not its
    /// subdirectories or other files.
    ///
    /// Names sort as strings, so a frame number is zero-padded to one width,
    /// as `ffmpeg`'s `%05d` writes it: `frame_10.png` sorts before
    /// `frame_2.png`. A file of an image format this build cannot decode is
    /// a frame, whose read is an error.
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Errors
    /// - [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), a
    ///   [`ConstraintError`] on `paths` framed with `dir`, for a directory of
    ///   no image files;
    /// - as [`sys_at`] sorts an io failure: a `dir` that is not there is an
    ///   [`Absent`](crate::errors::BunsenErrorCategory::Absent).
    pub fn try_from_dir(dir: impl AsRef<Path>) -> BunsenResult<Self> {
        let dir = dir.as_ref();
        let mut paths = Vec::new();
        for entry in fs::read_dir(dir).map_err(sys_at("read", dir))? {
            let path = entry.map_err(sys_at("read", dir))?.path();
            if path.is_file() && ImageFormat::from_path(&path).is_ok() {
                paths.push(path);
            }
        }
        paths.sort();
        Self::try_from_paths(paths)
            .map_err(|e| e.context(format!("the image files in {}", dir.display())))
    }

    /// Every frame's file, in order, those read included.
    pub fn paths(&self) -> &[PathBuf] {
        &self.paths
    }
}

impl Iterator for ImageFileFrames {
    type Item = BunsenResult<RgbImage>;

    fn next(&mut self) -> Option<Self::Item> {
        let path = self.paths.get(self.next)?;
        self.next += 1;
        Some(try_open_image(path).map(|image| image.into_rgb8()))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let left = self.paths.len() - self.next;
        (left, Some(left))
    }
}

impl ExactSizeIterator for ImageFileFrames {}

impl ImageFrameSource for ImageFileFrames {}

#[cfg(test)]
mod tests {
    use image::Rgb;

    use super::*;
    use crate::{
        errors::testing::ErrorMatcher,
        kits::images::support::testing::write_toy_images,
    };

    /// Writes a `width x height` PNG of one colour at `dir/name`.
    fn write_frame(
        dir: &Path,
        name: &str,
        (width, height): (u32, u32),
        red: u8,
    ) -> PathBuf {
        let path = dir.join(name);
        RgbImage::from_pixel(width, height, Rgb([red, 0, 0]))
            .save(&path)
            .unwrap();
        path
    }

    /// Each frame's red, in the order read.
    fn reds(frames: ImageFileFrames) -> Vec<u8> {
        frames
            .map(|frame| frame.unwrap().get_pixel(0, 0).0[0])
            .collect()
    }

    /// A directory's image files in name order, whatever order they were
    /// written in; other files and subdirectories are not frames.
    #[test]
    fn test_try_from_dir_reads_image_files_in_name_order() {
        let dir = tempfile::tempdir().unwrap();
        for (name, red) in [
            ("frame_002.png", 2),
            ("frame_000.png", 0),
            ("frame_001.jpg", 1),
        ] {
            write_frame(dir.path(), name, (6, 4), red);
        }
        fs::write(dir.path().join("notes.txt"), "not a frame").unwrap();
        fs::create_dir(dir.path().join("sub.png")).unwrap();

        let frames = ImageFileFrames::try_from_dir(dir.path()).unwrap();
        let names: Vec<_> = frames
            .paths()
            .iter()
            .map(|p| p.file_name().unwrap().to_str().unwrap().to_string())
            .collect();
        assert_eq!(names, ["frame_000.png", "frame_001.jpg", "frame_002.png"]);
        assert_eq!(frames.frames_left(), Some(3));
        let frames: Vec<_> = frames.map(Result::unwrap).collect();
        assert_eq!(frames[0].get_pixel(0, 0).0[0], 0);
        assert_eq!(frames[2].get_pixel(0, 0).0[0], 2);
        assert!(frames.iter().all(|f| f.dimensions() == (6, 4)));

        // Names sort as strings: unpadded numbers do not sort as numbers.
        let unpadded = tempfile::tempdir().unwrap();
        for (name, red) in [("2.png", 2), ("10.png", 10), ("1.png", 1)] {
            write_frame(unpadded.path(), name, (2, 2), red);
        }
        assert_eq!(
            reds(ImageFileFrames::try_from_dir(unpadded.path()).unwrap()),
            [1, 10, 2]
        );
    }

    /// A list is read in its own order, duplicates and mixed sizes as given.
    #[test]
    fn test_try_from_paths_keeps_the_list_order() {
        let dir = tempfile::tempdir().unwrap();
        let a = write_frame(dir.path(), "a.png", (4, 3), 10);
        let b = write_frame(dir.path(), "b.png", (5, 7), 20);
        let frames = ImageFileFrames::try_from_paths([&b, &a, &b]).unwrap();
        assert_eq!(frames.paths(), [b.clone(), a, b]);
        assert_eq!(frames.len(), 3);
        let sizes: Vec<_> = frames.map(|f| f.unwrap().dimensions()).collect();
        assert_eq!(sizes, [(5, 7), (4, 3), (5, 7)]);
    }

    /// The count left falls as frames are read.
    #[test]
    fn test_frames_left_counts_down() {
        let dir = tempfile::tempdir().unwrap();
        let paths = write_toy_images(dir.path(), &[(4, 4), (4, 4)]);
        let mut frames = ImageFileFrames::try_from_paths(&paths).unwrap();
        assert_eq!(frames.frames_left(), Some(2));
        frames.next().unwrap().unwrap();
        assert_eq!(frames.frames_left(), Some(1));
        frames.next().unwrap().unwrap();
        assert_eq!(frames.frames_left(), Some(0));
        assert!(frames.next().is_none());
        assert_eq!(frames.paths().len(), 2);
    }

    /// No frames is a `Constraint`: an empty list, a directory of no image
    /// files (named in a frame); a directory that is not there is `Absent`.
    #[test]
    fn test_no_frames_is_an_error() {
        ErrorMatcher::constraint()
            .has_cause::<ConstraintError>()
            .assert_err(&ImageFileFrames::try_from_paths(Vec::<PathBuf>::new()));

        let dir = tempfile::tempdir().unwrap();
        ErrorMatcher::constraint()
            .frame_contains("the image files in")
            .assert_err(&ImageFileFrames::try_from_dir(dir.path()));
        fs::write(dir.path().join("notes.txt"), "not a frame").unwrap();
        ErrorMatcher::constraint().assert_err(&ImageFileFrames::try_from_dir(dir.path()));

        ErrorMatcher::absent()
            .assert_err(&ImageFileFrames::try_from_dir(dir.path().join("missing")));
    }

    /// A missing file is an error, never skipped: a listed path that is not
    /// there fails the list; a file gone after it is an error in its frame's
    /// place, and the next frame still reads.
    #[test]
    fn test_a_missing_file_is_an_error_in_its_place() {
        let dir = tempfile::tempdir().unwrap();
        let paths = write_toy_images(dir.path(), &[(4, 4), (4, 4), (4, 4)]);
        let missing = dir.path().join("missing.png");
        ErrorMatcher::absent()
            .message_contains("missing.png")
            .assert_err(&ImageFileFrames::try_from_paths([&paths[0], &missing]));

        let frames = ImageFileFrames::try_from_dir(dir.path()).unwrap();
        fs::remove_file(&paths[1]).unwrap();
        let items: Vec<_> = frames.collect();
        assert_eq!(items.len(), 3);
        assert!(items[0].is_ok() && items[2].is_ok());
        ErrorMatcher::absent()
            .message_contains("1.png")
            .assert_err(&items[1]);
    }

    /// A file that is not an image is `Malformed` in its place.
    #[test]
    fn test_a_file_that_does_not_decode() {
        let dir = tempfile::tempdir().unwrap();
        let junk = dir.path().join("junk.png");
        fs::write(&junk, b"not a png").unwrap();
        let mut frames = ImageFileFrames::try_from_dir(dir.path()).unwrap();
        ErrorMatcher::malformed()
            .frame_contains("junk.png")
            .assert_err(&frames.next().unwrap());
    }
}
