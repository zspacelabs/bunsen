//! A video run's frames from its inputs, and the files it writes per frame.

use std::path::{
    Path,
    PathBuf,
};

use bunsen::{
    errors::{
        BunsenBlame,
        BunsenError,
        BunsenErrorCategory,
        BunsenResult,
        sys_at,
    },
    kits::images::support::frames::ImageFileFrames,
};

/// The extensions of the video files a run names its help for: a video
/// file is read by `ffmpeg`, which this build does not have.
pub const VIDEO_FILE_EXTENSIONS: &[&str] = &[
    "avi", "flv", "m4v", "mkv", "mov", "mp4", "mpeg", "mpg", "ogv", "ts", "webm", "wmv",
];

/// Whether `path` names a video file, by its extension
/// ([`VIDEO_FILE_EXTENSIONS`], in any case).
pub fn is_video_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| VIDEO_FILE_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
}

/// A video run's frames from its `inputs`: one directory's image files, in
/// name order ([`ImageFileFrames::try_from_dir`]), or image files in the
/// order given ([`ImageFileFrames::try_from_paths`]).
///
/// # Errors
/// - [`Unsupported`](bunsen::errors::BunsenErrorCategory::Unsupported)/
///   [`User`](bunsen::errors::BunsenBlame::User) for a video file
///   ([`is_video_file`]), with the help to build with the `ffmpeg` feature or
///   to extract its frames;
/// - [`Constraint`](bunsen::errors::BunsenErrorCategory::Constraint)/
///   [`User`](bunsen::errors::BunsenBlame::User) for no input, or a directory
///   beside other inputs;
/// - as [`ImageFileFrames::try_from_dir`], a directory of no image files blamed
///   on the [`User`](bunsen::errors::BunsenBlame::User), and
///   [`ImageFileFrames::try_from_paths`] (a file that is not there).
pub fn try_frame_files(inputs: &[PathBuf]) -> BunsenResult<ImageFileFrames> {
    if let Some(video) = inputs.iter().find(|p| is_video_file(p)) {
        return Err(BunsenError::unsupported(format!(
            "{} is a video file: this build reads frames from image files",
            video.display()
        ))
        .with_blame(BunsenBlame::User)
        .with_help("a video file is read with bunsen-tool's `ffmpeg` feature")
        .with_help(format!(
            "or extract its frames to a directory, and run on that: `ffmpeg -i {} frames/%05d.png`",
            video.display()
        )));
    }
    match inputs {
        [] => Err(
            BunsenError::constraint("no frames to run on: a directory, or image files")
                .with_blame(BunsenBlame::User),
        ),
        // The directory is the user's: one with no image file is theirs to
        // change.
        [dir] if dir.is_dir() => ImageFileFrames::try_from_dir(dir).map_err(|e| {
            if e.category() == BunsenErrorCategory::Constraint {
                e.with_blame(BunsenBlame::User)
            } else {
                e
            }
        }),
        _ => {
            if let Some(dir) = inputs.iter().find(|p| p.is_dir()) {
                return Err(BunsenError::constraint(format!(
                    "{} is a directory of frames: it is a run's only input",
                    dir.display()
                ))
                .with_blame(BunsenBlame::User));
            }
            ImageFileFrames::try_from_paths(inputs)
        }
    }
}

/// The directory a video run writes each frame's files in, as
/// `frame_{index}{suffix}`: the frame's index from 0, zero-padded to one
/// width so the names sort in frame order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrameOutputDir {
    /// The directory.
    pub dir: PathBuf,

    /// The index's digits: [`MIN_WIDTH`](Self::MIN_WIDTH), or the last
    /// index's when it has more.
    pub width: usize,
}

impl FrameOutputDir {
    /// The fewest digits a frame's index is written in, as `ffmpeg`'s `%05d`.
    pub const MIN_WIDTH: usize = 5;

    /// `dir`, made if missing, for a clip of `frames` frames (when the source
    /// knows it); `None` without a `dir`.
    ///
    /// # Errors
    /// The directory's creation.
    pub fn try_open(
        dir: Option<&Path>,
        frames: Option<usize>,
    ) -> BunsenResult<Option<Self>> {
        let Some(dir) = dir else {
            return Ok(None);
        };
        std::fs::create_dir_all(dir).map_err(sys_at("create", dir))?;
        let last = frames.unwrap_or(0).saturating_sub(1);
        Ok(Some(Self {
            dir: dir.to_path_buf(),
            width: last.to_string().len().max(Self::MIN_WIDTH),
        }))
    }

    /// The file `frame_{frame}{suffix}` in the directory, `frame` padded to
    /// the [`width`](Self::width).
    pub fn file(
        &self,
        frame: usize,
        suffix: &str,
    ) -> PathBuf {
        self.dir
            .join(format!("frame_{frame:0width$}{suffix}", width = self.width))
    }
}

#[cfg(test)]
mod tests {
    use bunsen::errors::testing::ErrorMatcher;
    use image::RgbImage;

    use super::*;

    /// Writes a 2x2 PNG at `dir/name`.
    fn write_frame(
        dir: &Path,
        name: &str,
    ) -> PathBuf {
        let path = dir.join(name);
        RgbImage::new(2, 2).save(&path).unwrap();
        path
    }

    /// A directory's image files in name order, or files in the order given.
    #[test]
    fn test_frame_files() {
        let tmp = tempfile::tempdir().unwrap();
        let b = write_frame(tmp.path(), "00001.png");
        let a = write_frame(tmp.path(), "00000.png");
        let frames = try_frame_files(&[tmp.path().to_path_buf()]).unwrap();
        assert_eq!(frames.paths(), [a.clone(), b.clone()]);
        let frames = try_frame_files(&[b.clone(), a.clone()]).unwrap();
        assert_eq!(frames.paths(), [b, a]);
    }

    /// No input, an empty directory, a directory beside other inputs, and a
    /// missing file are refused; a video file is refused, naming the
    /// `ffmpeg` feature, whatever its extension's case.
    #[test]
    fn test_frame_files_refusals() {
        let tmp = tempfile::tempdir().unwrap();
        ErrorMatcher::constraint()
            .blame(BunsenBlame::User)
            .message_contains("no frames to run on")
            .assert_err(&try_frame_files(&[]));
        let empty = tmp.path().join("empty");
        std::fs::create_dir(&empty).unwrap();
        ErrorMatcher::constraint()
            .blame(BunsenBlame::User)
            .report_contains("the image files in")
            .assert_err(&try_frame_files(std::slice::from_ref(&empty)));
        let frame = write_frame(tmp.path(), "a.png");
        ErrorMatcher::constraint()
            .message_contains("it is a run's only input")
            .assert_err(&try_frame_files(&[frame.clone(), empty]));
        ErrorMatcher::absent().assert_err(&try_frame_files(&[tmp.path().join("gone.png")]));
        for clip in ["clip.mp4", "clip.WEBM"] {
            ErrorMatcher::unsupported()
                .blame(BunsenBlame::User)
                .message_contains(&format!("{clip} is a video file"))
                .report_contains("`ffmpeg` feature")
                .assert_err(&try_frame_files(&[PathBuf::from(clip)]));
        }
        assert!(!is_video_file(&frame));
    }

    /// Each frame's file is `frame_` and its index, zero-padded to five
    /// digits, or to the last index's when it has more; the directory is
    /// made.
    #[test]
    fn test_frame_output_dir() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("maps");
        assert_eq!(FrameOutputDir::try_open(None, Some(3)).unwrap(), None);
        let out = FrameOutputDir::try_open(Some(&dir), Some(50))
            .unwrap()
            .unwrap();
        assert!(dir.is_dir());
        assert_eq!(out.file(7, ".depth.png"), dir.join("frame_00007.depth.png"));
        assert_eq!(
            out.file(49, ".depth.safetensors"),
            dir.join("frame_00049.depth.safetensors")
        );
        let unknown = FrameOutputDir::try_open(Some(&dir), None).unwrap().unwrap();
        assert_eq!(unknown.width, 5);
        let long = FrameOutputDir::try_open(Some(&dir), Some(1_000_001))
            .unwrap()
            .unwrap();
        assert_eq!(
            long.file(42, ".depth.png"),
            dir.join("frame_0000042.depth.png")
        );
    }
}
