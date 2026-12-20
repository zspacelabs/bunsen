//! A video run's frames from its inputs, and the files it writes per frame.

use std::{
    fmt,
    path::{
        Path,
        PathBuf,
    },
};

#[cfg(feature = "ffmpeg")]
use bunsen::kits::images::support::frames::FfmpegFrames;
use bunsen::{
    errors::{
        BunsenBlame,
        BunsenError,
        BunsenErrorCategory,
        BunsenResult,
        sys_at,
    },
    kits::images::support::frames::{
        ImageFileFrames,
        ImageFrameSource,
    },
};

/// The extensions a run takes for a video file's: with the `ffmpeg` feature,
/// a file of one of them is decoded by `ffmpeg`; without it, refused with the
/// help to build with it.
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

/// A video run's frames, and where they came from.
pub struct VideoFrameInput {
    /// The frames, in order.
    pub source: Box<dyn ImageFrameSource>,

    /// Where they came from.
    pub origin: VideoFrameOrigin,
}

impl fmt::Debug for VideoFrameInput {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        f.debug_struct("VideoFrameInput")
            .field("frames_left", &self.source.frames_left())
            .field("origin", &self.origin)
            .finish_non_exhaustive()
    }
}

/// Where a video run's frames came from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VideoFrameOrigin {
    /// Image files, one a frame, in order.
    Images(Vec<PathBuf>),

    /// A video file, decoded by `ffmpeg`.
    Video(PathBuf),
}

impl VideoFrameOrigin {
    /// The video file, for a video file's frames.
    pub fn video(&self) -> Option<&Path> {
        match self {
            Self::Images(_) => None,
            Self::Video(video) => Some(video),
        }
    }

    /// Frame `index`'s origin, as a depth map's metadata names it: `image`
    /// and its file, or `video` and the video file.
    ///
    /// # Errors
    /// An [`Invariant`](bunsen::errors::BunsenErrorCategory::Invariant) for a
    /// frame past the image files.
    pub fn try_frame(
        &self,
        index: usize,
    ) -> BunsenResult<(&'static str, &Path)> {
        match self {
            Self::Video(video) => Ok(("video", video)),
            Self::Images(images) => images
                .get(index)
                .map(|image| ("image", image.as_path()))
                .ok_or_else(|| {
                    BunsenError::invariant(format!("a depth map past the {} frames", images.len()))
                }),
        }
    }
}

/// A video run's frames from its `inputs`: one video file, decoded by
/// `ffmpeg` (with the `ffmpeg` feature); or image files, as
/// [`try_frame_files`] reads them.
///
/// # Errors
/// - with the `ffmpeg` feature,
///   [`Constraint`](bunsen::errors::BunsenErrorCategory::Constraint)/
///   [`User`](bunsen::errors::BunsenBlame::User) for a video file beside other
///   inputs, and `FfmpegFrames::try_open_file`'s (no `ffmpeg` on the `PATH`, a
///   file it reads no video from);
/// - [`try_frame_files`]', which refuses a video file without the feature.
pub fn try_frame_input(inputs: &[PathBuf]) -> BunsenResult<VideoFrameInput> {
    #[cfg(feature = "ffmpeg")]
    if let Some(video) = inputs.iter().find(|p| is_video_file(p)) {
        if inputs.len() > 1 {
            return Err(BunsenError::constraint(format!(
                "{} is a video file: it is a run's only input",
                video.display()
            ))
            .with_blame(BunsenBlame::User));
        }
        return Ok(VideoFrameInput {
            source: Box::new(FfmpegFrames::try_open_file(video)?),
            origin: VideoFrameOrigin::Video(video.clone()),
        });
    }
    let files = try_frame_files(inputs)?;
    Ok(VideoFrameInput {
        origin: VideoFrameOrigin::Images(files.paths().to_vec()),
        source: Box::new(files),
    })
}

/// A video run's frames from its `inputs` of image files: one directory's
/// image files, in name order ([`ImageFileFrames::try_from_dir`]), or image
/// files in the order given ([`ImageFileFrames::try_from_paths`]).
///
/// # Errors
/// - [`Unsupported`](bunsen::errors::BunsenErrorCategory::Unsupported)/
///   [`User`](bunsen::errors::BunsenBlame::User) for a video file
///   ([`is_video_file`]; [`try_frame_input`] decodes one with the `ffmpeg`
///   feature), with the help to build with the `ffmpeg` feature or to extract
///   its frames;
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

    /// Image files are their own frames' origins, one a frame; a frame past
    /// them is an invariant's break.
    #[test]
    fn test_frame_input_of_image_files() {
        let tmp = tempfile::tempdir().unwrap();
        let a = write_frame(tmp.path(), "00000.png");
        let b = write_frame(tmp.path(), "00001.png");
        let input = try_frame_input(&[tmp.path().to_path_buf()]).unwrap();
        assert_eq!(input.source.frames_left(), Some(2));
        assert_eq!(input.source.frame_rate(), None);
        assert_eq!(input.origin, VideoFrameOrigin::Images(vec![a.clone(), b]));
        assert_eq!(input.origin.video(), None);
        assert_eq!(input.origin.try_frame(0).unwrap(), ("image", a.as_path()));
        ErrorMatcher::invariant().assert_err(&input.origin.try_frame(2));
    }

    /// Without the `ffmpeg` feature, a video file is refused, naming the
    /// feature and how to extract its frames.
    #[cfg(not(feature = "ffmpeg"))]
    #[test]
    fn test_frame_input_refuses_a_video_without_ffmpeg() {
        let clip = bunsen_test_images::CALLE_MORELOS.path();
        let refusal = try_frame_input(std::slice::from_ref(&clip));
        ErrorMatcher::unsupported()
            .blame(BunsenBlame::User)
            .message_contains("calle_morelos.webm is a video file")
            .report_contains("`ffmpeg` feature")
            .report_contains("frames/%05d.png")
            .assert_err(&refusal);
    }

    /// With the `ffmpeg` feature, a video file is decoded: the committed
    /// clip's 50 frames at its rate, its origin the file. It is a run's only
    /// input; one that is not there is `Absent`. Skipped, saying so, without
    /// an `ffmpeg` on the PATH.
    #[cfg(feature = "ffmpeg")]
    #[test]
    fn test_frame_input_decodes_a_video_with_ffmpeg() {
        let tmp = tempfile::tempdir().unwrap();
        ErrorMatcher::absent()
            .message_contains("gone.mp4")
            .assert_err(&try_frame_input(&[tmp.path().join("gone.mp4")]));
        let frame = write_frame(tmp.path(), "a.png");
        let clip = bunsen_test_images::CALLE_MORELOS.path();
        ErrorMatcher::constraint()
            .blame(BunsenBlame::User)
            .message_contains("calle_morelos.webm is a video file: it is a run's only input")
            .assert_err(&try_frame_input(&[frame, clip.clone()]));

        if let Err(e) = FfmpegFrames::try_ffmpeg_version() {
            eprintln!("test_frame_input_decodes_a_video_with_ffmpeg: skipped: {e}");
            return;
        }
        let input = try_frame_input(std::slice::from_ref(&clip)).unwrap();
        assert_eq!(input.origin, VideoFrameOrigin::Video(clip.clone()));
        assert_eq!(
            input.origin.try_frame(49).unwrap(),
            ("video", clip.as_path())
        );
        assert_eq!(input.source.frames_left(), None);
        assert!(input.source.frame_rate().is_some());
        let frames: Vec<_> = input.source.map(Result::unwrap).collect();
        assert_eq!(frames.len(), bunsen_test_images::CALLE_MORELOS.frames);
        assert!(frames.iter().all(|f| f.dimensions() == (640, 360)));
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
