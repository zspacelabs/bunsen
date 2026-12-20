//! `video depth run`.

use std::{
    collections::BTreeSet,
    path::{
        Path,
        PathBuf,
    },
    time::Instant,
};

use bunsen::{
    errors::{
        BunsenBlame,
        BunsenError,
        BunsenResult,
    },
    kits::images::{
        depth::{
            depth_anything::VIDEO_DEPTH_ANYTHING_FRAME_CHUNK,
            driver::DepthMap,
        },
        support::card::DepthKind,
    },
};
use bunsen_app::{
    choose::run_model_help,
    run::ModelRun,
};
use clap::builder::RangedU64ValueParser;
use serde::Serialize;

use crate::{
    images::{
        DepthOutput,
        DepthSummary,
        ImageTask,
        load_dense_model,
        output::{
            ImagesModelArgs,
            ImagesRun,
        },
    },
    support::{
        Format,
        ModelTask,
    },
    video::{
        FrameOutputDir,
        VideoDepthMode,
        VideoDepthTask,
        VideoFrameInput,
        try_frame_input,
        try_video_window,
    },
};

/// Estimates each pixel's depth in a video's frames.
///
/// The depth is the model's kind: in metres, or a relative inverse depth
/// (near large); the summary prints which.
#[derive(clap::Args, Debug)]
#[command(after_long_help = run_model_help(<VideoDepthTask as ModelTask>::EXAMPLES))]
pub struct VideoDepthRunCommand {
    #[clap(flatten)]
    model: ImagesModelArgs<VideoDepthTask>,

    /// How the model runs over the frames: by windows, or a frame at a time.
    ///
    /// `windowed`: windows of the model's frames (32), each re-feeding 10 of
    /// the last window's, stitched into one depth map per frame, the
    /// windows of a relative model aligned on each other (Video Depth
    /// Anything's `infer_video_depth`). `streaming`: a frame at a time, its
    /// frame attentions over cached earlier frames, each map as soon as its
    /// frame is in, with no alignment (its streaming mode).
    #[arg(long, value_enum, default_value_t = VideoDepthMode::Windowed)]
    mode: VideoDepthMode,

    /// The frames a window's per-frame parts run at once [default: 4].
    ///
    /// `windowed` mode only. The encoder and the heads run this many frames at
    /// a time, the fusion the whole window: it bounds the memory a window takes
    /// and changes no depth. `streaming` runs a frame at a time, and refuses
    /// this flag.
    #[arg(
        long,
        value_parser = RangedU64ValueParser::<usize>::new().range(1..),
    )]
    frame_chunk: Option<usize>,

    /// The depth map files to write, in `--map-dir`: any of them.
    ///
    /// One per frame, `frame_{index}` its index from 0, zero-padded to five
    /// digits (more for a longer clip). `png16`: `frame_{index}.depth.png`,
    /// a 16-bit greyscale PNG, the frame's depth range (printed) scaled to
    /// the whole range of the PNG, near dark, for every kind of depth (an
    /// inverse depth's levels are flipped). `raw`:
    /// `frame_{index}.depth.safetensors`, the depths as the model gives them
    /// (its printed `kind`), f32, the tensor `depth` (`[height, width]`).
    /// `color`: `frame_{index}.depth.color.png`, a preview, near bright and
    /// warm, far dark and cool. The PNGs span each frame's own range; `raw`
    /// keeps the clip's one scale. Without this flag, only the summary is
    /// printed: each frame's depth range.
    #[arg(long, value_enum, value_delimiter = ',', requires = "map_dir")]
    maps: Vec<DepthOutput>,

    /// The directory the depth map files go in; made if missing.
    #[arg(long, requires = "maps")]
    map_dir: Option<PathBuf>,

    /// The results' format: YAML, or JSON on one line.
    #[arg(long, value_enum, default_value_t = Format::Yml)]
    format: Format,

    /// The frames: a directory of image files, image files in order, or a
    /// video file.
    ///
    /// Image files are JPEG, PNG or GIF. A directory's are read in name
    /// order, its names sorted as strings, so a frame number is zero-padded
    /// to one width (`ffmpeg`'s `%05d`). Every frame is one size. A video
    /// file (`.mp4`, `.webm`, `.mkv`, `.mov` and the like) is a run's only
    /// input: its first video stream, every frame, decoded by the `ffmpeg`
    /// on the PATH, in a build with the `ffmpeg` feature; a build without it
    /// refuses one.
    frames: Vec<PathBuf>,
}

/// A video's depth, as `video depth run` prints it.
#[derive(Debug, Serialize)]
pub struct VideoDepth {
    /// The model's lookup expression.
    pub model: String,

    /// How it ran over the frames.
    pub mode: VideoDepthMode,

    /// The kind of depth the model gives: `metric` (metres) or
    /// `relative_inverse` (unitless, near large).
    pub kind: &'static str,

    /// The video file the frames are decoded from, for a video file's.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub video: Option<String>,

    /// The video file's frames a second, as `ffmpeg` reads its stream.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frame_rate: Option<f64>,

    /// The frames' `[height, width]`: their depth maps'.
    pub size: [usize; 2],

    /// The frames' depth ranges, of the `kind`: their least, their greatest.
    pub range: [f32; 2],

    /// Each frame's depth, in order.
    pub frames: Vec<FrameDepth>,
}

/// One frame's depth, as `video depth run` prints it.
#[derive(Debug, Serialize)]
pub struct FrameDepth {
    /// Its index, from 0.
    pub frame: usize,

    /// Its image file, for frames read from image files.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image: Option<String>,

    /// Its depth range, of the `kind`.
    pub depth: DepthSummary,

    /// The depth map files written, by kind (`png16`, `raw`, `color`).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub maps: Vec<String>,
}

impl VideoDepthRunCommand {
    /// Estimates the frames' depth, writes their map files under `--maps`,
    /// and prints their ranges.
    pub fn run(&self) -> BunsenResult<()> {
        let Some(ImagesRun {
            run:
                ModelRun {
                    cache,
                    device,
                    policy,
                },
            model,
        }) = self.model.start(
            &self.frames,
            "no frames to run on: a directory, image files, or a video file",
        )?
        else {
            return Ok(());
        };
        // The inputs are checked, and a video file opened, before the model
        // loads.
        let frame_chunk = self.try_frame_chunk()?;
        let VideoFrameInput { source, origin } = try_frame_input(&self.frames)?;
        let frame_rate = source.frame_rate();
        let frame_count = source.frames_left();
        let loaded_at = Instant::now();
        let loaded = load_dense_model(ImageTask::VideoDepth, &model, &cache, &device, policy)?;
        let window = try_video_window(&model, loaded.model.dense_frames())?;
        log::info!(
            "{model}: windows of {window} frames; loaded in {:.1?}",
            loaded_at.elapsed()
        );
        let kind = loaded.card.try_depth()?.kind;
        let map_dir = FrameOutputDir::try_open(self.map_dir.as_deref(), frame_count)?;
        let started = Instant::now();
        let maps = self.mode.try_estimate(
            loaded.model.as_ref(),
            &loaded.card,
            source,
            &device,
            frame_chunk,
        )?;
        let mut frames = Vec::with_capacity(frame_count.unwrap_or_default());
        let mut size = None;
        for (index, map) in maps.enumerate() {
            let map = map?;
            size.get_or_insert(map.size());
            let origin = origin.try_frame(index)?;
            frames.push(self.frame_depth(&model, kind, index, origin, &map, map_dir.as_ref())?);
        }
        let elapsed = started.elapsed();
        log::info!(
            "{} frames in {elapsed:.2?} ({:.2} frames/s)",
            frames.len(),
            frames.len() as f64 / elapsed.as_secs_f64()
        );
        let video = VideoDepth {
            model,
            mode: self.mode,
            kind: kind.name(),
            video: origin.video().map(|v| v.display().to_string()),
            frame_rate,
            size: size.unwrap_or_default(),
            range: frames
                .iter()
                .fold([f32::INFINITY, f32::NEG_INFINITY], |[lo, hi], f| {
                    [lo.min(f.depth.least), hi.max(f.depth.greatest)]
                }),
            frames,
        };
        print!("{}", self.format.render(&video, "the depth maps")?);
        Ok(())
    }

    /// The `--frame-chunk` of a windowed run, or its default.
    ///
    /// # Errors
    /// A user [`Constraint`](bunsen::errors::BunsenErrorCategory::Constraint)
    /// error for a `--frame-chunk` with `--mode streaming`, which has no use
    /// for it.
    fn try_frame_chunk(&self) -> BunsenResult<usize> {
        match (self.mode, self.frame_chunk) {
            (VideoDepthMode::Streaming, Some(_)) => Err(BunsenError::constraint(
                "--frame-chunk is a windowed run's: --mode streaming runs a frame at a time",
            )
            .with_blame(BunsenBlame::User)),
            (_, chunk) => Ok(chunk.unwrap_or(VIDEO_DEPTH_ANYTHING_FRAME_CHUNK)),
        }
    }

    /// One frame's printed depth, its map files written under `--maps`;
    /// `origin` is its
    /// [`VideoFrameOrigin::try_frame`](crate::video::VideoFrameOrigin::try_frame).
    fn frame_depth(
        &self,
        model: &str,
        kind: DepthKind,
        frame: usize,
        (origin, file): (&'static str, &Path),
        map: &DepthMap,
        map_dir: Option<&FrameOutputDir>,
    ) -> BunsenResult<FrameDepth> {
        let summary = DepthSummary::try_of(map)?;
        let outputs: BTreeSet<DepthOutput> = self.maps.iter().copied().collect();
        let mut written = vec![];
        if let Some(dir) = map_dir {
            let metadata = [
                ("frame", frame.to_string()),
                (origin, file.display().to_string()),
                ("model", model.to_string()),
            ];
            for output in outputs {
                let path = dir.file(frame, output.suffix());
                output.try_write(&path, map, &summary, kind, &metadata)?;
                written.push(path.display().to_string());
            }
        }
        Ok(FrameDepth {
            frame,
            image: (origin == "image").then(|| file.display().to_string()),
            depth: summary,
            maps: written,
        })
    }
}

#[cfg(test)]
mod tests {
    use bunsen::errors::testing::ErrorMatcher;
    use clap::Parser;

    use super::*;

    /// `video depth run`'s flags alone.
    #[derive(Parser)]
    struct Run {
        #[command(flatten)]
        run: VideoDepthRunCommand,
    }

    fn parse(args: &[&str]) -> VideoDepthRunCommand {
        Run::try_parse_from(std::iter::once("run").chain(args.iter().copied()))
            .unwrap_or_else(|e| panic!("{args:?}: {e}"))
            .run
    }

    #[test]
    fn test_frame_chunk_is_windowed_only() {
        assert_eq!(
            parse(&["frames/"]).try_frame_chunk().unwrap(),
            VIDEO_DEPTH_ANYTHING_FRAME_CHUNK
        );
        assert_eq!(
            parse(&["--frame-chunk", "8", "frames/"])
                .try_frame_chunk()
                .unwrap(),
            8
        );
        assert_eq!(
            parse(&["--mode", "streaming", "frames/"])
                .try_frame_chunk()
                .unwrap(),
            VIDEO_DEPTH_ANYTHING_FRAME_CHUNK
        );
        ErrorMatcher::constraint()
            .blame(BunsenBlame::User)
            .message_contains("--mode streaming")
            .assert_err(
                &parse(&["--mode", "streaming", "--frame-chunk", "8", "frames/"]).try_frame_chunk(),
            );
    }
}
