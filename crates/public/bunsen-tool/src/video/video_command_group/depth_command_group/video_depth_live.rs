//! `video depth live`.

use bunsen::errors::{
    BunsenBlame,
    BunsenError,
    BunsenResult,
};
use bunsen_app::choose::run_model_help;
use clap::builder::RangedU64ValueParser;

use crate::{
    images::output::{
        ImagesModelArgs,
        ImagesRun,
    },
    support::ModelTask,
    video::{
        LiveDepthView,
        VideoDepthMode,
        VideoDepthTask,
    },
};

/// The bunsen-tool features `video depth live` needs, each with whether this
/// build has it: `ffmpeg` (the camera) and `preview` (the window).
pub const VIDEO_DEPTH_LIVE_FEATURES: [(&str, bool); 2] = [
    ("ffmpeg", cfg!(feature = "ffmpeg")),
    ("preview", cfg!(feature = "preview")),
];

/// Shows a camera's depth as it captures, with Video Depth Anything.
///
/// The camera is read by the `ffmpeg` on the PATH; a thread keeps only its
/// newest frame. The run paces itself by the model's time D over a block of
/// W frames (a window's 22 new frames; 1 streaming): it samples the newest
/// frame every D/W (at most `--fps` a second), so each block is captured
/// while the one before it runs, and shows each frame's depth one steady
/// delay after its capture, as evenly spaced as the frames were sampled.
/// It warms up first: a few seconds on the first frame. The window shows
/// the depth alone (`--view depth`) or beside the frame (`--view dual`), in
/// colour, near bright and warm, far dark and cool, over the frame's own
/// range. Closing the window, Esc, or Ctrl-C stops it. Needs a build with
/// the `ffmpeg` and `preview` features.
#[derive(clap::Args, Debug)]
#[command(after_long_help = run_model_help(<VideoDepthTask as ModelTask>::EXAMPLES))]
pub struct VideoDepthLiveCommand {
    #[clap(flatten)]
    model: ImagesModelArgs<VideoDepthTask>,

    /// The camera, as `ffmpeg` names it [default: /dev/video0, or 0 on macOS].
    ///
    /// `ffmpeg`'s capture device's name for it: a device file on Linux
    /// (`v4l2`); a device index or name on macOS (`avfoundation`); a device
    /// name on Windows (`dshow`), which has no default. `ffmpeg -sources
    /// v4l2` lists Linux's.
    #[arg(long, value_name = "DEVICE")]
    camera: Option<String>,

    /// The most frames a second to sample [default: the model's pace].
    ///
    /// It is the capture rate asked of the camera, too (the camera's own by
    /// default); on macOS, the camera's nearest mode rate at or above it,
    /// the only rates it opens at. The run samples the camera's newest frame
    /// every D/W, or every 1/N when that is longer, whatever rate the camera
    /// keeps. While N binds, a map is shown W/N + D + 8/N after its frame's
    /// capture windowed (1/N + D streaming), not 2D + 8·D/W: a block's W frames
    /// take W/N to capture before it runs.
    #[arg(long, value_name = "N", value_parser = parse_frame_rate)]
    fps: Option<f64>,

    /// The capture size, `WIDTHxHEIGHT`, one the camera offers [default: the
    /// camera's].
    #[arg(long, value_name = "WxH", value_parser = parse_frame_size)]
    size: Option<[usize; 2]>,

    /// How the model runs over the frames: by windows, or a frame at a time.
    ///
    /// `windowed` (the default, as `video depth run`'s): the model's windows
    /// of 32 frames, 22 new each, stitched. A window's 22 new frames are
    /// sampled over the time the window before them runs (D), and each map
    /// is shown 2D + 8·D/22 after its frame's capture: the window's run, its
    /// frames' capture, and the 8 maps the stitch holds for the next window.
    /// `streaming`: a frame at a time, its frame attentions over cached
    /// earlier frames (Video Depth Anything's streaming mode); each map is
    /// shown 2D after its frame's capture, D one frame's run.
    #[arg(long, value_enum, default_value_t = VideoDepthMode::Windowed)]
    mode: VideoDepthMode,

    /// What the window shows: depth, or the frame and its depth side by side.
    ///
    /// `depth` (the default): the depth alone. `dual`: the camera's frame,
    /// and its depth on its right.
    #[arg(long, value_enum, default_value_t = LiveDepthView::Depth)]
    view: LiveDepthView,

    /// The frames a window's per-frame parts run at once [default: 4].
    ///
    /// `windowed` mode only: it bounds the memory a window takes and changes
    /// no depth. `streaming` runs a frame at a time, and refuses this flag.
    #[arg(
        long,
        value_parser = RangedU64ValueParser::<usize>::new().range(1..),
    )]
    frame_chunk: Option<usize>,
}

/// `--fps`: a finite, positive count of frames a second.
fn parse_frame_rate(text: &str) -> Result<f64, String> {
    match text.parse::<f64>() {
        Ok(rate) if rate.is_finite() && rate > 0.0 => Ok(rate),
        _ => Err(format!("{text:?} is not a positive frame rate")),
    }
}

/// `--size`: `WIDTHxHEIGHT`, both positive, as `[height, width]`.
fn parse_frame_size(text: &str) -> Result<[usize; 2], String> {
    let refusal = || format!("{text:?} is not a size `WIDTHxHEIGHT`, as `640x480`");
    let (width, height) = text.split_once(['x', 'X']).ok_or_else(refusal)?;
    match (width.parse::<usize>(), height.parse::<usize>()) {
        (Ok(width), Ok(height)) if width > 0 && height > 0 => Ok([height, width]),
        _ => Err(refusal()),
    }
}

/// What `video depth live` runs with, from its flags.
#[derive(Clone, Debug, PartialEq)]
pub struct VideoDepthLiveSettings {
    /// The camera's device.
    pub camera: String,

    /// The windowed mode's frame chunk.
    pub frame_chunk: usize,
}

impl VideoDepthLiveCommand {
    /// The settings, from the flags, in a build that runs live.
    ///
    /// # Errors
    /// - [`Unsupported`](bunsen::errors::BunsenErrorCategory::Unsupported)/
    ///   [`User`](bunsen::errors::BunsenBlame::User) in a build without the
    ///   `ffmpeg` or `preview` feature, naming the ones missing, with the help
    ///   to build with them;
    /// - [`VideoDepthMode::try_frame_chunk`]'s: `--frame-chunk` with `--mode
    ///   streaming`;
    /// - [`Constraint`](bunsen::errors::BunsenErrorCategory::Constraint)/
    ///   [`User`](bunsen::errors::BunsenBlame::User) for no `--camera` on a
    ///   platform with no default camera (`default_camera`).
    pub fn try_settings(
        &self,
        default_camera: Option<&str>,
    ) -> BunsenResult<VideoDepthLiveSettings> {
        let missing: Vec<&str> = VIDEO_DEPTH_LIVE_FEATURES
            .iter()
            .filter(|(_, built)| !built)
            .map(|(feature, _)| *feature)
            .collect();
        if !missing.is_empty() {
            return Err(BunsenError::unsupported(format!(
                "`video depth live` needs bunsen-tool's `ffmpeg` and `preview` features; this \
                 build lacks {}",
                missing
                    .iter()
                    .map(|f| format!("`{f}`"))
                    .collect::<Vec<_>>()
                    .join(" and ")
            ))
            .with_blame(BunsenBlame::User)
            .with_help(
                "build with them: `cargo install bunsen-tool --features wgpu,ffmpeg,preview`",
            )
            .with_help("`video depth run` runs on a video's frames, saved"));
        }
        let frame_chunk = self.mode.try_frame_chunk(self.frame_chunk)?;
        let camera = self
            .camera
            .clone()
            .or_else(|| default_camera.map(str::to_string))
            .ok_or_else(|| {
                BunsenError::constraint("no camera named, and this platform has no default")
                    .with_blame(BunsenBlame::User)
                    .with_help("name one with `--camera`, as `ffmpeg`'s capture device names it")
            })?;
        Ok(VideoDepthLiveSettings {
            camera,
            frame_chunk,
        })
    }

    /// The platform's default camera, in a build with `ffmpeg`.
    fn default_camera() -> Option<&'static str> {
        #[cfg(feature = "ffmpeg")]
        {
            bunsen::kits::images::support::frames::FfmpegCameraConfig::default_device()
        }
        #[cfg(not(feature = "ffmpeg"))]
        {
            None
        }
    }

    /// Opens the camera, loads the model, opens the window, and shows the
    /// camera's depth until the window closes or Ctrl-C.
    pub fn run(&self) -> BunsenResult<()> {
        let mut settings = None;
        let Some(run) = self.model.start_checked(|| {
            settings = Some(self.try_settings(Self::default_camera())?);
            Ok(())
        })?
        else {
            return Ok(());
        };
        let settings = settings.expect("the check made the settings");
        self.try_run_live(run, &settings)
    }

    /// The live run, in a build with `ffmpeg` and `preview`.
    #[cfg(all(feature = "ffmpeg", feature = "preview"))]
    fn try_run_live(
        &self,
        run: ImagesRun,
        settings: &VideoDepthLiveSettings,
    ) -> BunsenResult<()> {
        use std::{
            sync::Arc,
            time::Instant,
        };

        use bunsen::{
            errors::{
                BunsenErrorCategory,
                ForeignResultExt,
            },
            kits::images::support::frames::{
                FfmpegCameraConfig,
                FfmpegFrames,
                ImageFrameSource,
            },
        };
        use bunsen_app::run::ModelRun;

        use crate::{
            images::{
                ImageTask,
                load_dense_model,
            },
            video::{
                LiveDepthRun,
                LiveDepthWindow,
                LiveFrameReader,
                LiveSystemClock,
                try_video_window,
            },
        };

        let ImagesRun {
            run:
                ModelRun {
                    cache,
                    device,
                    policy,
                },
            model,
        } = run;

        // The camera opens before the model loads: one that does not open
        // fails first.
        let camera = FfmpegCameraConfig::new(settings.camera.clone())
            .with_size(self.size)
            .with_frame_rate(self.fps);
        let source = FfmpegFrames::try_open_camera(&camera)?;
        let size = source.size();
        let rate = source.frame_rate();
        log::info!(
            "{}: {}x{} at {} frames/s",
            source.input(),
            size[1],
            size[0],
            rate.map_or_else(|| "?".to_string(), |r| r.to_string())
        );
        let loaded_at = Instant::now();
        let loaded = load_dense_model(ImageTask::VideoDepth, &model, &cache, &device, policy)?;
        let window = try_video_window(&model, loaded.model.dense_frames())?;
        log::info!(
            "{model}: windows of {window} frames; loaded in {:.1?}",
            loaded_at.elapsed()
        );
        let title = format!(
            "video depth live: {model}, {}",
            match self.mode {
                VideoDepthMode::Streaming => "streaming",
                VideoDepthMode::Windowed => "windowed",
            }
        );
        let window = LiveDepthWindow::try_open(&title, self.view.size(size))?;
        let reader = LiveFrameReader::try_spawn(source)?;
        {
            let slot = reader.slot().clone();
            ctrlc::set_handler(move || slot.close()).or_category(
                BunsenErrorCategory::Sys,
                "could not install the Ctrl-C handler",
            )?;
        }
        let mut sink = window.with_stop(reader.slot().clone());
        eprintln!(
            "# {}: warming up, then live; close the window, Esc or Ctrl-C to stop",
            settings.camera
        );
        LiveDepthRun {
            model: loaded.model.as_ref(),
            card: &loaded.card,
            device: &device,
            mode: self.mode,
            frame_chunk: settings.frame_chunk,
            view: self.view,
            max_rate: self.fps,
            clock: Arc::new(LiveSystemClock),
        }
        .try_run(reader, &mut sink)?;
        Ok(())
    }

    /// The live run, refused: a build without `ffmpeg` or `preview`
    /// ([`try_settings`](Self::try_settings) refuses it first).
    #[cfg(not(all(feature = "ffmpeg", feature = "preview")))]
    fn try_run_live(
        &self,
        _run: ImagesRun,
        _settings: &VideoDepthLiveSettings,
    ) -> BunsenResult<()> {
        Err(BunsenError::invariant(
            "`video depth live` ran in a build without its features",
        ))
    }
}

#[cfg(test)]
mod tests {
    use bunsen::errors::testing::ErrorMatcher;
    use clap::Parser;

    use super::*;

    /// `video depth live`'s flags alone.
    #[derive(Parser)]
    struct Live {
        #[command(flatten)]
        live: VideoDepthLiveCommand,
    }

    fn parse(args: &[&str]) -> Result<VideoDepthLiveCommand, clap::Error> {
        Live::try_parse_from(std::iter::once("live").chain(args.iter().copied())).map(|l| l.live)
    }

    /// The flags' defaults: no camera (the platform's at run time), no rate
    /// or size (the camera's), windowed, the depth view, no frame chunk.
    #[test]
    fn test_defaults() {
        let live = parse(&[]).unwrap();
        assert_eq!(live.camera, None);
        assert_eq!(live.fps, None);
        assert_eq!(live.size, None);
        assert_eq!(live.mode, VideoDepthMode::Windowed);
        assert_eq!(live.view, LiveDepthView::Depth);
        assert_eq!(live.frame_chunk, None);
    }

    /// Every flag parses; `--size` is `WIDTHxHEIGHT`, kept as `[height,
    /// width]`; bad rates, sizes, chunks, modes and views are refused.
    #[test]
    fn test_flags() {
        let live = parse(&[
            "--camera",
            "/dev/video2",
            "--fps",
            "15",
            "--size",
            "640x480",
            "--mode",
            "windowed",
            "--view",
            "depth",
            "--frame-chunk",
            "8",
            "--model",
            "video-depth-anything-small",
        ])
        .unwrap();
        assert_eq!(live.camera.as_deref(), Some("/dev/video2"));
        assert_eq!(live.fps, Some(15.0));
        assert_eq!(live.size, Some([480, 640]));
        assert_eq!(live.mode, VideoDepthMode::Windowed);
        assert_eq!(live.view, LiveDepthView::Depth);
        assert_eq!(live.frame_chunk, Some(8));
        assert_eq!(
            parse(&["--size", "1280X720"]).unwrap().size,
            Some([720, 1280])
        );
        assert_eq!(parse(&["--fps", "7.5"]).unwrap().fps, Some(7.5));
        for refused in [
            &["--fps", "0"][..],
            &["--fps", "-30"],
            &["--fps", "inf"],
            &["--fps", "fast"],
            &["--size", "640"],
            &["--size", "0x480"],
            &["--size", "640x"],
            &["--size", "axb"],
            &["--frame-chunk", "0"],
            &["--mode", "live"],
            &["--view", "both"],
            &["frames/"],
        ] {
            assert!(parse(refused).is_err(), "{refused:?}");
        }
    }

    /// In a build with both features, the settings: the camera named or the
    /// platform's; the frame chunk windowed mode's, streaming refusing one;
    /// no camera at all refused.
    #[cfg(all(feature = "ffmpeg", feature = "preview"))]
    #[test]
    fn test_settings() {
        let settings = parse(&[])
            .unwrap()
            .try_settings(Some("/dev/video0"))
            .unwrap();
        assert_eq!(
            settings,
            VideoDepthLiveSettings {
                camera: "/dev/video0".into(),
                frame_chunk: 4,
            }
        );
        let settings = parse(&["--camera", "1", "--frame-chunk", "2"])
            .unwrap()
            .try_settings(None)
            .unwrap();
        assert_eq!(settings.camera, "1");
        assert_eq!(settings.frame_chunk, 2);
        ErrorMatcher::constraint()
            .blame(BunsenBlame::User)
            .message_contains("--mode streaming")
            .assert_err(
                &parse(&["--mode", "streaming", "--frame-chunk", "2"])
                    .unwrap()
                    .try_settings(Some("/dev/video0")),
            );
        ErrorMatcher::constraint()
            .blame(BunsenBlame::User)
            .message_contains("no camera named")
            .report_contains("--camera")
            .assert_err(&parse(&[]).unwrap().try_settings(None));
        if cfg!(target_os = "linux") {
            assert_eq!(VideoDepthLiveCommand::default_camera(), Some("/dev/video0"));
        }
    }

    /// In a build without `ffmpeg` or `preview`, every run is refused before
    /// any other check, naming the features missing and how to build with
    /// them.
    #[cfg(not(all(feature = "ffmpeg", feature = "preview")))]
    #[test]
    fn test_refused_without_its_features() {
        let missing: Vec<String> = VIDEO_DEPTH_LIVE_FEATURES
            .iter()
            .filter(|(_, built)| !built)
            .map(|(f, _)| format!("`{f}`"))
            .collect();
        for args in [&[][..], &["--frame-chunk", "2"]] {
            ErrorMatcher::unsupported()
                .blame(BunsenBlame::User)
                .message_contains(&format!("this build lacks {}", missing.join(" and ")))
                .report_contains("--features wgpu,ffmpeg,preview")
                .assert_err(&parse(args).unwrap().try_settings(Some("/dev/video0")));
        }
    }
}
