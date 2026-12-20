//! A video file's frames, or a camera's, decoded by an `ffmpeg` binary.

use alloc::collections::VecDeque;
use core::fmt;
use std::{
    ffi::OsString,
    fs,
    io,
    path::Path,
    process::{
        Command,
        ExitStatus,
        Stdio,
    },
};

use burn::config::Config;
use ffmpeg_sidecar::{
    child::FfmpegChild,
    command::FfmpegCommand,
    event::{
        FfmpegEvent,
        LogLevel,
        OutputVideoFrame,
    },
    iter::FfmpegIterator,
};
use image::RgbImage;

use super::ImageFrameSource;
use crate::errors::{
    BunsenBlame,
    BunsenError,
    BunsenResult,
    ConstraintError,
    LookupError,
    LookupProblem,
    sys_at,
    sys_op,
};

/// The program [`FfmpegFrames`] runs, found on the `PATH`.
///
/// Never a copy beside the running executable, and never downloaded: the
/// host provides `ffmpeg`, or the source fails to open.
pub const FFMPEG_PROGRAM: &str = "ffmpeg";

/// How many of `ffmpeg`'s last error lines an error carries in its details.
const ERROR_LINES_KEPT: usize = 16;

/// The `ffmpeg` output arguments every [`FfmpegFrames`] decodes with: the
/// input's first video stream, each decoded frame once in decode order
/// (`passthrough`: none dropped or repeated to a frame rate), converted to
/// packed 8-bit RGB (`rgb24`) at its own size, raw, to stdout.
///
/// They are the flags `validation/tools/gen_vda_fixtures.py` extracts the
/// validation clip's PNG frames with, so a frame read here is the pixels of
/// the PNG it extracts.
const OUTPUT_ARGS: [&str; 9] = [
    "-map",
    "0:v:0",
    "-fps_mode",
    "passthrough",
    "-f",
    "rawvideo",
    "-pix_fmt",
    "rgb24",
    "-",
];

/// A camera, as [`FfmpegFrames::try_open_camera`] opens it through the
/// platform's `ffmpeg` capture device: `v4l2` on Linux, `avfoundation` on
/// macOS, `dshow` on Windows.
///
/// The Linux (`v4l2`) and macOS (`avfoundation`) forms are tested; the
/// Windows form follows `ffmpeg`'s device documentation
/// (<https://ffmpeg.org/ffmpeg-devices.html>) and is untested.
///
/// On macOS, [`FfmpegFrames::try_open_camera`] first lists the camera's modes
/// (each a size and a range of rates), and captures at a mode's top rate:
/// `avfoundation` opens a camera at no other, and its default (29.97) is one
/// few Mac cameras offer.
#[derive(Config, Debug, PartialEq)]
pub struct FfmpegCameraConfig {
    /// The camera, as the platform's capture device names it: a device file
    /// on Linux (`/dev/video0`); a device index or name on macOS (`0`, or
    /// `FaceTime HD Camera`); a device name on Windows (`Integrated Camera`,
    /// or `video=Integrated Camera`). `ffmpeg -sources v4l2` (`avfoundation`
    /// prints its devices with `-list_devices true -f avfoundation -i ""`,
    /// `dshow` with `-list_devices true -f dshow -i dummy`) lists them.
    pub device: String,

    /// The capture size, `[height, width]`: one the camera offers; its
    /// default when `None`.
    #[config(default = "None")]
    pub size: Option<[usize; 2]>,

    /// The capture rate, frames a second: one the camera offers; its default
    /// when `None`.
    ///
    /// On macOS, [`FfmpegFrames::try_open_camera`] asks the camera for the
    /// lowest of its modes' top rates at or above it (the highest of them when
    /// none is, or when `None`).
    #[config(default = "None")]
    pub frame_rate: Option<f64>,
}

impl FfmpegCameraConfig {
    /// The platform's first camera, when it has a name for one: `/dev/video0`
    /// on Linux, `0` (the first device) on macOS; `None` elsewhere (Windows
    /// names a camera by its name).
    pub fn default_device() -> Option<&'static str> {
        cfg_select! {
            target_os = "linux" => Some("/dev/video0"),
            target_os = "macos" => Some("0"),
            _ => None,
        }
    }

    /// The `ffmpeg` input arguments that open the camera:
    /// `-f <device> [-framerate <rate>] [-video_size <width>x<height>] -i
    /// <input>`.
    ///
    /// On macOS, a rate is also the input's `-r <rate>`: `avfoundation`
    /// stamps frames in microseconds, and with no `-r` its stream's rate is
    /// `1000k`, which `ffmpeg-sidecar` does not parse (its frames would never
    /// be read). The frames are stamped at the rate, each still passed through
    /// once.
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Errors
    /// - [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), a
    ///   [`ConstraintError`], for an empty `device`, a zero side in `size`, or
    ///   a `frame_rate` that is not finite and positive;
    /// - [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) on a
    ///   platform other than Linux, macOS and Windows.
    pub fn try_input_args(&self) -> BunsenResult<Vec<String>> {
        if self.device.is_empty() {
            return Err(ConstraintError::zero_or_empty("FfmpegCameraConfig", "device").into());
        }
        if let Some(size) = self.size
            && size.contains(&0)
        {
            return Err(ConstraintError::zero_or_empty("FfmpegCameraConfig", "size").into());
        }
        if let Some(rate) = self.frame_rate
            && !(rate.is_finite() && rate > 0.0)
        {
            return Err(ConstraintError::out_of_range(
                "FfmpegCameraConfig",
                "frame_rate",
                rate,
                "(0, inf)",
            )
            .into());
        }
        let (format, input) = Self::try_platform_input(&self.device)?;
        let mut args = vec!["-f".to_string(), format.to_string()];
        if let Some(rate) = self.frame_rate {
            args.extend(["-framerate".to_string(), rate.to_string()]);
            if cfg!(target_os = "macos") {
                args.extend(["-r".to_string(), rate.to_string()]);
            }
        }
        if let Some([height, width]) = self.size {
            args.extend(["-video_size".to_string(), format!("{width}x{height}")]);
        }
        args.extend(["-i".to_string(), input]);
        Ok(args)
    }

    /// The config to open on macOS: its rate one of the camera's modes' top
    /// rates ([`avfoundation_rate`]), from the modes `ffmpeg` lists for it;
    /// 30 when it lists none.
    ///
    /// # Errors
    /// The [`FfmpegFrames`] spawn errors of `ffmpeg`.
    fn try_avfoundation_config(&self) -> BunsenResult<Self> {
        let modes = try_avfoundation_modes(FFMPEG_PROGRAM, &self.device)?;
        let rate = avfoundation_rate(&modes, self.size, self.frame_rate);
        let rate = match rate {
            Some(rate) => rate,
            None => {
                log::warn!(
                    "camera {}: ffmpeg lists no modes for it; asking for 30 frames/s",
                    self.device
                );
                AVFOUNDATION_FALLBACK_RATE
            }
        };
        if let Some(wanted) = self.frame_rate
            && (wanted - rate).abs() >= AVFOUNDATION_RATE_TOLERANCE
        {
            log::info!(
                "camera {}: captures at {rate} frames/s, not {wanted}: avfoundation opens a \
                 camera only at a mode's top rate",
                self.device
            );
        }
        Ok(self.clone().with_frame_rate(Some(rate)))
    }

    /// The platform's capture device, and `device` as its input names it.
    fn try_platform_input(device: &str) -> BunsenResult<(&'static str, String)> {
        cfg_select! {
            target_os = "linux" => Ok(("v4l2", device.to_string())),
            // Untested: ffmpeg-devices' `avfoundation`, a video device alone.
            target_os = "macos" => Ok(("avfoundation", device.to_string())),
            // Untested: ffmpeg-devices' `dshow`, which takes `video=<name>`.
            target_os = "windows" => Ok((
                "dshow",
                if device.starts_with("video=") {
                    device.to_string()
                } else {
                    format!("video={device}")
                },
            )),
            _ => Err(BunsenError::unsupported(format!(
                "camera {device}: this platform has no `ffmpeg` capture device bunsen knows \
                 (v4l2, avfoundation, dshow)"
            ))),
        }
    }
}

/// The rate a macOS camera is asked for when `ffmpeg` lists no modes for it.
const AVFOUNDATION_FALLBACK_RATE: f64 = 30.0;

/// How near a rate is to a mode's top rate for `avfoundation` to take it.
const AVFOUNDATION_RATE_TOLERANCE: f64 = 0.01;

/// A capture mode `avfoundation` lists for a camera: its size, and its top
/// rate (the only one it opens the mode at).
#[derive(Clone, Copy, Debug, PartialEq)]
struct AvfoundationMode {
    /// `[height, width]`.
    size: [usize; 2],
    /// Frames a second.
    max_rate: f64,
}

/// The modes in `ffmpeg`'s log of a camera it would not open:
/// `  1280x720@[15.000000 30.000000]fps` lines.
fn parse_avfoundation_modes(log: &str) -> Vec<AvfoundationMode> {
    log.lines()
        .filter_map(|line| {
            // `<width>x<height>@[<min>` and `<max>]fps`, the line's last two
            // words.
            let mut words = line.split_whitespace().rev();
            let max = words.next()?.strip_suffix("]fps")?;
            let (size, _min) = words.next()?.split_once("@[")?;
            let (width, height) = size.split_once('x')?;
            let mode = AvfoundationMode {
                size: [height.parse().ok()?, width.parse().ok()?],
                max_rate: max.parse().ok()?,
            };
            (mode.max_rate.is_finite() && mode.max_rate > 0.0).then_some(mode)
        })
        .collect()
}

/// The top rate to ask of a camera of `modes`: of the modes of `size` (all
/// of them when `None`, or when none is that size), the lowest top rate at or
/// above `wanted`, or the highest when none is or `wanted` is `None`; `None`
/// when there are no modes.
fn avfoundation_rate(
    modes: &[AvfoundationMode],
    size: Option<[usize; 2]>,
    wanted: Option<f64>,
) -> Option<f64> {
    let sized: Vec<f64> = modes
        .iter()
        .filter(|m| size.is_none_or(|s| m.size == s))
        .map(|m| m.max_rate)
        .collect();
    let rates = if sized.is_empty() {
        modes.iter().map(|m| m.max_rate).collect()
    } else {
        sized
    };
    let highest = rates.iter().copied().reduce(f64::max)?;
    let Some(wanted) = wanted else {
        return Some(highest);
    };
    Some(
        rates
            .iter()
            .copied()
            .filter(|&r| r >= wanted - AVFOUNDATION_RATE_TOLERANCE)
            .reduce(f64::min)
            .unwrap_or(highest),
    )
}

/// The modes `program` lists for the `avfoundation` camera `device`: asked
/// for a rate no camera offers, `ffmpeg` refuses it, and lists them.
///
/// # Errors
/// The [`FfmpegFrames`] spawn errors of `program`.
fn try_avfoundation_modes(
    program: &str,
    device: &str,
) -> BunsenResult<Vec<AvfoundationMode>> {
    let output = Command::new(program)
        .args(["-hide_banner", "-nostdin", "-f", "avfoundation"])
        .args(["-framerate", "0.001", "-i", device])
        .args(["-frames:v", "0", "-f", "null", "-"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .output()
        .map_err(FfmpegFrames::spawn_error(program))?;
    Ok(parse_avfoundation_modes(&String::from_utf8_lossy(
        &output.stderr,
    )))
}

/// What an [`FfmpegFrames`] reads, which sorts its failures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FfmpegInputKind {
    /// A video file: one `ffmpeg` cannot decode is
    /// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed).
    File,
    /// A camera: one `ffmpeg` cannot open or read is a
    /// [`Sys`](crate::errors::BunsenErrorCategory::Sys) failure of the host.
    Camera,
}

/// A video file's frames, or a camera's, decoded by an `ffmpeg` binary on the
/// `PATH` ([`FFMPEG_PROGRAM`]), in order, each to 8-bit RGB: an
/// [`ImageFrameSource`] (feature `ffmpeg`).
///
/// `ffmpeg` runs as a child process, decodes the input's first video stream,
/// and writes each frame raw (`rgb24`) to a pipe, which this reads one frame
/// at a time; `ffmpeg` decodes ahead only as far as the pipe holds, so the
/// clip is never in memory. Each frame is its decoded size: every frame of a
/// stream is one size.
///
/// - [`try_open_file`](Self::try_open_file): a video file, any container and
///   codec the `ffmpeg` decodes. Its count of frames is not known until it is
///   read ([`frames_left`](ImageFrameSource::frames_left) is `None`).
/// - [`try_open_camera`](Self::try_open_camera): a camera
///   ([`FfmpegCameraConfig`]), which never ends.
///
/// The [`frame_rate`](ImageFrameSource::frame_rate) is the stream's as
/// `ffmpeg` prints it, to two decimals (`29.58` for `355/12`).
///
/// Dropping the source stops `ffmpeg`: the child is killed and reaped, so no
/// process is left running, and no zombie.
///
/// # Errors
/// Each item, in a frame's place:
/// - when `ffmpeg` stops with a failure: a video file's
///   [`Malformed`](crate::errors::BunsenErrorCategory::Malformed) (a frame that
///   does not decode stops a file's decode: `-xerror`), a camera's
///   [`Sys`](crate::errors::BunsenErrorCategory::Sys) (blamed on the
///   [`Environment`](crate::errors::BunsenBlame::Environment)), naming the
///   frames read, with `ffmpeg`'s last error lines as details; the source ends
///   there;
/// - an [`Invariant`](crate::errors::BunsenErrorCategory::Invariant) for a
///   frame that is not the stream's size.
pub struct FfmpegFrames {
    /// What `ffmpeg` reads, as messages name it.
    input: String,
    kind: FfmpegInputKind,
    child: FfmpegChild,
    events: FfmpegIterator,
    process_id: u32,
    size: [usize; 2],
    frame_rate: Option<f64>,
    frames_read: usize,
    /// `ffmpeg`'s last error lines.
    errors: VecDeque<String>,
    /// Whether the child has been reaped.
    finished: bool,
}

impl FfmpegFrames {
    /// The frames of the video file at `path`: its first video stream, every
    /// frame, in order.
    ///
    /// `ffmpeg` starts here and reads the file's headers, so a file it cannot
    /// read fails here, not at the first frame.
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Errors
    /// - [`Absent`](crate::errors::BunsenErrorCategory::Absent), naming it, for
    ///   a `path` that is not there (or another category, as [`sys_at`] sorts
    ///   the io failure);
    /// - [`Absent`](crate::errors::BunsenErrorCategory::Absent)/
    ///   [`Environment`](crate::errors::BunsenBlame::Environment) when no
    ///   `ffmpeg` is on the `PATH`, with the help to install one;
    /// - [`Malformed`](crate::errors::BunsenErrorCategory::Malformed) for a
    ///   file `ffmpeg` reads no video stream from (not a video, a video of no
    ///   video stream, a codec it lacks), with `ffmpeg`'s error lines as
    ///   details.
    pub fn try_open_file(path: impl AsRef<Path>) -> BunsenResult<Self> {
        let path = path.as_ref();
        fs::metadata(path).map_err(sys_at("read", path))?;
        // `-xerror`: a frame that does not decode stops the decode, and is an
        // error in its place, not a frame concealed or dropped.
        let mut args: Vec<OsString> = vec!["-xerror".into(), "-i".into(), path.into()];
        args.extend(OUTPUT_ARGS.map(OsString::from));
        Self::try_spawn(
            FFMPEG_PROGRAM,
            path.display().to_string(),
            FfmpegInputKind::File,
            args,
        )
    }

    /// A camera's frames, as it captures them, until the source is dropped.
    ///
    /// `ffmpeg` starts here and opens the camera, so a camera it cannot open
    /// fails here. A frame the camera garbles is `ffmpeg`'s to conceal: a live
    /// stream does not stop for one.
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Errors
    /// - [`FfmpegCameraConfig::try_input_args`]';
    /// - on Linux, [`Absent`](crate::errors::BunsenErrorCategory::Absent),
    ///   naming it, for a device file that is not there;
    /// - [`Absent`](crate::errors::BunsenErrorCategory::Absent)/
    ///   [`Environment`](crate::errors::BunsenBlame::Environment) when no
    ///   `ffmpeg` is on the `PATH`, with the help to install one;
    /// - [`Sys`](crate::errors::BunsenErrorCategory::Sys)/
    ///   [`Environment`](crate::errors::BunsenBlame::Environment) for a camera
    ///   `ffmpeg` cannot open (busy, or no such size or rate), with `ffmpeg`'s
    ///   error lines as details.
    pub fn try_open_camera(config: &FfmpegCameraConfig) -> BunsenResult<Self> {
        // Checked before `ffmpeg` lists a macOS camera's modes.
        config.try_input_args()?;
        let macos;
        let config = if cfg!(target_os = "macos") {
            macos = config.try_avfoundation_config()?;
            &macos
        } else {
            config
        };
        let input = config.try_input_args()?;
        if cfg!(target_os = "linux") {
            fs::metadata(&config.device).map_err(sys_at("open", &config.device))?;
        }
        let mut args: Vec<OsString> = input.into_iter().map(OsString::from).collect();
        args.extend(OUTPUT_ARGS.map(OsString::from));
        Self::try_spawn(
            FFMPEG_PROGRAM,
            format!("camera {}", config.device),
            FfmpegInputKind::Camera,
            args,
        )
    }

    /// The first line of `ffmpeg -version`: the `ffmpeg` on the `PATH`
    /// these sources run (`ffmpeg version 8.0.1 ...`).
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Errors
    /// [`Absent`](crate::errors::BunsenErrorCategory::Absent)/
    /// [`Environment`](crate::errors::BunsenBlame::Environment) when no
    /// `ffmpeg` is on the `PATH`, with the help to install one; a
    /// [`Sys`](crate::errors::BunsenErrorCategory::Sys) failure when it does
    /// not run.
    pub fn try_ffmpeg_version() -> BunsenResult<String> {
        Self::try_program_version(FFMPEG_PROGRAM)
    }

    /// What `ffmpeg` reads, as messages name it: the file's path, or
    /// `camera <device>`.
    pub fn input(&self) -> &str {
        &self.input
    }

    /// Each frame's `[height, width]`.
    pub fn size(&self) -> [usize; 2] {
        self.size
    }

    /// The frames read so far.
    pub fn frames_read(&self) -> usize {
        self.frames_read
    }

    /// The `ffmpeg` child's process id.
    pub fn process_id(&self) -> u32 {
        self.process_id
    }

    /// `program -version`'s first line.
    fn try_program_version(program: &str) -> BunsenResult<String> {
        let output = Command::new(program)
            .arg("-version")
            .stdin(Stdio::null())
            .output()
            .map_err(Self::spawn_error(program))?;
        if !output.status.success() {
            return Err(BunsenError::sys(format!(
                "`{program} -version` failed ({})",
                output.status
            ))
            .with_blame(BunsenBlame::Environment));
        }
        Ok(String::from_utf8_lossy(&output.stdout)
            .lines()
            .next()
            .unwrap_or_default()
            .to_string())
    }

    /// Sorts the failure to start `program`: not found is no `ffmpeg` on the
    /// `PATH`, the host's to fix.
    fn spawn_error(program: &str) -> impl FnOnce(io::Error) -> BunsenError + '_ {
        move |error| {
            if error.kind() == io::ErrorKind::NotFound {
                BunsenError::absent(
                    LookupError::path(program, LookupProblem::Missing).with_source(error),
                )
                .with_message(format!(
                    "no `{program}` on the PATH: a video file's or a camera's frames are \
                     decoded by one"
                ))
                .with_blame(BunsenBlame::Environment)
                .with_help(
                    "install ffmpeg (the system's `ffmpeg` package, or \
                     https://ffmpeg.org/download.html) and put its `ffmpeg` on the PATH; \
                     bunsen never downloads one",
                )
            } else {
                sys_op("start ffmpeg")(error).with_blame(BunsenBlame::Environment)
            }
        }
    }

    /// Starts `program` with `args` (after its log settings) and reads its
    /// log up to the output stream, whose size and rate the frames have.
    fn try_spawn(
        program: &str,
        input: String,
        kind: FfmpegInputKind,
        args: Vec<OsString>,
    ) -> BunsenResult<Self> {
        let mut command = FfmpegCommand::new_with_path(program);
        // No banner, no progress lines, and no reading of stdin (which also
        // keeps `ffmpeg-sidecar` from adding `-n`).
        command.args(["-hide_banner", "-nostats", "-nostdin"]);
        command.args(args);
        let mut child = command.spawn().map_err(Self::spawn_error(program))?;
        let process_id = child.as_inner().id();
        let events = child.iter().map_err(|e| {
            BunsenError::invariant(format!("{input}: ffmpeg's log is not piped: {e}"))
        });
        let events = match events {
            Ok(events) => events,
            Err(e) => {
                let _ = child.kill();
                let _ = child.as_inner_mut().wait();
                return Err(e);
            }
        };
        let mut frames = Self {
            input,
            kind,
            child,
            events,
            process_id,
            size: [0, 0],
            frame_rate: None,
            frames_read: 0,
            errors: VecDeque::new(),
            finished: false,
        };
        frames.try_read_output_stream()?;
        Ok(frames)
    }

    /// Reads `ffmpeg`'s log up to its output stream, and takes the frames'
    /// size and rate from it.
    fn try_read_output_stream(&mut self) -> BunsenResult<()> {
        loop {
            match self.events.next() {
                Some(FfmpegEvent::ParsedOutputStream(stream)) => {
                    let Some(video) = stream.video_data() else {
                        continue;
                    };
                    if stream.format != "rawvideo" || video.pix_fmt != "rgb24" {
                        return Err(BunsenError::invariant(format!(
                            "{}: ffmpeg writes {} {}, not rawvideo rgb24",
                            self.input, stream.format, video.pix_fmt
                        )));
                    }
                    self.size = [video.height as usize, video.width as usize];
                    // The rate as `ffmpeg` printed it (`29.58`), not the
                    // nearest f32's widening (`29.579999923706055`).
                    let rate: f64 = video.fps.to_string().parse().unwrap_or(f64::NAN);
                    self.frame_rate = (rate.is_finite() && rate > 0.0).then_some(rate);
                    return Ok(());
                }
                Some(event) => self.note(event),
                None => {
                    let status = self.reap();
                    let message = match self.kind {
                        FfmpegInputKind::File => {
                            format!("{}: ffmpeg reads no video stream from it", self.input)
                        }
                        FfmpegInputKind::Camera => {
                            format!("{}: ffmpeg could not open it", self.input)
                        }
                    };
                    return Err(self.failure(message, status));
                }
            }
        }
    }

    /// Keeps an error line of `ffmpeg`'s log.
    fn note(
        &mut self,
        event: FfmpegEvent,
    ) {
        if let FfmpegEvent::Log(LogLevel::Error | LogLevel::Fatal, line)
        | FfmpegEvent::Error(line) = event
        {
            log::debug!("{}: ffmpeg: {line}", self.input);
            if self.errors.len() == ERROR_LINES_KEPT {
                self.errors.pop_front();
            }
            self.errors.push_back(line);
        }
    }

    /// Waits for the child to exit, and reaps it; its exit status, when the
    /// wait does not fail.
    fn reap(&mut self) -> Option<ExitStatus> {
        self.finished = true;
        self.child.as_inner_mut().wait().ok()
    }

    /// The error for `ffmpeg`'s failure, `message`, of its kind: its `status`
    /// and last error lines as details.
    fn failure(
        &self,
        message: String,
        status: Option<ExitStatus>,
    ) -> BunsenError {
        let error = match self.kind {
            FfmpegInputKind::File => BunsenError::malformed(message),
            FfmpegInputKind::Camera => {
                BunsenError::sys(message).with_blame(BunsenBlame::Environment)
            }
        };
        let status = match status {
            Some(status) => format!("ffmpeg exited: {status}"),
            None => "ffmpeg's exit status could not be read".to_string(),
        };
        let lines: Vec<&str> = self.errors.iter().map(String::as_str).collect();
        error.with_details(format!("{status}\n{}", lines.join("\n")))
    }

    /// The `index`th frame, from `ffmpeg`'s raw frame.
    fn try_frame(
        &self,
        index: usize,
        frame: OutputVideoFrame,
    ) -> BunsenResult<RgbImage> {
        let [height, width] = self.size;
        let found = [frame.height as usize, frame.width as usize];
        if found != self.size {
            return Err(BunsenError::invariant(format!(
                "{}: frame {index} is {found:?}, not the stream's {:?}",
                self.input, self.size
            )));
        }
        RgbImage::from_raw(width as u32, height as u32, frame.data).ok_or_else(|| {
            BunsenError::invariant(format!(
                "{}: frame {index} is not {height}x{width} rgb24",
                self.input
            ))
        })
    }
}

impl fmt::Debug for FfmpegFrames {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        f.debug_struct("FfmpegFrames")
            .field("input", &self.input)
            .field("process_id", &self.process_id)
            .field("size", &self.size)
            .field("frame_rate", &self.frame_rate)
            .field("frames_read", &self.frames_read)
            .field("finished", &self.finished)
            .finish_non_exhaustive()
    }
}

impl Iterator for FfmpegFrames {
    type Item = BunsenResult<RgbImage>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.finished {
            return None;
        }
        loop {
            match self.events.next() {
                Some(FfmpegEvent::OutputFrame(frame)) => {
                    let index = self.frames_read;
                    self.frames_read += 1;
                    return Some(self.try_frame(index, frame));
                }
                Some(event) => self.note(event),
                None => {
                    let status = self.reap();
                    if status.is_some_and(|s| s.success()) {
                        return None;
                    }
                    let message = format!(
                        "{}: ffmpeg stopped at frame {}",
                        self.input, self.frames_read
                    );
                    return Some(Err(self.failure(message, status)));
                }
            }
        }
    }
}

impl ImageFrameSource for FfmpegFrames {
    fn frame_rate(&self) -> Option<f64> {
        self.frame_rate
    }
}

impl Drop for FfmpegFrames {
    /// Kills `ffmpeg` and reaps it, unless it has exited and been reaped.
    /// Its reader threads end as its pipes close.
    fn drop(&mut self) {
        if !self.finished {
            let _ = self.child.kill();
            let _ = self.child.as_inner_mut().wait();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use bunsen_test_images::CALLE_MORELOS;
    use image::Rgb;

    use super::*;
    use crate::{
        errors::{
            BunsenErrorCategory,
            testing::ErrorMatcher,
        },
        kits::images::support::frames::ImageFileFrames,
    };

    /// The `ffmpeg` on the `PATH`, or `None`, saying the test is skipped.
    fn ffmpeg_or_skip(test: &str) -> Option<String> {
        match FfmpegFrames::try_ffmpeg_version() {
            Ok(version) => Some(version),
            Err(e) => {
                eprintln!("{test}: skipped: {e}");
                None
            }
        }
    }

    /// Runs `ffmpeg` with `args`, quietly, and checks it succeeded.
    fn run_ffmpeg(args: &[&str]) {
        let status = Command::new(FFMPEG_PROGRAM)
            .args(["-v", "error", "-nostdin", "-y"])
            .args(args)
            .status()
            .unwrap();
        assert!(status.success(), "ffmpeg {args:?}: {status}");
    }

    /// `count` 16x12 frames, each one colour, frame `i`'s red `i * 20`.
    fn toy_frames(count: u8) -> Vec<RgbImage> {
        (0..count)
            .map(|i| RgbImage::from_pixel(16, 12, Rgb([i * 20, 255 - i, 7])))
            .collect()
    }

    /// `frames` as a losslessly coded video (raw RGB in NUT) at `dir/name`.
    fn write_toy_video(
        dir: &Path,
        name: &str,
        frames: &[RgbImage],
    ) -> PathBuf {
        for (i, frame) in frames.iter().enumerate() {
            frame.save(dir.join(format!("toy_{i:03}.png"))).unwrap();
        }
        let path = dir.join(name);
        let pattern = dir.join("toy_%03d.png");
        run_ffmpeg(&[
            "-framerate",
            "10",
            "-i",
            pattern.to_str().unwrap(),
            "-c:v",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            path.to_str().unwrap(),
        ]);
        path
    }

    /// The committed clip decodes to the pixels of the PNG frames the
    /// validation extracts from it (`gen_vda_fixtures.py`'s flags, with the
    /// same `ffmpeg`): 50 frames of 640x360, in order, at its rate.
    #[test]
    fn test_the_clip_is_its_extracted_frames() {
        let Some(version) = ffmpeg_or_skip("test_the_clip_is_its_extracted_frames") else {
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let pattern = dir.path().join("frame_%04d.png");
        run_ffmpeg(&[
            "-i",
            CALLE_MORELOS.path().to_str().unwrap(),
            "-map",
            "0:v:0",
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            "rgb24",
            "-start_number",
            "0",
            pattern.to_str().unwrap(),
        ]);
        let pngs = ImageFileFrames::try_from_dir(dir.path()).unwrap();
        assert_eq!(pngs.len(), CALLE_MORELOS.frames);

        let frames = FfmpegFrames::try_open_file(CALLE_MORELOS.path()).unwrap();
        assert_eq!(frames.size(), [CALLE_MORELOS.height, CALLE_MORELOS.width]);
        assert_eq!(frames.frames_left(), None);
        let [num, den] = CALLE_MORELOS.frame_rate;
        let rate = frames.frame_rate().unwrap();
        assert!((rate - num as f64 / den as f64).abs() < 0.01, "{rate}");
        assert_eq!(rate, 29.58);
        let mut count = 0;
        for (index, (frame, png)) in frames.zip(pngs).enumerate() {
            let (frame, png) = (frame.unwrap(), png.unwrap());
            assert_eq!(frame.dimensions(), (640, 360));
            assert!(
                frame == png,
                "frame {index} differs from its PNG ({version})"
            );
            count += 1;
        }
        assert_eq!(count, CALLE_MORELOS.frames);
    }

    /// Every frame, in order, as coded, and then nothing; the count read
    /// rises; the child is reaped at the end.
    #[test]
    fn test_frame_count_and_order() {
        if ffmpeg_or_skip("test_frame_count_and_order").is_none() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let want = toy_frames(7);
        let video = write_toy_video(dir.path(), "toy.nut", &want);
        let mut frames = FfmpegFrames::try_open_file(&video).unwrap();
        assert_eq!(frames.size(), [12, 16]);
        assert_eq!(frames.frame_rate(), Some(10.0));
        assert!(frames.input().ends_with("toy.nut"));
        let mut got = Vec::new();
        for item in frames.by_ref() {
            got.push(item.unwrap());
        }
        assert_eq!(got, want);
        assert_eq!(frames.frames_read(), 7);
        assert!(frames.next().is_none());
        assert!(frames.finished);
    }

    /// A video cut short: the frames before the cut, then an error in the
    /// next frame's place, naming it, with `ffmpeg`'s lines; then nothing.
    #[test]
    fn test_a_cut_video_ends_in_an_error() {
        if ffmpeg_or_skip("test_a_cut_video_ends_in_an_error").is_none() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let want = toy_frames(7);
        let video = write_toy_video(dir.path(), "toy.nut", &want);
        let bytes = fs::read(&video).unwrap();
        let cut = dir.path().join("cut.nut");
        fs::write(&cut, &bytes[..bytes.len() / 2]).unwrap();

        let items: Vec<_> = FfmpegFrames::try_open_file(&cut).unwrap().collect();
        let (last, frames) = items.split_last().unwrap();
        assert!(!frames.is_empty() && frames.len() < 7, "{}", frames.len());
        for (frame, want) in frames.iter().zip(&want) {
            assert_eq!(frame.as_ref().unwrap(), want);
        }
        let e = last.as_ref().unwrap_err();
        assert_eq!(e.category(), BunsenErrorCategory::Malformed, "{e:#}");
        assert!(
            e.message()
                .contains(&format!("ffmpeg stopped at frame {}", frames.len())),
            "{e:#}"
        );
        assert!(e.details().unwrap().contains("ffmpeg exited"), "{e:#}");
    }

    /// A file that is not there is `Absent`, naming it, before `ffmpeg`
    /// starts.
    #[test]
    fn test_a_missing_file() {
        let dir = tempfile::tempdir().unwrap();
        ErrorMatcher::absent()
            .message_contains("gone.mp4")
            .assert_err(&FfmpegFrames::try_open_file(dir.path().join("gone.mp4")));
    }

    /// A file that is not a video, and a video of no video stream, are
    /// `Malformed` when opened, with `ffmpeg`'s lines.
    #[test]
    fn test_not_a_video() {
        if ffmpeg_or_skip("test_not_a_video").is_none() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let text = dir.path().join("notes.mp4");
        fs::write(&text, "not a video").unwrap();
        let e = FfmpegFrames::try_open_file(&text).unwrap_err();
        assert_eq!(e.category(), BunsenErrorCategory::Malformed, "{e:#}");
        assert!(
            e.message()
                .contains("notes.mp4: ffmpeg reads no video stream from it"),
            "{e:#}"
        );
        assert!(e.details().unwrap().contains("Invalid data found"), "{e:#}");

        let audio = dir.path().join("tone.wav");
        run_ffmpeg(&[
            "-f",
            "lavfi",
            "-i",
            "sine=duration=0.1",
            audio.to_str().unwrap(),
        ]);
        ErrorMatcher::malformed()
            .message_contains("tone.wav: ffmpeg reads no video stream")
            .assert_err(&FfmpegFrames::try_open_file(&audio));
    }

    /// No `ffmpeg` on the `PATH` is `Absent`, the environment's, with the
    /// help to install one; as `try_ffmpeg_version` says.
    #[test]
    fn test_no_ffmpeg_on_the_path() {
        let program = "bunsen-no-such-ffmpeg";
        let dir = tempfile::tempdir().unwrap();
        let clip = dir.path().join("clip.mp4");
        fs::write(&clip, "").unwrap();
        let args = vec!["-i".into(), clip.into()];
        for e in [
            FfmpegFrames::try_spawn(program, "clip".into(), FfmpegInputKind::File, args)
                .unwrap_err(),
            FfmpegFrames::try_program_version(program).unwrap_err(),
        ] {
            assert_eq!(e.category(), BunsenErrorCategory::Absent, "{e:#}");
            assert_eq!(e.blame(), BunsenBlame::Environment, "{e:#}");
            assert!(
                e.message()
                    .contains("no `bunsen-no-such-ffmpeg` on the PATH"),
                "{e:#}"
            );
            assert!(
                e.help().iter().any(|h| h.contains("never downloads")),
                "{e:#}"
            );
        }
    }

    /// Dropped mid-stream, the source kills `ffmpeg` and reaps it: its
    /// process is gone, not left running or a zombie.
    #[cfg(target_os = "linux")]
    #[test]
    fn test_drop_mid_stream_leaves_no_process() {
        if ffmpeg_or_skip("test_drop_mid_stream_leaves_no_process").is_none() {
            return;
        }
        let mut frames = FfmpegFrames::try_open_file(CALLE_MORELOS.path()).unwrap();
        frames.next().unwrap().unwrap();
        frames.next().unwrap().unwrap();
        let proc = PathBuf::from(format!("/proc/{}", frames.process_id()));
        assert!(proc.exists());
        drop(frames);
        assert!(!proc.exists(), "{} is still there", proc.display());
    }

    /// A camera's arguments: the platform's capture device, the rate and the
    /// size (`width x height`) before the input; bad settings refused.
    #[test]
    fn test_camera_input_args() {
        let config = FfmpegCameraConfig::new("/dev/video0".into())
            .with_size(Some([480, 640]))
            .with_frame_rate(Some(30.0));
        let args = config.try_input_args().unwrap();
        if cfg!(target_os = "linux") {
            assert_eq!(
                args,
                [
                    "-f",
                    "v4l2",
                    "-framerate",
                    "30",
                    "-video_size",
                    "640x480",
                    "-i",
                    "/dev/video0"
                ]
            );
            assert_eq!(FfmpegCameraConfig::default_device(), Some("/dev/video0"));
        }
        if cfg!(target_os = "macos") {
            assert_eq!(
                args,
                [
                    "-f",
                    "avfoundation",
                    "-framerate",
                    "30",
                    "-r",
                    "30",
                    "-video_size",
                    "640x480",
                    "-i",
                    "/dev/video0"
                ]
            );
            assert_eq!(FfmpegCameraConfig::default_device(), Some("0"));
        }
        let bare = FfmpegCameraConfig::new("0".into())
            .try_input_args()
            .unwrap();
        assert_eq!(bare.len(), 4);

        ErrorMatcher::constraint()
            .has_cause::<ConstraintError>()
            .assert_err(&FfmpegCameraConfig::new(String::new()).try_input_args());
        ErrorMatcher::constraint()
            .assert_err(&config.clone().with_size(Some([0, 640])).try_input_args());
        for rate in [0.0, -1.0, f64::NAN] {
            ErrorMatcher::constraint()
                .message_contains("frame_rate")
                .assert_err(&config.clone().with_frame_rate(Some(rate)).try_input_args());
        }
    }

    /// The modes in `ffmpeg`'s log of an `avfoundation` camera it would not
    /// open, as a FaceTime HD Camera's (`ffmpeg` 8): sizes and top rates;
    /// other lines skipped.
    #[test]
    fn test_parse_avfoundation_modes() {
        let log = "\
[in#0 @ 0x74bb010000] Selected framerate (0.001000) is not supported by the device.
[in#0 @ 0x74bb010000] Supported modes:
[in#0 @ 0x74bb010000]   1920x1080@[15.000000 30.000000]fps
[in#0 @ 0x74bb010000]   640x480@[1.000000 29.970030]fps
[in#0 @ 0x74bac20000] Error opening input: Input/output error
Error opening input file 0.
";
        assert_eq!(
            parse_avfoundation_modes(log),
            [
                AvfoundationMode {
                    size: [1080, 1920],
                    max_rate: 30.0
                },
                AvfoundationMode {
                    size: [480, 640],
                    max_rate: 29.97003
                },
            ]
        );
        assert_eq!(parse_avfoundation_modes(""), []);
    }

    /// A macOS camera's rate: the lowest top rate at or above the one wanted,
    /// of the modes of the size; else the highest.
    #[test]
    fn test_avfoundation_rate() {
        let mode = |height, width, max_rate| AvfoundationMode {
            size: [height, width],
            max_rate,
        };
        let modes = [
            mode(720, 1280, 30.0),
            mode(720, 1280, 60.0),
            mode(480, 640, 15.0),
        ];
        assert_eq!(avfoundation_rate(&modes, None, None), Some(60.0));
        assert_eq!(avfoundation_rate(&modes, None, Some(10.0)), Some(15.0));
        assert_eq!(avfoundation_rate(&modes, None, Some(20.0)), Some(30.0));
        assert_eq!(avfoundation_rate(&modes, None, Some(29.995)), Some(30.0));
        assert_eq!(avfoundation_rate(&modes, None, Some(120.0)), Some(60.0));
        assert_eq!(
            avfoundation_rate(&modes, Some([720, 1280]), Some(10.0)),
            Some(30.0)
        );
        assert_eq!(
            avfoundation_rate(&modes, Some([480, 640]), None),
            Some(15.0)
        );
        // No mode of the size: every mode's.
        assert_eq!(avfoundation_rate(&modes, Some([1, 1]), None), Some(60.0));
        assert_eq!(avfoundation_rate(&[], None, Some(30.0)), None);
    }

    /// A camera device file that is not there is `Absent`, naming it.
    #[cfg(target_os = "linux")]
    #[test]
    fn test_a_missing_camera() {
        ErrorMatcher::absent()
            .message_contains("/dev/bunsen-no-such-camera")
            .assert_err(&FfmpegFrames::try_open_camera(&FfmpegCameraConfig::new(
                "/dev/bunsen-no-such-camera".into(),
            )));
    }

    /// The platform's first camera gives 5 frames of one size. Needs a
    /// camera, so never in CI: `cargo test -p bunsen --features ffmpeg --lib
    /// test_camera_smoke -- --ignored --nocapture`, `BUNSEN_CAMERA` naming
    /// another device.
    #[test]
    #[ignore = "needs a camera"]
    fn test_camera_smoke() {
        let device = std::env::var("BUNSEN_CAMERA")
            .ok()
            .or_else(|| FfmpegCameraConfig::default_device().map(str::to_string))
            .expect("BUNSEN_CAMERA names the camera on this platform");
        let mut frames = FfmpegFrames::try_open_camera(&FfmpegCameraConfig::new(device))
            .unwrap_or_else(|e| panic!("{e:#}"));
        let size = frames.size();
        assert_eq!(frames.frames_left(), None);
        for index in 0..5 {
            let frame = frames
                .next()
                .unwrap()
                .unwrap_or_else(|e| panic!("frame {index}: {e:#}"));
            assert_eq!([frame.height() as usize, frame.width() as usize], size);
        }
        eprintln!(
            "{}: 5 frames of {size:?} at {:?} frames/s",
            frames.input(),
            frames.frame_rate()
        );
        let proc = PathBuf::from(format!("/proc/{}", frames.process_id()));
        drop(frames);
        assert!(!cfg!(target_os = "linux") || !proc.exists());
    }
}
