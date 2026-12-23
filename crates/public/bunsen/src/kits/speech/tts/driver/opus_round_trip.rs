//! [`OpusRoundTrip`]: a take through the Opus codec and back.

use alloc::{
    format,
    string::{
        String,
        ToString,
    },
    vec,
    vec::Vec,
};
use core::ops::RangeInclusive;
#[cfg(feature = "ffmpeg")]
use std::{
    io::{
        self,
        Write,
    },
    process::{
        Command,
        Stdio,
    },
    thread,
};

use burn::config::Config;

use super::TtsAudioStepOutput;
use crate::errors::{
    BunsenResult,
    ConstraintError,
    WithOkOrPanic,
};
#[cfg(feature = "ffmpeg")]
use crate::{
    errors::{
        BunsenBlame,
        BunsenError,
        LookupError,
        LookupProblem,
        sys_op,
    },
    kits::images::support::frames::FFMPEG_PROGRAM,
};

/// The rates an [`OpusRoundTrip`] runs at: those libopus encodes and decodes
/// at without resampling, so the decoded take is as long as the input.
pub const OPUS_SAMPLE_RATES: [u32; 5] = [8000, 12000, 16000, 24000, 48000];

/// The frame durations libopus encodes, in milliseconds (80, 100 and 120
/// from libopus 1.2).
pub const OPUS_FRAME_MS: [f64; 9] = [2.5, 5.0, 10.0, 20.0, 40.0, 60.0, 80.0, 100.0, 120.0];

/// The bitrates `ffmpeg`'s `libopus` encoder takes for one channel, in
/// bits a second.
pub const OPUS_MONO_BITRATES: RangeInclusive<u32> = 500..=256_000;

/// What libopus tunes an encoding for (`ffmpeg`'s `-application`).
#[derive(Config, Copy, Debug, PartialEq, Eq)]
pub enum OpusApplication {
    /// Speech: voice calls (`voip`).
    Voip,

    /// Fidelity to the input (`audio`).
    Audio,

    /// The least delay, no speech modes (`lowdelay`).
    LowDelay,
}

impl OpusApplication {
    /// Its name as `ffmpeg`'s `-application` takes it.
    pub fn ffmpeg_name(self) -> &'static str {
        match self {
            Self::Voip => "voip",
            Self::Audio => "audio",
            Self::LowDelay => "lowdelay",
        }
    }
}

/// How an Opus encoding spends its bitrate (`ffmpeg`'s `-vbr`).
#[derive(Config, Copy, Debug, PartialEq, Eq)]
pub enum OpusBitrateMode {
    /// A constant bitrate (`off`).
    Constant,

    /// A variable bitrate around the target (`on`).
    Variable,

    /// A variable bitrate held near the target (`constrained`).
    ConstrainedVariable,
}

impl OpusBitrateMode {
    /// Its name as `ffmpeg`'s `-vbr` takes it.
    pub fn ffmpeg_name(self) -> &'static str {
        match self {
            Self::Constant => "off",
            Self::Variable => "on",
            Self::ConstrainedVariable => "constrained",
        }
    }
}

/// A take through the Opus codec and back: encoded by libopus to an Ogg
/// stream and decoded again, both by an `ffmpeg` binary found on the `PATH`
/// (with the `ffmpeg` feature; nothing links against ffmpeg's or libopus'
/// libraries, and no binary is ever downloaded). A release that conditions
/// its output through a codec masters with one.
///
/// The round trip ([`try_apply`](Self::try_apply); `try_round_trip` with the
/// `ffmpeg` feature), for a mono take at a rate of [`OPUS_SAMPLE_RATES`]:
///
/// 1. the take is scaled by `min(1, prescale_peak / max(peak, 1e-9))`, its peak
///    its largest `|sample|`: a take louder than
///    [`prescale_peak`](Self::prescale_peak) is brought down to it, a quieter
///    one is left as it is; then rounded to little-endian `f32`;
/// 2. `ffmpeg` encodes it to an Ogg Opus stream
///    ([`ffmpeg_encode_args`](Self::ffmpeg_encode_args)), raw mono `f32le` on
///    its stdin, the stream on its stdout;
/// 3. `ffmpeg` decodes the stream back to raw mono `f32le`, by libopus
///    ([`ffmpeg_decode_args`](Self::ffmpeg_decode_args));
/// 4. the decoded take's first `n` samples (`n` the input's length) are divided
///    by the scale, in `f64`.
///
/// The defaults are Caramel-2's release (caramel.py's `_master_audio`):
/// 48 kbit/s, `voip`, 20 ms frames, a variable bitrate, and a 0.8
/// pre-scale peak.
///
/// Opus is lossy, and libopus' output differs between its versions: a round
/// trip repeats on one host, but not to the bit across hosts.
///
/// The two commands, at the defaults (the release's own):
///
/// ```text
/// ffmpeg -nostdin -hide_banner -loglevel error -f f32le -ar RATE -ac 1 -i - \
///     -c:a libopus -application voip -b:a 48000 -frame_duration 20 -vbr on -f ogg -
/// ffmpeg -nostdin -hide_banner -loglevel error -f ogg -c:a libopus -i - \
///     -f f32le -ar RATE -ac 1 -
/// ```
#[derive(Config, Debug, PartialEq)]
pub struct OpusRoundTrip {
    /// The target bitrate, in bits a second, in [`OPUS_MONO_BITRATES`].
    #[config(default = 48_000)]
    pub bitrate: u32,

    /// What the encoder tunes for.
    #[config(default = "OpusApplication::Voip")]
    pub application: OpusApplication,

    /// The frame duration, in milliseconds: one of [`OPUS_FRAME_MS`].
    #[config(default = 20.0)]
    pub frame_ms: f64,

    /// How the encoder spends its bitrate.
    #[config(default = "OpusBitrateMode::Variable")]
    pub bitrate_mode: OpusBitrateMode,

    /// A take louder than this peak is scaled down to it before the encoder
    /// and back up after; `> 0`, finite.
    #[config(default = 0.8)]
    pub prescale_peak: f64,
}

impl OpusRoundTrip {
    /// The floor of the peak the pre-scale divides by.
    const PEAK_FLOOR: f64 = 1e-9;

    /// Checks the settings at `sample_rate`, without running anything.
    ///
    /// # Errors
    /// A [`ConstraintError`] for a rate not in [`OPUS_SAMPLE_RATES`], a
    /// bitrate outside [`OPUS_MONO_BITRATES`], a frame duration not in
    /// [`OPUS_FRAME_MS`], or a pre-scale peak that is not finite and
    /// positive.
    pub fn try_check(
        &self,
        sample_rate: u32,
    ) -> BunsenResult<()> {
        if !OPUS_SAMPLE_RATES.contains(&sample_rate) {
            return Err(ConstraintError::out_of_range(
                "OpusRoundTrip",
                "sample_rate",
                sample_rate,
                format!("one of {OPUS_SAMPLE_RATES:?}"),
            )
            .into());
        }
        if !OPUS_MONO_BITRATES.contains(&self.bitrate) {
            return Err(ConstraintError::out_of_range(
                "OpusRoundTrip",
                "bitrate",
                self.bitrate,
                format!("{OPUS_MONO_BITRATES:?}"),
            )
            .into());
        }
        if !OPUS_FRAME_MS.contains(&self.frame_ms) {
            return Err(ConstraintError::out_of_range(
                "OpusRoundTrip",
                "frame_ms",
                self.frame_ms,
                format!("one of {OPUS_FRAME_MS:?}"),
            )
            .into());
        }
        if !(self.prescale_peak.is_finite() && self.prescale_peak > 0.0) {
            return Err(ConstraintError::out_of_range(
                "OpusRoundTrip",
                "prescale_peak",
                self.prescale_peak,
                "> 0, finite",
            )
            .into());
        }
        Ok(())
    }

    /// The arguments `ffmpeg` encodes a take at `sample_rate` with, after
    /// the program's name: raw mono `f32le` from stdin to an Ogg Opus
    /// stream on stdout.
    pub fn ffmpeg_encode_args(
        &self,
        sample_rate: u32,
    ) -> Vec<String> {
        let mut args = Self::ffmpeg_quiet_args();
        args.extend(Self::raw_format_args(sample_rate));
        args.extend(
            [
                "-i",
                "-",
                "-c:a",
                "libopus",
                "-application",
                self.application.ffmpeg_name(),
                "-b:a",
                &self.bitrate.to_string(),
                "-frame_duration",
                &self.frame_ms.to_string(),
                "-vbr",
                self.bitrate_mode.ffmpeg_name(),
                "-f",
                "ogg",
                "-",
            ]
            .map(String::from),
        );
        args
    }

    /// The arguments `ffmpeg` decodes an encoded take with, after the
    /// program's name: an Ogg Opus stream from stdin, by libopus, to raw
    /// mono `f32le` at `sample_rate` on stdout.
    pub fn ffmpeg_decode_args(
        &self,
        sample_rate: u32,
    ) -> Vec<String> {
        let mut args = Self::ffmpeg_quiet_args();
        args.extend(["-f", "ogg", "-c:a", "libopus", "-i", "-"].map(String::from));
        args.extend(Self::raw_format_args(sample_rate));
        args.push("-".into());
        args
    }

    /// No reading of the terminal, no banner, errors only.
    fn ffmpeg_quiet_args() -> Vec<String> {
        ["-nostdin", "-hide_banner", "-loglevel", "error"]
            .map(String::from)
            .to_vec()
    }

    /// Raw mono little-endian `f32` at `sample_rate`.
    fn raw_format_args(sample_rate: u32) -> Vec<String> {
        vec![
            "-f".into(),
            "f32le".into(),
            "-ar".into(),
            sample_rate.to_string(),
            "-ac".into(),
            "1".into(),
        ]
    }

    /// The scale the take is encoded at: see the type's docs.
    pub fn prescale(
        &self,
        samples: &[f64],
    ) -> f64 {
        let peak = samples.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
        (self.prescale_peak / peak.max(Self::PEAK_FLOOR)).min(1.0)
    }

    /// `samples` (mono, at `sample_rate`) through the round trip, or why it
    /// was skipped: bunsen built without its `ffmpeg` feature, or no
    /// `ffmpeg` on the `PATH`. A skipped take passes on as it was.
    ///
    /// # Errors
    /// As [`try_check`](Self::try_check) refuses the settings or the rate;
    /// as `ffmpeg` fails, or decodes fewer samples than it was given (see
    /// `try_round_trip`, with the `ffmpeg` feature).
    pub fn try_apply(
        &self,
        samples: &[f64],
        sample_rate: u32,
    ) -> BunsenResult<TtsAudioStepOutput> {
        self.try_check(sample_rate)?;
        cfg_select! {
            feature = "ffmpeg" => self.try_apply_with(FFMPEG_PROGRAM, samples, sample_rate),
            _ => {
                let _ = samples;
                Ok(TtsAudioStepOutput::Skipped(
                    "the Opus round trip is skipped: bunsen is built without its `ffmpeg` \
                     feature"
                        .into(),
                ))
            }
        }
    }

    /// [`try_apply`](Self::try_apply), panicking on its error.
    ///
    /// # Panics
    /// Where [`try_apply`](Self::try_apply) errors.
    pub fn apply(
        &self,
        samples: &[f64],
        sample_rate: u32,
    ) -> TtsAudioStepOutput {
        self.try_apply(samples, sample_rate).ok_or_panic()
    }

    /// [`try_apply`](Self::try_apply) by `program`.
    #[cfg(feature = "ffmpeg")]
    fn try_apply_with(
        &self,
        program: &str,
        samples: &[f64],
        sample_rate: u32,
    ) -> BunsenResult<TtsAudioStepOutput> {
        Ok(match self.try_run(program, samples, sample_rate)? {
            Some(y) => TtsAudioStepOutput::Applied(y),
            None => TtsAudioStepOutput::Skipped(format!(
                "the Opus round trip is skipped: no `{program}` on the PATH (bunsen never \
                 downloads one)"
            )),
        })
    }

    /// `samples` (mono, at `sample_rate`) through the round trip; see the
    /// type's docs. An empty take is returned as it is, `ffmpeg` unrun.
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Errors
    /// As [`try_check`](Self::try_check) refuses the settings or the rate;
    /// [`Absent`](crate::errors::BunsenErrorCategory::Absent)/
    /// [`Environment`](BunsenBlame::Environment) when no `ffmpeg` is on the
    /// `PATH`; [`Sys`](crate::errors::BunsenErrorCategory::Sys)/
    /// [`Environment`](BunsenBlame::Environment) when `ffmpeg` fails (one
    /// built without libopus among the causes, its error lines in the
    /// details) or decodes fewer samples than it was given.
    #[cfg(feature = "ffmpeg")]
    pub fn try_round_trip(
        &self,
        samples: &[f64],
        sample_rate: u32,
    ) -> BunsenResult<Vec<f64>> {
        self.try_check(sample_rate)?;
        self.try_run(FFMPEG_PROGRAM, samples, sample_rate)?
            .ok_or_else(|| {
                BunsenError::absent(LookupError::path(FFMPEG_PROGRAM, LookupProblem::Missing))
                    .with_message(format!(
                        "no `{FFMPEG_PROGRAM}` on the PATH: an Opus round trip is run by one"
                    ))
                    .with_blame(BunsenBlame::Environment)
                    .with_help(
                        "install ffmpeg built with libopus (the system's `ffmpeg` package, \
                         or https://ffmpeg.org/download.html) and put its `ffmpeg` on the \
                         PATH; bunsen never downloads one",
                    )
            })
    }

    /// [`try_round_trip`](Self::try_round_trip), panicking on its error.
    ///
    /// # Panics
    /// Where [`try_round_trip`](Self::try_round_trip) errors.
    #[cfg(feature = "ffmpeg")]
    pub fn round_trip(
        &self,
        samples: &[f64],
        sample_rate: u32,
    ) -> Vec<f64> {
        self.try_round_trip(samples, sample_rate).ok_or_panic()
    }

    /// The round trip by `program`; `None` when it is not on the `PATH`.
    #[cfg(feature = "ffmpeg")]
    fn try_run(
        &self,
        program: &str,
        samples: &[f64],
        sample_rate: u32,
    ) -> BunsenResult<Option<Vec<f64>>> {
        if samples.is_empty() {
            return Ok(Some(Vec::new()));
        }
        let scale = self.prescale(samples);
        let raw: Vec<u8> = samples
            .iter()
            .flat_map(|&v| ((v * scale) as f32).to_le_bytes())
            .collect();
        let Some(encoded) = Self::try_pipe(
            program,
            "encode",
            &self.ffmpeg_encode_args(sample_rate),
            raw,
        )?
        else {
            return Ok(None);
        };
        let Some(decoded) = Self::try_pipe(
            program,
            "decode",
            &self.ffmpeg_decode_args(sample_rate),
            encoded,
        )?
        else {
            return Ok(None);
        };
        let (chunks, _) = decoded.as_chunks::<4>();
        if chunks.len() < samples.len() {
            return Err(BunsenError::sys(format!(
                "ffmpeg decoded {} of the take's {} samples from its Opus round trip",
                chunks.len(),
                samples.len()
            ))
            .with_blame(BunsenBlame::Environment));
        }
        Ok(Some(
            chunks[..samples.len()]
                .iter()
                .map(|&c| f64::from(f32::from_le_bytes(c)) / scale)
                .collect(),
        ))
    }

    /// `program args`, `input` on its stdin, its stdout read whole; `None`
    /// when `program` is not on the `PATH`.
    #[cfg(feature = "ffmpeg")]
    fn try_pipe(
        program: &str,
        what: &str,
        args: &[String],
        input: Vec<u8>,
    ) -> BunsenResult<Option<Vec<u8>>> {
        let spawned = Command::new(program)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn();
        let mut child = match spawned {
            Ok(child) => child,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => {
                return Err(sys_op("start ffmpeg")(e).with_blame(BunsenBlame::Environment));
            }
        };
        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| BunsenError::invariant("ffmpeg's stdin is not piped"))?;
        // Written from a thread while stdout is read here, so neither pipe
        // fills while the other waits.
        let writer = thread::spawn(move || stdin.write_all(&input));
        let output = child
            .wait_with_output()
            .map_err(|e| sys_op("run ffmpeg")(e).with_blame(BunsenBlame::Environment))?;
        let written = writer
            .join()
            .map_err(|_| BunsenError::invariant("ffmpeg's stdin writer panicked"))?;
        if !output.status.success() {
            return Err(BunsenError::sys(format!(
                "ffmpeg's Opus {what} failed ({})",
                output.status
            ))
            .with_blame(BunsenBlame::Environment)
            .with_details(String::from_utf8_lossy(&output.stderr).trim().to_string())
            .with_help(
                "the Opus round trip needs an ffmpeg built with libopus \
                 (`ffmpeg -hide_banner -encoders` lists `libopus`)",
            ));
        }
        written.map_err(|e| sys_op("write to ffmpeg")(e).with_blame(BunsenBlame::Environment))?;
        Ok(Some(output.stdout))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errors::testing::ErrorMatcher;

    /// The defaults are the release's settings, and its commands: caramel.py's
    /// `_master_audio` runs `ffmpeg` with these arguments (its `-b:a 48k`
    /// written out).
    #[test]
    fn test_release_defaults_and_commands() {
        let opus = OpusRoundTrip::new();
        assert_eq!(opus.bitrate, 48_000);
        assert_eq!(opus.application, OpusApplication::Voip);
        assert_eq!(opus.frame_ms, 20.0);
        assert_eq!(opus.bitrate_mode, OpusBitrateMode::Variable);
        assert_eq!(opus.prescale_peak, 0.8);
        let quiet = "-nostdin -hide_banner -loglevel error";
        let format = "-f f32le -ar 48000 -ac 1";
        assert_eq!(
            opus.ffmpeg_encode_args(48_000).join(" "),
            format!(
                "{quiet} {format} -i - -c:a libopus -application voip -b:a 48000 \
                 -frame_duration 20 -vbr on -f ogg -"
            )
        );
        assert_eq!(
            opus.ffmpeg_decode_args(48_000).join(" "),
            format!("{quiet} -f ogg -c:a libopus -i - {format} -")
        );
        let other = OpusRoundTrip::new()
            .with_application(OpusApplication::LowDelay)
            .with_frame_ms(2.5)
            .with_bitrate_mode(OpusBitrateMode::ConstrainedVariable)
            .ffmpeg_encode_args(16_000)
            .join(" ");
        assert!(other.contains("-ar 16000"), "{other}");
        assert!(other.contains("-application lowdelay"), "{other}");
        assert!(other.contains("-frame_duration 2.5"), "{other}");
        assert!(other.contains("-vbr constrained"), "{other}");
    }

    /// A take louder than the pre-scale peak is brought down to it; a
    /// quieter one, and silence, are left as they are.
    #[test]
    fn test_prescale() {
        let opus = OpusRoundTrip::new();
        assert_eq!(opus.prescale(&[0.1, -1.6, 0.4]), 0.5);
        assert_eq!(opus.prescale(&[0.1, -0.8]), 1.0);
        assert_eq!(opus.prescale(&[0.1, -0.3]), 1.0);
        assert_eq!(opus.prescale(&[0.0; 4]), 1.0);
        assert_eq!(opus.prescale(&[]), 1.0);
    }

    /// The settings are checked at the rate: a rate libopus resamples, a
    /// bitrate `ffmpeg` refuses, a frame duration libopus has no frame for,
    /// or a pre-scale peak that is not positive and finite.
    #[test]
    fn test_check() {
        for rate in OPUS_SAMPLE_RATES {
            OpusRoundTrip::new().try_check(rate).unwrap();
        }
        for rate in [44_100, 22_050, 8] {
            ErrorMatcher::constraint()
                .constraint_on("OpusRoundTrip", "sample_rate")
                .assert_err(&OpusRoundTrip::new().try_check(rate));
            ErrorMatcher::constraint()
                .constraint_on("OpusRoundTrip", "sample_rate")
                .assert_err(&OpusRoundTrip::new().try_apply(&[0.5], rate));
        }
        for bitrate in [499, 256_001] {
            ErrorMatcher::constraint()
                .constraint_on("OpusRoundTrip", "bitrate")
                .assert_err(&OpusRoundTrip::new().with_bitrate(bitrate).try_check(48_000));
        }
        for frame_ms in [0.0, 3.0, 25.0, 240.0] {
            ErrorMatcher::constraint()
                .constraint_on("OpusRoundTrip", "frame_ms")
                .assert_err(
                    &OpusRoundTrip::new()
                        .with_frame_ms(frame_ms)
                        .try_check(48_000),
                );
        }
        for peak in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            ErrorMatcher::constraint()
                .constraint_on("OpusRoundTrip", "prescale_peak")
                .assert_err(
                    &OpusRoundTrip::new()
                        .with_prescale_peak(peak)
                        .try_check(48_000),
                );
        }
    }

    /// The settings round-trip through their config's JSON.
    #[test]
    fn test_config_round_trip() {
        let opus = OpusRoundTrip::new()
            .with_application(OpusApplication::Audio)
            .with_bitrate_mode(OpusBitrateMode::Constant);
        let json = serde_json::to_string(&opus).unwrap();
        assert_eq!(serde_json::from_str::<OpusRoundTrip>(&json).unwrap(), opus);
    }

    /// Without the `ffmpeg` feature the round trip is skipped, saying why.
    #[cfg(not(feature = "ffmpeg"))]
    #[test]
    fn test_skipped_without_the_feature() {
        let TtsAudioStepOutput::Skipped(why) = OpusRoundTrip::new().apply(&[0.5; 8], 48_000) else {
            panic!("skipped without the feature");
        };
        assert!(why.contains("without its `ffmpeg` feature"), "{why}");
    }

    /// With no `ffmpeg` on the `PATH` the round trip is skipped, saying why.
    #[cfg(feature = "ffmpeg")]
    #[test]
    fn test_skipped_without_the_binary() {
        let program = "bunsen-no-such-ffmpeg";
        let TtsAudioStepOutput::Skipped(why) = OpusRoundTrip::new()
            .try_apply_with(program, &[0.5; 8], 48_000)
            .unwrap()
        else {
            panic!("skipped without the binary");
        };
        assert!(
            why.contains("no `bunsen-no-such-ffmpeg` on the PATH"),
            "{why}"
        );
        // An empty take needs no `ffmpeg`.
        assert_eq!(
            OpusRoundTrip::new()
                .try_apply_with(program, &[], 48_000)
                .unwrap(),
            TtsAudioStepOutput::Applied(Vec::new())
        );
    }

    /// `ffmpeg -version`'s first line, or `None` (saying so) when there is
    /// no `ffmpeg` on the `PATH`.
    #[cfg(feature = "ffmpeg")]
    fn ffmpeg_or_skip(test: &str) -> Option<String> {
        use crate::kits::images::support::frames::FfmpegFrames;
        match FfmpegFrames::try_ffmpeg_version() {
            Ok(version) => Some(version),
            Err(e) => {
                eprintln!("{test}: skipped: {e}");
                None
            }
        }
    }

    /// A 440 Hz tone at each rate, loud and quiet: the round trip returns as
    /// many samples as it was given, its pre-scale undone (a take louder than
    /// the pre-scale peak comes back near its own level), and the tone above
    /// the codec's noise. Opus keeps no waveform to the sample, so the bound
    /// is loose: measured (2026-12-23, ffmpeg 8.0.1) 9.2 to 21.7 dB.
    #[cfg(feature = "ffmpeg")]
    #[test]
    fn test_round_trip() {
        if ffmpeg_or_skip("test_round_trip").is_none() {
            return;
        }
        let opus = OpusRoundTrip::new();
        for rate in OPUS_SAMPLE_RATES {
            for level in [1.5, 0.25] {
                let n = rate as usize / 5;
                let x: Vec<f64> = (0..n)
                    .map(|i| {
                        level
                            * (2.0 * core::f64::consts::PI * 440.0 * i as f64 / f64::from(rate))
                                .sin()
                    })
                    .collect();
                let y = opus.round_trip(&x, rate);
                assert_eq!(y.len(), n, "{rate}");
                // The steady part, past the codec's onset.
                let (a, b) = (&x[n / 4..], &y[n / 4..]);
                let signal: f64 = a.iter().map(|v| v * v).sum();
                let noise: f64 = a.iter().zip(b).map(|(u, v)| (u - v) * (u - v)).sum();
                let snr_db = 10.0 * (signal / noise).log10();
                assert!(snr_db > 3.0, "{rate} Hz at {level}: SNR {snr_db:.1} dB");
                let peak = b.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
                assert!((peak / level - 1.0).abs() < 0.2, "{rate} Hz: peak {peak}");
            }
        }
        assert!(opus.round_trip(&[], 48_000).is_empty());
    }
}
