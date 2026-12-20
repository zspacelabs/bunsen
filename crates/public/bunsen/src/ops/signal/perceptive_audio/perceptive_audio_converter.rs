//! Waveform to log-mel conversion.

use alloc::{
    string::ToString,
    vec::Vec,
};

use burn::{
    Tensor,
    config::Config,
    module::Module,
    prelude::TensorData,
    tensor::Device,
};
// `std` has these float methods inherently; `core` has them through `Float`.
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float;

use crate::{
    burner::module::ModuleInit,
    errors::{
        BunsenError,
        BunsenResult,
        ConstraintError,
        ResultContext,
        Rule,
    },
    ops::{
        math::LogBase,
        signal::{
            SlidingStft,
            SlidingStftConfig,
            SpectrumImpl,
            kernels::{
                mel::{
                    FilterNorm,
                    MelFilterbankConfig,
                    MelScale,
                },
                window::StftWindowConfig,
            },
        },
    },
};

/// How a chunk boundary is padded.
#[derive(Config, Copy, Debug, PartialEq, Eq)]
pub enum PaddingMode {
    /// No padding; framing starts at the first sample.
    None,

    /// Pad with zeros.
    Zero,

    /// Mirror the signal about its edge sample, matching `librosa`'s
    /// `center=True` and `numpy`'s `"reflect"`.
    Reflect,
}

impl PaddingMode {
    /// The padding this mode contributes at a stream boundary, in samples.
    ///
    /// `n_fft / 2` when it pads at all, matching `librosa`'s `center=True`.
    pub fn pad_len(
        &self,
        n_fft: usize,
    ) -> usize {
        match self {
            Self::None => 0,
            Self::Zero | Self::Reflect => n_fft / 2,
        }
    }
}

/// What the spectrum stage emits per bin.
#[derive(Config, Copy, Debug, PartialEq, Eq)]
pub enum SpectrumKind {
    /// `re² + im²`. The Whisper / `librosa` default.
    Power,

    /// `sqrt(re² + im²)`.
    Magnitude,
}

impl SpectrumKind {
    /// Converts a power spectrum into this kind.
    ///
    /// Power is what the DFT stage produces, so [`Power`](Self::Power) is the
    /// identity and [`Magnitude`](Self::Magnitude) takes the square root.
    pub fn power_to_spectrum<const D: usize>(
        &self,
        power: Tensor<D>,
    ) -> Tensor<D> {
        match self {
            Self::Power => power,
            Self::Magnitude => power.sqrt(),
        }
    }
}

/// A floor applied to log-mels, relative to a reference maximum.
///
/// Values below `reference - db` are lifted to `reference - db`, which is
/// Whisper's `maximum(log_spec, log_spec.max() - 8.0)`.
///
/// Applied by the caller with [`apply`](Self::apply), to a finished
/// spectrogram. It is deliberately not a [`PerceptiveAudioConverterConfig`]
/// field: [`PerWindowClamp`](Self::PerWindowClamp) reduces over whatever it is
/// handed,
/// so folding it into the pipeline would make a streamed run differ from a
/// whole-signal one. Clamp once, after joining.
#[derive(Config, Copy, Debug, PartialEq)]
pub enum RangeClamp {
    /// Reference is the maximum over the current call, per batch row.
    ///
    /// Note this is **not** a streaming homomorphism: the reference depends on
    /// how the signal was chunked, so `transform(a ++ b)` and
    /// `transform(a) ++ transform(b)` differ. Use [`Fixed`](Self::Fixed) when
    /// chunk-invariance matters.
    PerWindowClamp {
        /// The dynamic range to keep, in dB.
        db: f64,
    },

    /// Reference is a fixed value supplied by the caller.
    Fixed {
        /// The dynamic range to keep, in dB.
        db: f64,

        /// The reference maximum, in the post-log domain.
        reference: f64,
    },
}

impl RangeClamp {
    /// Applies the dynamic-range floor to already-logged values.
    ///
    /// Everything below `reference - db` is lifted to it, which is Whisper's
    /// `maximum(log_spec, log_spec.max() - 8.0)`.
    ///
    /// # Arguments
    /// * `x`: `[batch, frames, n_mels]` log-mels.
    pub fn apply(
        &self,
        x: Tensor<3>,
    ) -> Tensor<3> {
        match self {
            // A caller-supplied reference is a plain scalar floor, and the
            // only form that survives being chunked differently.
            Self::Fixed { db, reference } => x.clamp_min(reference - db),

            // Reduce over `[frames, n_mels]` but NOT over batch: each row is
            // an independent stream and must not see its neighbours' peaks.
            Self::PerWindowClamp { db } => {
                let dims = crate::contracts::unpack_shape_contract!(
                    ["batch", "frames", "n_mels"],
                    &x.dims()
                );
                let floor = x.clone().max_dims(&[1, 2]).sub_scalar(*db).expand(dims);
                x.max_pair(floor)
            }
        }
    }
}

/// An affine rescaling of compressed `mels`: `(v + bias) / div`.
///
/// Whisper uses `(log_spec + 4.0) / 4.0`.
///
/// Applied by the caller with [`apply`](Self::apply). Like
/// [`RangeClamp`], it is packaging for a particular model's input rather than
/// a mel-spectrogram parameter, so it is not a
/// [`PerceptiveAudioConverterConfig`] field.
#[derive(Config, Copy, Debug, PartialEq)]
pub struct AffineCompress {
    /// Added before the division.
    pub bias: f64,

    /// Divides the shifted value; must be non-zero.
    pub div: f64,
}

impl Default for AffineCompress {
    fn default() -> Self {
        Self {
            bias: 4.0,
            div: 4.0,
        }
    }
}

impl AffineCompress {
    /// Applies `(x + bias) / div` elementwise.
    pub fn apply<const D: usize>(
        &self,
        x: Tensor<D>,
    ) -> Tensor<D> {
        x.add_scalar(self.bias).div_scalar(self.div)
    }
}

/// Options for [`PerceptiveAudioConverter`].
///
/// Defaults reproduce `librosa`'s mel spectrogram: 16 kHz, a 400-sample
/// periodic Hann window, hop 160, 80 Slaney `mels` with Slaney area
/// normalization, a power spectrum, and `log10` over a `1e-10` floor.
/// Validated by
/// [`try_validate`](Self::try_validate), which
/// [`try_init`](crate::burner::module::ModuleInit::try_init) runs before
/// building anything.
#[derive(Config, Debug)]
pub struct PerceptiveAudioConverterConfig {
    // ---- spectral ----
    /// The signal sample rate, in Hz.
    #[config(default = 16000)]
    pub sample_rate: usize,

    /// The analysis window length, in samples.
    #[config(default = 400)]
    pub n_fft: usize,

    /// The analysis window.
    #[config(default = "StftWindowConfig::Hann { periodic: true }")]
    pub window: StftWindowConfig,

    /// Round the FFT length up to a power of two, zero-padding the windowed
    /// frame — Kaldi's `round_to_power_of_two`.
    ///
    /// This **changes the spectrum**: bin `k` moves from `k·sr/n_fft` to
    /// `k·sr/fft_len`, and the bin count changes with it. It is a distinct
    /// frontend flavour, not a way to make a non-power-of-two `n_fft` work
    /// with `burn`'s `rfft`.
    #[config(default = false)]
    pub pad_to_pow2: bool,

    // ---- mel ----
    /// The number of mel triangles.
    #[config(default = 80)]
    pub n_mels: usize,

    /// The low edge of the mel span, in Hz.
    #[config(default = 0.0)]
    pub f_min: f64,

    /// The high edge of the mel span, in Hz; defaults to Nyquist.
    #[config(default = "None")]
    pub f_max: Option<f64>,

    /// The frequency-to-mel warping curve.
    #[config(default = "MelScale::Slaney")]
    pub mel_scale: MelScale,

    /// Triangle area normalization.
    #[config(default = "FilterNorm::Slaney")]
    pub filter_norm: FilterNorm,

    /// Whether the mel bank consumes power or magnitude.
    #[config(default = "SpectrumKind::Power")]
    pub spectrum: SpectrumKind,

    // ---- framing ----
    /// The hop between consecutive frames, in samples.
    #[config(default = 160)]
    pub hop: usize,

    /// Padding applied once, before the first frame of a stream.
    #[config(default = "PaddingMode::Reflect")]
    pub start_padding: PaddingMode,

    /// Padding applied by `finish`, after the last sample of a stream.
    #[config(default = "PaddingMode::Reflect")]
    pub end_padding: PaddingMode,

    // ---- preprocessing ----
    /// Pre-emphasis coefficient `a`, applied as `y[n] = x[n] - a·x[n-1]`.
    ///
    /// **Not implemented yet** — [`try_validate`](Self::try_validate) rejects it
    /// rather than silently ignoring it. It needs one extra carried sample,
    /// which changes the streaming carry length.
    #[config(default = "None")]
    pub pre_emphasis: Option<f64>,

    /// Subtract each frame's mean before windowing.
    ///
    /// **Not implemented yet** — [`try_validate`](Self::try_validate) rejects it. It
    /// is per-frame, so it belongs inside framing rather than in the
    /// sample-domain preprocessing stage.
    #[config(default = false)]
    pub remove_dc: bool,

    // ---- compression ----
    /// The logarithm applied to the mel energies.
    #[config(default = "LogBase::Ten")]
    pub log_base: LogBase,

    /// Mel energies are clamped up to this before the log, so an all-zero
    /// frame yields a finite floor rather than `-inf`.
    #[config(default = 1e-10)]
    pub log_floor: f64,

    // ---- impl ----
    /// How the spectrum is computed: [`Auto`](SpectrumImpl::Auto) (the
    /// default), the FFT kernels where they run the `fft_len` on the device
    /// and [`DftMatmul`](SpectrumImpl::DftMatmul) elsewhere;
    /// [`DftMatmul`](SpectrumImpl::DftMatmul) at any `fft_len` on any device;
    /// [`Fft`](SpectrumImpl::Fft), the FFT kernels only (an error where they do
    /// not run); or [`Rfft`](SpectrumImpl::Rfft) for a power-of-two `fft_len`.
    #[config(default = "SpectrumImpl::Auto")]
    pub spectrum_impl: SpectrumImpl,
}

/// Common geometry for [`PerceptiveAudioConverterConfig`] and
/// [`PerceptiveAudioConverter`].
///
/// Lets test and reflective code read the framing geometry uniformly from a
/// config or from a live module, without caring which it has.
///
/// Deliberately narrow. Only values needed for that uniform access live here;
/// everything else — the mel span, the compression settings — stays on
/// [`PerceptiveAudioConverterConfig`], reachable from a module via
/// [`PerceptiveAudioConverter::options`].
pub trait PerceptiveAudioConverterMeta {
    /// The signal sample rate, in Hz.
    fn sample_rate(&self) -> usize;

    /// The Nyquist frequency, in Hz.
    fn nyquist(&self) -> f64 {
        self.sample_rate() as f64 / 2.0
    }

    /// The analysis window length, in samples.
    fn n_fft(&self) -> usize;

    /// The hop between consecutive frames, in samples.
    fn hop(&self) -> usize;

    /// The number of mel triangles, and so of output channels.
    fn n_mels(&self) -> usize;

    /// Whether the FFT length is rounded up to a power of two.
    fn pad_to_pow2(&self) -> bool;

    /// Padding applied once, before the first frame of a stream.
    fn start_padding(&self) -> PaddingMode;

    /// Padding applied by `finish`, after the last sample of a stream.
    fn end_padding(&self) -> PaddingMode;

    /// The FFT length actually transformed.
    ///
    /// `n_fft`, or the next power of two when
    /// [`pad_to_pow2`](Self::pad_to_pow2) is set.
    fn fft_len(&self) -> usize {
        if self.pad_to_pow2() {
            self.n_fft().next_power_of_two()
        } else {
            self.n_fft()
        }
    }

    /// The number of `rfft` frequency bins: `fft_len / 2 + 1`.
    fn n_bins(&self) -> usize {
        self.fft_len() / 2 + 1
    }

    /// The padding prepended at the start of a stream, in samples.
    ///
    /// Zero unless [`start_padding`](Self::start_padding) pads.
    fn start_pad_len(&self) -> usize {
        self.start_padding().pad_len(self.n_fft())
    }

    /// The smallest first chunk a `Reflect` start padding can mirror.
    ///
    /// Reflecting `n_fft / 2` samples reads `n_fft / 2 + 1` of them, so a
    /// shorter opening chunk cannot be padded.
    fn min_first_chunk(&self) -> usize {
        self.n_fft() / 2 + 1
    }
}

impl PerceptiveAudioConverterMeta for PerceptiveAudioConverterConfig {
    fn sample_rate(&self) -> usize {
        self.sample_rate
    }

    fn n_fft(&self) -> usize {
        self.n_fft
    }

    fn hop(&self) -> usize {
        self.hop
    }

    fn n_mels(&self) -> usize {
        self.n_mels
    }

    fn pad_to_pow2(&self) -> bool {
        self.pad_to_pow2
    }

    fn start_padding(&self) -> PaddingMode {
        self.start_padding
    }

    fn end_padding(&self) -> PaddingMode {
        self.end_padding
    }
}

impl Default for PerceptiveAudioConverterConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl PerceptiveAudioConverterConfig {
    /// The high edge of the mel span in Hz, resolving `None` to Nyquist.
    pub fn f_max_hz(&self) -> f64 {
        self.f_max.unwrap_or(self.nyquist())
    }

    /// Builds the host-side row-major `[n_mels, n_bins]` mel filterbank.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) if any triangle
    /// covers no `rfft` bin — see [`MelFilterbankConfig::try_to_vec`].
    pub fn try_to_filterbank_vec(&self) -> BunsenResult<Vec<f64>> {
        self.to_mel_filterbank_config()
            .try_to_vec()
            .context("building the mel filterbank")
    }

    /// Build the [`MelFilterbankConfig`] for the mel filterbank.
    pub fn to_mel_filterbank_config(&self) -> MelFilterbankConfig {
        MelFilterbankConfig {
            sample_rate: self.sample_rate,
            n_fft: self.fft_len(),
            n_mels: self.n_mels,
            f_range: self.f_min..self.f_max_hz(),
            scale: self.mel_scale,
            norm: self.filter_norm,
        }
    }

    /// Builds the host-side mel filterbank **transposed**, row-major
    /// `[n_bins, n_mels]`.
    ///
    /// This is the orientation [`PerceptiveAudioConverter`] stores, so a
    /// `[.., n_bins]` spectrum maps to `[.., n_mels]` by a plain matmul with
    /// no transpose in the hot path.
    ///
    /// # Errors
    ///
    /// See [`try_to_filterbank_vec`](Self::try_to_filterbank_vec).
    pub fn try_to_filterbank_vec_t(&self) -> BunsenResult<Vec<f64>> {
        let bank = self.try_to_filterbank_vec()?;
        let (n_mels, n_bins) = (self.n_mels, self.n_bins());

        let mut transposed = vec![0.0_f64; bank.len()];
        for i in 0..n_mels {
            for j in 0..n_bins {
                transposed[j * n_mels + i] = bank[i * n_bins + j];
            }
        }
        Ok(transposed)
    }

    /// Builds the host-side real-DFT tables, each row-major `[n_fft, n_bins]`.
    ///
    /// Returns `(cos, sin)` for the standard forward transform
    /// `X[k] = Σ x[n]·e^(-2πikn/fft_len)`, so the sine table carries the
    /// negative sign and `frame · cos` / `frame · sin` give `(re, im)`
    /// directly. This is the `numpy.fft.rfft` convention, matching the rest of
    /// [`ops::signal`](crate::ops::signal).
    ///
    /// Note the tables are `n_fft` rows, not `fft_len`: when `pad_to_pow2`
    /// widens the transform, the frame is conceptually zero-padded out to
    /// `fft_len`, and zeros contribute nothing to the sum. Folding the wider
    /// angle into `n_fft` rows gives the same spectrum without materializing
    /// the padding.
    ///
    /// Built in `f64` regardless of the tensor dtype — see the reduction note
    /// in the body.
    pub fn to_vec_dft_tables(&self) -> (Vec<f64>, Vec<f64>) {
        self.to_sliding_stft_config().to_vec_dft_tables()
    }

    /// The [`SlidingStftConfig`] the converter frames and transforms by: its
    /// window `n_fft` long, its hop, its transform `fft_len` long, by
    /// [`spectrum_impl`](Self::spectrum_impl).
    pub fn to_sliding_stft_config(&self) -> SlidingStftConfig {
        SlidingStftConfig::new()
            .with_win_len(self.n_fft)
            .with_hop(self.hop)
            .with_n_fft(self.fft_len())
            .with_window(self.window)
            .with_spectrum_impl(self.spectrum_impl)
    }

    /// Validates the scalar geometry.
    ///
    /// Does **not** build the filterbank, so it cannot see an empty mel
    /// triangle; [`try_to_filterbank_vec`](Self::try_to_filterbank_vec) reports
    /// that. `try_init` runs both.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause, if `sample_rate`, `n_fft`, `hop`, or
    /// `n_mels` is zero, if `hop > n_fft`, if `f_min >= f_max`, or if `f_max`
    /// exceeds Nyquist.
    ///
    /// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) if
    /// `pre_emphasis` is set or `remove_dc` is true: neither is implemented.
    pub fn try_validate(&self) -> BunsenResult<()> {
        const OWNER: &str = "PerceptiveAudioConverterConfig";
        if self.sample_rate == 0 {
            return Err(ConstraintError::zero_or_empty(OWNER, "sample_rate").into());
        }
        if self.n_fft == 0 {
            return Err(ConstraintError::zero_or_empty(OWNER, "n_fft").into());
        }
        if self.hop == 0 {
            return Err(ConstraintError::zero_or_empty(OWNER, "hop").into());
        }
        if self.hop > self.n_fft {
            return Err(ConstraintError::new(
                OWNER,
                "",
                Rule::Relation {
                    lhs: ("hop".into(), self.hop.to_string()),
                    op: "<=",
                    rhs: ("n_fft".into(), self.n_fft.to_string()),
                },
            )
            .into());
        }
        if self.n_mels == 0 {
            return Err(ConstraintError::zero_or_empty(OWNER, "n_mels").into());
        }

        let f_max = self.f_max_hz();
        let nyquist = self.nyquist();
        if f_max > nyquist {
            return Err(ConstraintError::new(
                OWNER,
                "",
                Rule::Relation {
                    lhs: ("f_max".into(), f_max.to_string()),
                    op: "<=",
                    rhs: ("Nyquist".into(), nyquist.to_string()),
                },
            )
            .into());
        }
        // Written out rather than `f_min >= f_max` so a NaN edge is rejected
        // too: `NaN >= x` is false, which would let it through to produce NaN
        // mel points.
        if self.f_min.is_nan() || f_max.is_nan() || self.f_min >= f_max {
            return Err(ConstraintError::new(
                OWNER,
                "",
                Rule::Relation {
                    lhs: ("f_min".into(), self.f_min.to_string()),
                    op: "<",
                    rhs: ("f_max".into(), f_max.to_string()),
                },
            )
            .into());
        }

        // Rejected rather than silently ignored. They would land between a
        // stream's carry and the framing, with the Kaldi-flavour work, where
        // they can be checked against `torchaudio.compliance.kaldi`.
        // Pre-emphasis also needs one extra carried sample, which changes the
        // streaming carry — not a change to make untested.
        if self.pre_emphasis.is_some() {
            return Err(BunsenError::unsupported(
                "PerceptiveAudioConverterConfig.pre_emphasis is not implemented",
            ));
        }
        if self.remove_dc {
            return Err(BunsenError::unsupported(
                "PerceptiveAudioConverterConfig.remove_dc is not implemented",
            ));
        }

        self.to_sliding_stft_config()
            .try_validate()
            .context("PerceptiveAudioConverterConfig's framing")
    }
}

impl ModuleInit<PerceptiveAudioConverter> for PerceptiveAudioConverterConfig {
    /// Initializes a [`PerceptiveAudioConverter`] on `device`.
    ///
    /// # Errors
    ///
    /// See [`try_validate`](PerceptiveAudioConverterConfig::try_validate) and
    /// [`try_to_filterbank_vec`](PerceptiveAudioConverterConfig::try_to_filterbank_vec).
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<PerceptiveAudioConverter> {
        self.try_validate()?;

        let (n_bins, n_mels) = (self.n_bins(), self.n_mels);

        // An empty mel triangle is a configuration error, and
        // `try_to_filterbank_vec_t` is where it surfaces — at init, not as a
        // silently dead output channel at forward time.
        let mel_t = Tensor::from_data(
            TensorData::new(self.try_to_filterbank_vec_t()?, [n_bins, n_mels]),
            device,
        );

        Ok(PerceptiveAudioConverter {
            options: self.clone(),
            stft: self.to_sliding_stft_config().try_init(device)?,
            mel_t,
        })
    }
}

/// Waveform to log-mel conversion module.
///
/// Built by [`PerceptiveAudioConverterConfig`]. Holds the precomputed analysis
/// constants; like [`SlidingStft`](crate::ops::signal::SlidingStft) these are
/// bare tensors rather than `Param`s, so they ride `to_device` but are neither
/// recorded nor visited.
///
/// Implements [`PerceptiveAudioConverterMeta`], so geometry reads the same here
/// as on the [`PerceptiveAudioConverterConfig`] it was built from.
#[derive(Module, Debug)]
pub struct PerceptiveAudioConverter {
    /// The options this was built from.
    ///
    /// `skip`ped: it is configuration, not module state, and carries no
    /// tensors for the derive to traverse.
    #[module(skip)]
    options: PerceptiveAudioConverterConfig,

    /// The framing and the spectrum's transform: a [`SlidingStft`] of window
    /// `n_fft`, transform `fft_len`
    /// ([`to_sliding_stft_config`](PerceptiveAudioConverterConfig::to_sliding_stft_config)).
    /// Its window is applied when framing, not folded into its tables, so
    /// every spectrum implementation sees the same windowed frames.
    pub stft: SlidingStft,

    /// The `[n_bins, n_mels]` mel filterbank, stored transposed.
    ///
    /// A `[.., n_bins]` spectrum becomes `[.., n_mels]` by a plain matmul.
    pub mel_t: Tensor<2>,
}

impl PerceptiveAudioConverter {
    /// The options this converter was built from.
    ///
    /// The escape hatch for everything [`PerceptiveAudioConverterMeta`]
    /// deliberately leaves out — the mel span, the compression settings.
    pub fn options(&self) -> &PerceptiveAudioConverterConfig {
        &self.options
    }

    /// The number of whole frames a `samples`-long signal yields.
    ///
    /// `(samples - n_fft) / hop + 1`, or zero when the signal is shorter than
    /// one window.
    pub fn frame_count(
        &self,
        samples: usize,
    ) -> usize {
        self.stft.frame_count(samples)
    }

    /// Frames a signal into consecutive windowed frames.
    ///
    /// Frame `f` covers `x[.., f * hop .. f * hop + n_fft]`, multiplied by the
    /// analysis window. Trailing samples that do not fill a whole frame are
    /// dropped — in a stream they belong to the carry, not to any frame.
    ///
    /// Stateless: the caller owns the padding and the carry.
    ///
    /// # Arguments
    /// * `x`: `[batch, samples]`, with `samples >= n_fft`.
    ///
    /// # Returns
    /// `[batch, frames, n_fft]` windowed frames, with
    /// `frames = (samples - n_fft) / hop + 1`.
    pub fn frame(
        &self,
        x: Tensor<2>,
    ) -> Tensor<3> {
        self.stft.frame(x)
    }

    /// Transforms windowed frames into a power or magnitude spectrum.
    ///
    /// The [`SlidingStft`]'s power spectrum, `re² + im²` (by its DFT tables
    /// under [`DftMatmul`](SpectrumImpl::DftMatmul)) — or its square root when
    /// [`SpectrumKind::Magnitude`] is configured.
    ///
    /// # Arguments
    /// * `frames`: `[batch, frames, n_fft]` windowed frames, from
    ///   [`frame`](Self::frame).
    ///
    /// # Returns
    /// `[batch, frames, n_bins]`.
    pub fn spectrum(
        &self,
        frames: Tensor<3>,
    ) -> Tensor<3> {
        let [batch, n_frames] = crate::contracts::unpack_shape_contract!(
            ["batch", "frames", "n_fft"],
            &frames.dims(),
            &["batch", "frames"],
            &[("n_fft", self.n_fft())],
        );
        let out = self
            .options
            .spectrum
            .power_to_spectrum(self.stft.power(frames));
        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            ["batch", "frames", "n_bins"],
            &out.dims(),
            &[
                ("batch", batch),
                ("frames", n_frames),
                ("n_bins", self.n_bins())
            ],
        );
        #[cfg(not(any(debug_assertions, test)))]
        let _ = (batch, n_frames);
        out
    }

    /// Maps a spectrum onto the mel scale.
    ///
    /// # Arguments
    /// * `spectrum`: `[batch, frames, n_bins]`, from
    ///   [`spectrum`](Self::spectrum).
    ///
    /// # Returns
    /// `[batch, frames, n_mels]` mel energies, before compression.
    pub fn mel(
        &self,
        spectrum: Tensor<3>,
    ) -> Tensor<3> {
        #[cfg(any(debug_assertions, test))]
        let [batch, n_frames] = crate::contracts::unpack_shape_contract!(
            ["batch", "frames", "n_bins"],
            &spectrum,
            &["batch", "frames"],
            &[("n_bins", self.n_bins())],
        );
        #[cfg(not(any(debug_assertions, test)))]
        let [batch, n_frames] = [spectrum.dims()[0], spectrum.dims()[1]];

        let (n_bins, n_mels) = (self.n_bins(), self.n_mels());

        let rows = batch * n_frames;
        let flat: Tensor<2> = spectrum.reshape([rows, n_bins]);

        // `mel_t` is stored `[n_bins, n_mels]`, so no transpose here.
        let out = flat.matmul(self.mel_t.clone());
        let out: Tensor<3> = out.reshape([batch, n_frames, n_mels]);

        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract!(
            ["batch", "frames", "n_mels"],
            &out,
            &[("batch", batch), ("frames", n_frames), ("n_mels", n_mels)],
        );

        out
    }

    /// Compresses mel energies into log-mels.
    ///
    /// Floors, takes the log, applies the optional dynamic-range clamp, then
    /// the optional affine tail. Shape is unchanged.
    ///
    /// The floor is applied *before* the log, so an all-zero frame yields
    /// `log(log_floor)` rather than `-inf`.
    ///
    /// # Arguments
    /// * `mels`: `[batch, frames, n_mels]` mel energies, from
    ///   [`mel`](Self::mel).
    pub fn compress(
        &self,
        mels: Tensor<3>,
    ) -> Tensor<3> {
        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract!(
            ["batch", "frames", "n_mels"],
            &mels,
            &[("n_mels", self.n_mels())],
        );

        let opts = &self.options;

        let x = mels.clamp_min(opts.log_floor);

        opts.log_base.apply(x)
    }

    /// Converts a whole signal to log-mels in one call.
    ///
    /// Chains [`frame`](Self::frame), [`spectrum`](Self::spectrum),
    /// [`mel`](Self::mel) and [`compress`](Self::compress). Stateless and
    /// unpadded: no start or end padding is applied, and trailing samples that
    /// do not fill a frame are dropped. The streaming form, which owns the
    /// padding and the carry, arrives with `MelConversionContext`.
    ///
    /// Note the result is `[batch, frames, n_mels]`: frames stay on the middle
    /// axis because that is the axis streaming chunks concatenate along. A
    /// consumer wanting channels-first `[batch, n_mels, seq]` transposes with
    /// `.swap_dims(1, 2)` at that boundary.
    ///
    /// # Arguments
    /// * `x`: `[batch, samples]`, with `samples >= n_fft`.
    pub fn forward(
        &self,
        x: Tensor<2>,
    ) -> Tensor<3> {
        self.compress(self.mel(self.spectrum(self.frame(x))))
    }
}

impl PerceptiveAudioConverterMeta for PerceptiveAudioConverter {
    fn sample_rate(&self) -> usize {
        self.options.sample_rate
    }

    fn n_fft(&self) -> usize {
        self.options.n_fft
    }

    fn hop(&self) -> usize {
        self.options.hop
    }

    fn n_mels(&self) -> usize {
        self.options.n_mels
    }

    fn pad_to_pow2(&self) -> bool {
        self.options.pad_to_pow2
    }

    fn start_padding(&self) -> PaddingMode {
        self.options.start_padding
    }

    fn end_padding(&self) -> PaddingMode {
        self.options.end_padding
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::Tolerance;
    use serial_test::serial;

    use super::*;
    use crate::{
        errors::{
            WithOkOrPanic,
            testing::ErrorMatcher,
        },
        ops::signal::{
            fft::fft_kernels_run,
            kernels::window::SamplingWindowBuilder,
        },
        support::testing::{
            ROUNDING,
            assert_close_to_vec,
            assert_meta,
            assert_tensor_close_to_vec,
            assert_tensors_close,
            cpu_device,
            guarded_performance_device,
            seeded_tensor,
            tensor_to_vec_as,
        },
    };

    /// The default converter, by [`DftMatmul`](SpectrumImpl::DftMatmul), holds
    /// a 400-point window, a `[201, 80]` transposed mel bank and `[400, 201]`
    /// DFT tables; `pad_to_pow2` widens the bins to 257 but keeps `n_fft` table
    /// rows.
    #[test]
    #[serial]
    fn test_converter_tensor_shapes() {
        let (device, _memory) = guarded_performance_device();
        let opts =
            PerceptiveAudioConverterConfig::default().with_spectrum_impl(SpectrumImpl::DftMatmul);
        let conv: PerceptiveAudioConverter = opts.try_init(&device).ok_or_panic();

        assert_eq!(conv.stft.window.dims(), [400]);
        assert_eq!(conv.mel_t.dims(), [201, 80]);
        assert_eq!(conv.stft.dft_cos.as_ref().unwrap().dims(), [400, 201]);
        assert_eq!(conv.stft.dft_sin.as_ref().unwrap().dims(), [400, 201]);

        // `pad_to_pow2` widens the transform, so the bin axis grows — but the
        // DFT tables keep `n_fft` rows, because the padding is zeros that
        // contribute nothing to the sum.
        let pow2: PerceptiveAudioConverter =
            opts.with_pad_to_pow2(true).try_init(&device).ok_or_panic();

        assert_eq!(pow2.stft.window.dims(), [400]);
        assert_eq!(pow2.mel_t.dims(), [257, 80]);
        assert_eq!(pow2.stft.dft_cos.as_ref().unwrap().dims(), [400, 257]);
    }

    /// The default converter computes its spectrum by
    /// [`Auto`](SpectrumImpl::Auto): the FFT kernels where they run its
    /// transform on the device, with no DFT tables, and
    /// [`DftMatmul`](SpectrumImpl::DftMatmul) elsewhere, at Whisper's 400 and
    /// `pad_to_pow2`'s 512 (Parakeet's and Sortformer's).
    #[test]
    #[serial]
    fn test_default_converter_spectrum_is_auto() {
        let (gpu, _memory) = guarded_performance_device();
        for device in [cpu_device(), gpu] {
            for pad_to_pow2 in [false, true] {
                let opts = PerceptiveAudioConverterConfig::default().with_pad_to_pow2(pad_to_pow2);
                assert_eq!(opts.spectrum_impl, SpectrumImpl::Auto);
                let conv: PerceptiveAudioConverter = opts.try_init(&device).ok_or_panic();
                let kernels = fft_kernels_run(&device, opts.fft_len());
                let want = match kernels {
                    true => SpectrumImpl::Fft,
                    false => SpectrumImpl::DftMatmul,
                };
                assert_eq!(conv.stft.spectrum_impl(), want, "{device:?}");
                assert_eq!(conv.stft.dft_cos.is_none(), kernels);
            }
        }
    }

    /// The converter's window, transposed mel bank and DFT tables (by
    /// [`DftMatmul`](SpectrumImpl::DftMatmul)) are the host-built ones from its
    /// config.
    #[test]
    #[serial]
    fn test_converter_tensors_match_host_reference() {
        let (device, _memory) = guarded_performance_device();
        let opts =
            PerceptiveAudioConverterConfig::default().with_spectrum_impl(SpectrumImpl::DftMatmul);
        let conv: PerceptiveAudioConverter = opts.try_init(&device).ok_or_panic();

        // The window is the same one `StftWindowConfig` builds on the host.
        assert_tensor_close_to_vec(
            &conv.stft.window,
            &opts.window.to_vec_window(opts.n_fft),
            Tolerance::absolute(1e-6),
        );

        // `mel_t` is the Stage-2 bank, transposed.
        assert_tensor_close_to_vec(
            &conv.mel_t,
            &opts.try_to_filterbank_vec_t().unwrap(),
            Tolerance::absolute(1e-6),
        );

        let (cos_table, sin_table) = opts.to_vec_dft_tables();
        assert_tensor_close_to_vec(
            &conv.stft.dft_cos.clone().unwrap(),
            &cos_table,
            Tolerance::absolute(1e-6),
        );
        assert_tensor_close_to_vec(
            &conv.stft.dft_sin.clone().unwrap(),
            &sin_table,
            Tolerance::absolute(1e-6),
        );
    }

    /// The DFT tables carry a sign and a layout convention that is easy to get
    /// backwards. Check them against `burn`'s own `rfft`.
    ///
    /// This can only run at a power-of-two `n_fft` — `rfft` rejects anything
    /// else, which is the whole reason `DftMatmul` exists — so it validates the
    /// convention at 512 and the default 400 geometry inherits it.
    #[test]
    #[serial]
    fn test_dft_tables_match_rfft() {
        use burn::tensor::{
            Distribution,
            signal::rfft,
        };

        let (device, _memory) = guarded_performance_device();
        let (n_fft, n_bins, batch) = (512, 257, 3);

        let opts = PerceptiveAudioConverterConfig::default()
            .with_n_fft(n_fft)
            .with_hop(128)
            .with_spectrum_impl(SpectrumImpl::DftMatmul);
        let conv: PerceptiveAudioConverter = opts.try_init(&device).ok_or_panic();
        assert_eq!(conv.stft.dft_cos.as_ref().unwrap().dims(), [n_fft, n_bins]);

        let frames: Tensor<2> = seeded_tensor(101, [batch, n_fft], Distribution::Default, &device);

        // `X[k] = Σ x[n]·e^(-2πikn/N)`, so the tables give `(re, im)` directly.
        let re = frames
            .clone()
            .matmul(conv.stft.dft_cos.clone().unwrap().clone());
        let im = frames
            .clone()
            .matmul(conv.stft.dft_sin.clone().unwrap().clone());

        let (re_ref, im_ref) = rfft(frames, 1, Some(n_fft));

        let tol = 1e-3;
        assert_tensors_close(&re, &re_ref, Tolerance::absolute(tol));
        assert_tensors_close(&im, &im_ref, Tolerance::absolute(tol));
    }

    /// The converter's `Module` traversal reaches its tensors: it reports its
    /// device, has no parameters, and keeps its values through `to_device`.
    #[test]
    #[serial]
    fn test_to_device_moves_every_tensor() {
        use burn::module::Module as _;

        let (device, _memory) = guarded_performance_device();
        let conv: PerceptiveAudioConverter = PerceptiveAudioConverterConfig::default()
            .try_init(&device)
            .ok_or_panic();

        let before = tensor_to_vec_as::<f64, _>(&conv.mel_t);

        // One device here, so this pins traversal rather than a real move: a
        // dropped derive or a stray `#[module(skip)]` on a tensor field drops
        // the entry.
        assert_eq!(conv.devices(), vec![device.clone()]);
        assert_eq!(conv.num_params(), 0);

        let moved = conv.clone().to_device(&device);
        assert_eq!(moved.devices(), vec![device]);
        assert_tensor_close_to_vec(&moved.mel_t, &before, ROUNDING);
        assert_eq!(moved.stft.window.dims(), conv.stft.window.dims());
        assert_eq!(moved.options().n_mels, conv.options().n_mels);
    }

    /// A deterministic sample in `[-1, 1]`, so f32 keeps ~1e-7.
    fn sample(
        row: usize,
        i: usize,
    ) -> f64 {
        (((row * 7919 + i * 104729) % 2003) as f64 / 1001.0) - 1.0
    }

    /// Host reference: frame `f` is `x[f*hop .. f*hop+n_fft]` times the window.
    fn host_frames(
        rows: &[Vec<f64>],
        n_fft: usize,
        hop: usize,
        window: &[f64],
        frames: usize,
    ) -> Vec<f64> {
        let mut out = Vec::with_capacity(rows.len() * frames * n_fft);
        for row in rows {
            for f in 0..frames {
                for n in 0..n_fft {
                    out.push(row[f * hop + n] * window[n]);
                }
            }
        }
        out
    }

    /// Builds `[batch, samples]` from [`sample`], and the matching host rows.
    fn signal(
        device: &burn::prelude::Device,
        batch: usize,
        samples: usize,
    ) -> (Tensor<2>, Vec<Vec<f64>>) {
        let rows: Vec<Vec<f64>> = (0..batch)
            .map(|r| (0..samples).map(|i| sample(r, i)).collect())
            .collect();
        let flat: Vec<f64> = rows.concat();
        let t = Tensor::from_data(TensorData::new(flat, [batch, samples]), device);
        (t, rows)
    }

    /// `frame_count` is 0 below one window, then one frame per whole hop past
    /// it; a ragged tail adds none.
    #[test]
    #[serial]
    fn test_frame_count() {
        let (device, _memory) = guarded_performance_device();
        let conv: PerceptiveAudioConverter = PerceptiveAudioConverterConfig::default()
            .try_init(&device)
            .ok_or_panic();

        // Shorter than one window yields nothing.
        assert_eq!(conv.frame_count(0), 0);
        assert_eq!(conv.frame_count(399), 0);

        assert_eq!(conv.frame_count(400), 1);
        assert_eq!(conv.frame_count(559), 1);
        assert_eq!(conv.frame_count(560), 2);
        // A ragged tail does not add a frame.
        assert_eq!(conv.frame_count(520), 1);
    }

    /// Framing must agree with an explicit host loop, at `batch > 1`, for
    /// several signal lengths — including ones that leave a ragged tail.
    ///
    /// **`batch > 1` is load-bearing.** The burn 0.21 `unfold` defect this
    /// guards leaves row 0 correct and corrupts only later rows, so a
    /// `batch == 1` version of this test passes either way.
    #[test]
    #[serial]
    fn test_frame_matches_host_reference() {
        let (device, _memory) = guarded_performance_device();
        let opts = PerceptiveAudioConverterConfig::default();
        let conv: PerceptiveAudioConverter = opts.try_init(&device).ok_or_panic();
        let window = opts.window.to_vec_window(opts.n_fft);

        let batch = 3;
        for samples in [
            400,  // exactly one window; tail 0
            560,  // two windows, hop-aligned; tail 0
            2000, // many windows, hop-aligned; tail 0
            // Ragged tails. `v` is 16 here, so `tail % v != 0` is what trips
            // the unfold defect when the covered-span slice is removed.
            520,  // tail 120 -> 120 % 16 == 8
            1000, // tail 120
            1234, // tail 34
        ] {
            let frames = conv.frame_count(samples);
            assert!(frames > 0, "samples {samples} yields no frames");

            let (x, rows) = signal(&device, batch, samples);
            let framed = conv.frame(x);

            assert_eq!(framed.dims(), [batch, frames, opts.n_fft]);
            assert_tensor_close_to_vec(
                &framed,
                &host_frames(&rows, opts.n_fft, opts.hop, &window, frames),
                Tolerance::absolute(1e-5),
            );
        }
    }

    /// Each batch row's frames are the row's frames alone, on a ragged length.
    #[test]
    #[serial]
    fn test_frame_rows_are_independent() {
        let (device, _memory) = guarded_performance_device();
        let opts = PerceptiveAudioConverterConfig::default();
        let conv: PerceptiveAudioConverter = opts.try_init(&device).ok_or_panic();

        // A ragged length, so this also exercises the trimmed path.
        let samples = 1000;
        let (batched, _) = signal(&device, 3, samples);
        let together = tensor_to_vec_as::<f64, _>(&conv.frame(batched.clone()));

        let frames = conv.frame_count(samples);
        let per_row = frames * opts.n_fft;

        for row in 0..3 {
            let single: Tensor<2> = batched
                .clone()
                .slice_dim(0, row as isize..(row + 1) as isize);
            let alone = tensor_to_vec_as::<f64, _>(&conv.frame(single));

            assert_close_to_vec(&alone, &together[row * per_row..(row + 1) * per_row], 1e-9);
        }
    }

    /// Host reference: the one-sided power spectrum of one frame.
    fn host_power(
        frame: &[f64],
        fft_len: usize,
        n_bins: usize,
    ) -> Vec<f64> {
        (0..n_bins)
            .map(|k| {
                let (mut re, mut im) = (0.0_f64, 0.0_f64);
                for (n, &x) in frame.iter().enumerate() {
                    let theta =
                        core::f64::consts::TAU * ((n * k) % fft_len) as f64 / fft_len as f64;
                    re += x * theta.cos();
                    im -= x * theta.sin();
                }
                re * re + im * im
            })
            .collect()
    }

    /// `spectrum` is the one-sided power spectrum of each framed row, against a
    /// host DFT.
    #[test]
    #[serial]
    fn test_spectrum_matches_host_dft() {
        let (device, _memory) = guarded_performance_device();
        let (n_fft, hop, n_mels) = (64, 32, 8);
        let opts = PerceptiveAudioConverterConfig::default()
            .with_n_fft(n_fft)
            .with_hop(hop)
            .with_n_mels(n_mels);
        let conv: PerceptiveAudioConverter = opts.try_init(&device).ok_or_panic();

        let (batch, samples) = (3, 256);
        let (x, rows) = signal(&device, batch, samples);

        let framed = conv.frame(x);
        let power = conv.spectrum(framed.clone());

        let frames = conv.frame_count(samples);
        assert_eq!(power.dims(), [batch, frames, opts.n_bins()]);

        // Re-derive from the framed tensor, so this tests the spectrum stage
        // alone rather than re-testing framing.
        let framed_host = tensor_to_vec_as::<f64, _>(&framed);
        let mut expected = Vec::with_capacity(batch * frames * opts.n_bins());
        for f in 0..batch * frames {
            let frame = &framed_host[f * n_fft..(f + 1) * n_fft];
            expected.extend(host_power(frame, opts.fft_len(), opts.n_bins()));
        }
        let _ = &rows;

        assert_tensor_close_to_vec(&power, &expected, Tolerance::absolute(1e-3));
    }

    /// A windowed sine at a bin centre must concentrate there.
    #[test]
    #[serial]
    fn test_spectrum_peaks_at_bin_centre() {
        let (device, _memory) = guarded_performance_device();
        let opts = PerceptiveAudioConverterConfig::default();
        let conv: PerceptiveAudioConverter = opts.try_init(&device).ok_or_panic();

        let (n_fft, n_bins) = (opts.n_fft, opts.n_bins());
        let k = 40; // bin 40 -> 40 * 16000 / 400 = 1600 Hz

        let tone: Vec<f64> = (0..n_fft)
            .map(|n| (core::f64::consts::TAU * k as f64 * n as f64 / n_fft as f64).sin())
            .collect();
        let x = Tensor::from_data(TensorData::new(tone, [1, n_fft]), &device);

        let power = tensor_to_vec_as::<f64, _>(&conv.spectrum(conv.frame(x)));
        assert_eq!(power.len(), n_bins);

        let peak = power[k];
        assert!(
            power.iter().enumerate().all(|(j, &v)| j == k || v <= peak),
            "bin {k} is not the maximum",
        );

        // Hann leaks into the immediate neighbours, so check two bins out.
        for j in [k - 2, k + 2] {
            let ratio_db = 10.0 * (peak / power[j].max(f64::MIN_POSITIVE)).log10();
            assert!(
                ratio_db >= 20.0,
                "bin {j} is only {ratio_db:.1} dB below the peak",
            );
        }
    }

    /// `mel` is the spectrum times the transposed filterbank, against a host
    /// matmul.
    #[test]
    #[serial]
    fn test_mel_matches_host_matmul() {
        let (device, _memory) = guarded_performance_device();
        let (n_fft, n_mels) = (64, 8);
        let opts = PerceptiveAudioConverterConfig::default()
            .with_n_fft(n_fft)
            .with_hop(32)
            .with_n_mels(n_mels);
        let conv: PerceptiveAudioConverter = opts.try_init(&device).ok_or_panic();
        let n_bins = opts.n_bins();

        let (batch, samples) = (2, 192);
        let (x, _) = signal(&device, batch, samples);

        let spectrum = conv.spectrum(conv.frame(x));
        let mels = conv.mel(spectrum.clone());

        let frames = conv.frame_count(samples);
        assert_eq!(mels.dims(), [batch, frames, n_mels]);

        // `[rows, n_bins] @ [n_bins, n_mels]`, on the host.
        let spec_host = tensor_to_vec_as::<f64, _>(&spectrum);
        let bank_t = opts.try_to_filterbank_vec_t().unwrap();
        let mut expected = Vec::with_capacity(batch * frames * n_mels);
        for r in 0..batch * frames {
            for m in 0..n_mels {
                let mut acc = 0.0;
                for b in 0..n_bins {
                    acc += spec_host[r * n_bins + b] * bank_t[b * n_mels + m];
                }
                expected.push(acc);
            }
        }

        assert_tensor_close_to_vec(&mels, &expected, Tolerance::absolute(1e-3));
    }

    /// `compress` of all-zero energy is `log10(log_floor)` everywhere: finite,
    /// never `-inf` or NaN.
    #[test]
    #[serial]
    fn test_compress_floors_zero_input() {
        let (device, _memory) = guarded_performance_device();
        let opts = PerceptiveAudioConverterConfig::default();
        let conv: PerceptiveAudioConverter = opts.try_init(&device).ok_or_panic();

        let zeros: Tensor<3> = Tensor::zeros([2, 4, opts.n_mels], &device);
        let out = tensor_to_vec_as::<f64, _>(&conv.compress(zeros));

        // All-zero energy must land on a finite floor, not -inf or NaN.
        assert!(
            out.iter().all(|v| v.is_finite()),
            "compress produced a non-finite value on all-zero input",
        );

        // `compress` is the floor and the log, so an all-zero input lands on
        // `log10(log_floor)` exactly.
        let expected = opts.log_floor.log10();
        assert_close_to_vec(&out, &vec![expected; out.len()], 1e-5);
    }

    /// `PerCall` reduces per batch row: row 1's floor is set by row 1's own
    /// maximum, and a reduction across rows would clip it differently.
    ///
    /// Applied directly: the converter does not carry this stage, because a
    /// per-call reduction is not chunk-invariant and cannot live inside a
    /// streaming pipeline.
    #[test]
    #[serial]
    fn test_per_call_clamp_is_per_row() {
        let (device, _memory) = guarded_performance_device();
        let n_mels = 4;

        // Log-domain input: row 0 -> [0, -10, 0, 0]; row 1 -> [-2, -10, -2,
        // -2].
        let logs = vec![
            0.0, -10.0, 0.0, 0.0, //
            -2.0, -10.0, -2.0, -2.0,
        ];
        let x: Tensor<3> = Tensor::from_data(TensorData::new(logs, [2, 1, n_mels]), &device);

        let out = RangeClamp::PerWindowClamp { db: 8.0 }
            .apply(x)
            .to_data()
            .try_to_vec_as::<f64>()
            .unwrap();

        // Row 0: max 0, floor -8, so -10 clips to -8.
        // Row 1: max -2, floor -10, so -10 is untouched.
        let expected = vec![
            0.0, -8.0, 0.0, 0.0, //
            -2.0, -10.0, -2.0, -2.0,
        ];
        assert_close_to_vec(&out, &expected, 1e-5);

        // A reduction across rows would have used row 0's max for row 1,
        // clipping its -10 to -8.
        assert!(
            (out[5] - (-10.0)).abs() < 1e-5,
            "row 1 was clamped against another row's maximum",
        );
    }

    /// `compress` takes the log in the configured base: under `LogBase::E`, 1
    /// and `e` go to 0 and 1.
    #[test]
    #[serial]
    fn test_compress_honours_log_base() {
        let (device, _memory) = guarded_performance_device();
        let n_mels = 2;

        // `ln(max(v, floor))`.
        let opts = PerceptiveAudioConverterConfig::default()
            .with_n_mels(n_mels)
            .with_log_base(LogBase::E);
        let conv: PerceptiveAudioConverter = opts.try_init(&device).ok_or_panic();

        let x = Tensor::from_data(
            TensorData::new(vec![1.0_f64, core::f64::consts::E], [1, 1, n_mels]),
            &device,
        );
        assert_tensor_close_to_vec(&conv.compress(x), &[0.0, 1.0], Tolerance::absolute(1e-5));
    }

    /// `forward` is `frame`, `spectrum`, `mel` and `compress` in turn, one
    /// frame per `frame_count`, all finite.
    #[test]
    #[serial]
    fn test_forward_chains_the_stages() {
        let (device, _memory) = guarded_performance_device();
        let opts = PerceptiveAudioConverterConfig::default();
        let conv: PerceptiveAudioConverter = opts.try_init(&device).ok_or_panic();

        let (batch, samples) = (2, 4000);
        let (x, _) = signal(&device, batch, samples);

        let out = conv.forward(x.clone());
        let frames = conv.frame_count(samples);
        assert_eq!(out.dims(), [batch, frames, opts.n_mels]);

        let staged = conv.compress(conv.mel(conv.spectrum(conv.frame(x))));
        assert_tensors_close(&out, &staged, ROUNDING);

        assert!(
            tensor_to_vec_as::<f64, _>(&out)
                .iter()
                .all(|v| v.is_finite())
        );
    }

    /// The default config is `librosa`'s log-mel: 16 kHz, 400-point periodic
    /// Hann, hop 160, 80 Slaney mels of power, reflect padding, `log10` with a
    /// `1e-10` floor; it validates.
    #[test]
    fn test_defaults_are_librosa() {
        let opts = PerceptiveAudioConverterConfig::default();

        assert_eq!(opts.sample_rate, 16000);
        assert_eq!(opts.n_fft, 400);
        assert_eq!(opts.hop, 160);
        assert_eq!(opts.n_mels, 80);
        assert_eq!(opts.window, StftWindowConfig::Hann { periodic: true });
        assert_eq!(opts.mel_scale, MelScale::Slaney);
        assert_eq!(opts.filter_norm, FilterNorm::Slaney);
        assert_eq!(opts.spectrum, SpectrumKind::Power);
        assert_eq!(opts.start_padding, PaddingMode::Reflect);
        assert_eq!(opts.end_padding, PaddingMode::Reflect);
        assert_eq!(opts.log_base, LogBase::Ten);
        assert_eq!(opts.log_floor, 1e-10);
        assert_eq!(opts.spectrum_impl, SpectrumImpl::Auto);

        opts.try_validate().unwrap();
    }

    /// The default config derives 400-point FFTs of 201 bins, an 8 kHz `f_max`,
    /// a 200-sample start pad and a 201-sample first chunk; `pad_to_pow2`
    /// rounds to 512 and 257 bins; no start padding derives a zero pad.
    #[test]
    fn test_derived_geometry() {
        let opts = PerceptiveAudioConverterConfig::default();

        // No pow2 rounding by default: 400 stays 400, 201 bins.
        assert_eq!(opts.fft_len(), 400);
        assert_eq!(opts.n_bins(), 201);
        assert_eq!(opts.f_max_hz(), 8000.0);
        assert_eq!(opts.start_pad_len(), 200);
        assert_eq!(opts.min_first_chunk(), 201);

        // Kaldi flavour: 400 rounds to 512, giving 257 bins at different
        // centres. This is a different frontend, not the same one padded.
        let pow2 = PerceptiveAudioConverterConfig::default().with_pad_to_pow2(true);
        assert_eq!(pow2.fft_len(), 512);
        assert_eq!(pow2.n_bins(), 257);

        // `None` start padding contributes nothing.
        let unpadded =
            PerceptiveAudioConverterConfig::default().with_start_padding(PaddingMode::None);
        assert_eq!(unpadded.start_pad_len(), 0);
    }

    /// An explicit `f_max` replaces the Nyquist default and validates.
    #[test]
    fn test_explicit_f_max_overrides_nyquist_default() {
        let opts = PerceptiveAudioConverterConfig::default().with_f_max(Some(4000.0));
        assert_eq!(opts.f_max_hz(), 4000.0);
        opts.try_validate().unwrap();
    }

    /// `try_validate` refuses zero rates and sizes, a hop past `n_fft`, an
    /// `f_max` past Nyquist and an `f_min` at or past `f_max`, each as a
    /// `Constraint` with a `ConstraintError` cause.
    #[test]
    fn test_validation_rejects_bad_geometry() {
        let base = PerceptiveAudioConverterConfig::default;

        for bad in [
            base().with_sample_rate(0),
            base().with_n_fft(0),
            base().with_hop(0),
            // hop > n_fft
            base().with_hop(401),
            base().with_n_mels(0),
            // f_max past Nyquist
            base().with_f_max(Some(9000.0)),
            // f_min >= f_max
            base().with_f_min(8000.0),
            base().with_f_min(9000.0).with_f_max(Some(8000.0)),
        ] {
            ErrorMatcher::constraint()
                .has_cause::<ConstraintError>()
                .assert_err(&bad.try_validate());
        }
    }

    /// `try_validate` refuses pre-emphasis and DC removal as `Unsupported`:
    /// they are not implemented.
    #[test]
    fn test_validation_rejects_unimplemented_options() {
        let base = PerceptiveAudioConverterConfig::default;

        for bad in [
            base().with_pre_emphasis(Some(0.97)),
            base().with_remove_dc(true),
        ] {
            ErrorMatcher::unsupported()
                .message_contains("is not implemented")
                .assert_err(&bad.try_validate());
        }
    }

    /// Too many mels for the bins passes scalar validation, but building the
    /// filterbank refuses a triangle that covers no rfft bin.
    #[test]
    fn test_filterbank_build_rejects_empty_triangles() {
        // Scalar validation passes; only building the bank catches this.
        let opts = PerceptiveAudioConverterConfig::default()
            .with_n_fft(256)
            .with_n_mels(128);

        opts.try_validate().unwrap();

        let bank = opts.try_to_filterbank_vec();
        ErrorMatcher::constraint()
            .message_contains("covers no rfft bin")
            .frame_contains("mel filterbank")
            .assert_err(&bank);
    }

    /// The filterbank holds `n_mels * n_bins` weights.
    #[test]
    fn test_filterbank_matches_derived_shape() {
        let opts = PerceptiveAudioConverterConfig::default();
        let bank = opts.try_to_filterbank_vec().unwrap();
        assert_eq!(bank.len(), opts.n_mels * opts.n_bins());
    }

    /// A non-default config round-trips through JSON.
    #[test]
    fn test_config_roundtrips_through_serde() {
        let opts = PerceptiveAudioConverterConfig::default()
            .with_n_mels(40)
            .with_f_max(Some(7600.0))
            .with_mel_scale(MelScale::Htk);

        let json = serde_json::to_string(&opts).unwrap();
        let back: PerceptiveAudioConverterConfig = serde_json::from_str(&json).unwrap();

        assert_eq!(back.n_mels, 40);
        assert_eq!(back.f_max, Some(7600.0));
        assert_eq!(back.mel_scale, MelScale::Htk);
        assert_eq!(back.n_fft, opts.n_fft);
    }

    /// The default config initializes a converter.
    #[test]
    #[serial]
    fn test_converter() {
        let (device, _memory) = guarded_performance_device();

        let options = PerceptiveAudioConverterConfig::default();
        let _conv: PerceptiveAudioConverter = options.try_init(&device).ok_or_panic();
    }

    /// The point of [`PerceptiveAudioConverterMeta`]: a config and the module
    /// built from it must answer identically, so test and reflective code
    /// can hold either.
    #[test]
    #[serial]
    fn test_meta_agrees_between_config_and_module() {
        let (device, _memory) = guarded_performance_device();

        // Non-default across every meta field, so a delegation that read the
        // wrong one — or a default — shows up.
        let options = PerceptiveAudioConverterConfig::default()
            .with_sample_rate(8000)
            .with_n_fft(300)
            .with_hop(120)
            .with_n_mels(40)
            .with_pad_to_pow2(true)
            .with_start_padding(PaddingMode::Zero)
            .with_end_padding(PaddingMode::None)
            .with_f_max(Some(4000.0));

        let conv: PerceptiveAudioConverter = options.try_init(&device).ok_or_panic();

        assert_meta!([options, conv] agree =>
            sample_rate,
            n_fft,
            hop,
            n_mels,
            pad_to_pow2,
            start_padding,
            end_padding,
            fft_len,
            n_bins,
            start_pad_len,
            min_first_chunk,
        );

        // ...and the derived values are actually right, not just consistent.
        assert_eq!(conv.fft_len(), 512);
        assert_eq!(conv.n_bins(), 257);
        assert_eq!(conv.start_pad_len(), 150);
        assert_eq!(conv.min_first_chunk(), 151);

        // The full config stays reachable for everything Meta omits.
        assert_eq!(conv.options().f_max_hz(), 4000.0);
    }

    /// `try_init` refuses bad scalar geometry and an empty filterbank triangle,
    /// and initializes a legal non-default config.
    #[test]
    #[serial]
    fn test_try_init_rejects_bad_options() {
        let (device, _memory) = guarded_performance_device();

        // Scalar geometry.
        let bad = PerceptiveAudioConverterConfig::default().with_hop(0);
        ErrorMatcher::constraint()
            .has_cause::<ConstraintError>()
            .assert_err(&ModuleInit::<PerceptiveAudioConverter>::try_init(
                &bad, &device,
            ));

        // Only reachable by building the filterbank.
        let empty_rows = PerceptiveAudioConverterConfig::default()
            .with_n_fft(256)
            .with_n_mels(128);
        ErrorMatcher::constraint()
            .message_contains("covers no rfft bin")
            .assert_err(&ModuleInit::<PerceptiveAudioConverter>::try_init(
                &empty_rows,
                &device,
            ));

        // A non-default but legal configuration still initializes.
        let ok = PerceptiveAudioConverterConfig::default()
            .with_n_mels(40)
            .with_start_padding(PaddingMode::None);
        let _conv: PerceptiveAudioConverter = ok.try_init(&device).ok_or_panic();
    }
}
