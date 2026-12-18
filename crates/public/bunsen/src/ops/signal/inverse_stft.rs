//! Inverse STFT synthesis, at any FFT size.

use alloc::{
    string::ToString,
    vec::Vec,
};

use burn::{
    Tensor,
    config::Config,
    module::Module,
    prelude::{
        TensorData,
        s,
    },
    tensor::Device,
};
// `std` has these float methods inherently; `core` has them through `Float`.
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float;

use crate::{
    burner::module::ModuleInit,
    contracts::unpack_shape_contract,
    errors::{
        BunsenResult,
        ConstraintError,
        Rule,
        WithOkOrPanic,
    },
    ops::signal::{
        SpectrumImpl,
        fft::{
            fallback::irfft_tables,
            fft_kernels_refused,
            fft_kernels_run,
            irfft_rows,
            rfft_bins,
        },
        kernels::window::{
            SamplingWindowBuilder,
            StftWindowConfig,
        },
    },
};

/// Common meta for [`InverseStftConfig`] and [`InverseStft`].
pub trait InverseStftMeta {
    /// The FFT size, `N`: each frame's samples.
    fn n_fft(&self) -> usize;

    /// The hop between frames, in samples.
    fn hop(&self) -> usize;

    /// The frequency bins a frame holds, `N / 2 + 1`.
    fn n_bins(&self) -> usize {
        self.n_fft() / 2 + 1
    }
}

/// How an [`InverseStft`] inverts each frame's spectrum: the inverses of
/// [`SpectrumImpl`]'s ways but burn's [`Rfft`](SpectrumImpl::Rfft), which has
/// none. Resolved when the synthesis is built, as [`SpectrumImpl`] is
/// ([`try_resolve`](Self::try_resolve)).
#[derive(Config, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum InverseSpectrumImpl {
    /// A matmul against precomputed [`InverseDftBases`]: any `n_fft`, on any
    /// device.
    DftMatmul,

    /// bunsen's [`irfft_rows`] by the FFT kernels, with no bases: any `n_fft`
    /// they run. Strict: building a synthesis this way where the kernels do
    /// not run that length on the device
    /// ([`fft_kernels_run`](crate::ops::signal::fft::fft_kernels_run)) is an
    /// error, not a quiet matmul; [`Auto`](Self::Auto) is the choice that
    /// falls back.
    ///
    /// A synthesis built this way and moved to a device where the kernels do
    /// not run stays correct: [`irfft_rows`] checks the device at run time and
    /// inverts by matmul, against tables it builds for each call.
    Fft,

    /// The policy, as [`SpectrumImpl::Auto`] is for the forward transform:
    /// the FFT kernels ([`Fft`](Self::Fft)) where they run that length on the
    /// device the synthesis is built on, and [`DftMatmul`](Self::DftMatmul)
    /// everywhere else, whose output it then is, bit for bit. What it picks may
    /// grow; [`Fft`](Self::Fft) and [`DftMatmul`](Self::DftMatmul) stay what
    /// they name.
    ///
    /// The pick is made once, at build: a synthesis moved to another device
    /// keeps it (the bases, or [`Fft`](Self::Fft)'s run-time fallback).
    Auto,
}

impl InverseSpectrumImpl {
    /// The way a synthesis built on `device` inverts an `n_fft`-point
    /// spectrum: [`Auto`](Self::Auto) resolved to [`Fft`](Self::Fft) where the
    /// FFT kernels run that length there
    /// ([`fft_kernels_run`](crate::ops::signal::fft::fft_kernels_run)) and to
    /// [`DftMatmul`](Self::DftMatmul) elsewhere; every other choice as it is.
    /// Never [`Auto`](Self::Auto).
    ///
    /// # Errors
    ///
    /// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported), for
    /// [`Fft`](Self::Fft) where the FFT kernels do not run that length on
    /// `device`, as [`SpectrumImpl::try_resolve`] refuses it.
    pub fn try_resolve(
        self,
        device: &Device,
        n_fft: usize,
    ) -> BunsenResult<Self> {
        match self {
            Self::Auto => Ok(match fft_kernels_run(device, n_fft) {
                true => Self::Fft,
                false => Self::DftMatmul,
            }),
            Self::Fft if !fft_kernels_run(device, n_fft) => Err(fft_kernels_refused(
                "InverseSpectrumImpl::Fft",
                "InverseSpectrumImpl::Auto",
                device,
                n_fft,
            )),
            other => Ok(other),
        }
    }

    /// [`try_resolve`](Self::try_resolve), panicking on its error.
    ///
    /// # Panics
    ///
    /// Where [`try_resolve`](Self::try_resolve) errors.
    pub fn resolve(
        self,
        device: &Device,
        n_fft: usize,
    ) -> Self {
        self.try_resolve(device, n_fft).ok_or_panic()
    }

    /// Whether a synthesis inverting this way keeps [`InverseDftBases`] for an
    /// `n_fft`-point transform on `device`, as
    /// [`SpectrumImpl::keeps_dft_tables`] decides for the forward transform
    /// computed the same way.
    pub fn keeps_dft_bases(
        self,
        device: &Device,
        n_fft: usize,
    ) -> bool {
        SpectrumImpl::from(self).keeps_dft_tables(device, n_fft)
    }
}

impl From<InverseSpectrumImpl> for SpectrumImpl {
    /// The forward transform computed the same way.
    fn from(value: InverseSpectrumImpl) -> Self {
        match value {
            InverseSpectrumImpl::DftMatmul => Self::DftMatmul,
            InverseSpectrumImpl::Fft => Self::Fft,
            InverseSpectrumImpl::Auto => Self::Auto,
        }
    }
}

/// Config for [`InverseStft`].
#[derive(Config, Debug)]
pub struct InverseStftConfig {
    /// The FFT size, at least 2; any size, not only a power of two.
    pub n_fft: usize,

    /// The hop between frames, in samples; at least 1, at most `n_fft`.
    pub hop: usize,

    /// The synthesis window, `n_fft` wide.
    #[config(default = "StftWindowConfig::Hann { periodic: true }")]
    pub window: StftWindowConfig,

    /// Whether the frames were centred on their positions (the analysis
    /// padded `n_fft / 2` on each side): the synthesis then drops the first
    /// `n_fft / 2` samples.
    #[config(default = true)]
    pub center: bool,

    /// How each frame's spectrum is inverted: by default
    /// [`Auto`](InverseSpectrumImpl::Auto), the FFT kernels where they run and
    /// the bases elsewhere.
    #[config(default = "InverseSpectrumImpl::Auto")]
    pub spectrum_impl: InverseSpectrumImpl,
}

impl InverseStftMeta for InverseStftConfig {
    fn n_fft(&self) -> usize {
        self.n_fft
    }

    fn hop(&self) -> usize {
        self.hop
    }
}

impl ModuleInit<InverseStft> for InverseStftConfig {
    /// The inverse real DFT's bases (where the resolved
    /// [`spectrum_impl`](InverseStftConfig::spectrum_impl) keeps them) and the
    /// window, computed in f64 on the host and kept in f32.
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for an FFT size
    /// under 2, or a hop of 0 or over the FFT size; and
    /// [`InverseSpectrumImpl::try_resolve`]'s, for
    /// [`Fft`](InverseSpectrumImpl::Fft) where the FFT kernels do not run
    /// `n_fft` on `device`.
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<InverseStft> {
        let n = self.n_fft;
        if n < 2 {
            return Err(
                ConstraintError::out_of_range("InverseStftConfig", "n_fft", n, ">= 2").into(),
            );
        }
        if self.hop == 0 {
            return Err(ConstraintError::zero_or_empty("InverseStftConfig", "hop").into());
        }
        if self.hop > n {
            return Err(ConstraintError::new(
                "InverseStftConfig",
                "hop",
                Rule::Relation {
                    lhs: ("hop".into(), self.hop.to_string()),
                    op: "<=",
                    rhs: ("n_fft".into(), n.to_string()),
                },
            )
            .into());
        }
        let spectrum_impl = self.spectrum_impl.try_resolve(device, n)?;
        let bases = (spectrum_impl == InverseSpectrumImpl::DftMatmul)
            .then(|| InverseDftBases::new(n, device));
        let window: Vec<f32> = self
            .window
            .to_vec_window(n)
            .into_iter()
            .map(|w| w as f32)
            .collect();
        Ok(InverseStft {
            bases,
            window: Tensor::from_data(TensorData::new(window, [n]), device),
            hop: self.hop,
            center: self.center,
            spectrum_impl,
        })
    }
}

/// Inverse STFT synthesis: spectra back to a waveform, as `torch.istft`
/// computes it, at any FFT size (burn-signal's is power-of-two only).
///
/// Each frame's spectrum is inverted by a real inverse DFT, written as two
/// matmuls against precomputed [`InverseDftBases`], or by
/// [`irfft_rows`](crate::ops::signal::fft::irfft_rows) under
/// [`Fft`](InverseSpectrumImpl::Fft) (which [`Auto`](InverseSpectrumImpl::Auto)
/// takes where the FFT kernels run on the device it was built on), which then
/// holds no bases (the imaginary parts of the DC
/// and Nyquist bins are ignored, as `irfft` ignores them); the frames are
/// windowed and overlap-added at the hop, and the sum divided by the summed
/// squared window at each sample. Centred frames drop the first `N / 2`
/// samples. The tables are bare tensors, not parameters.
///
/// Built by [`InverseStftConfig`].
#[derive(Module, Debug)]
pub struct InverseStft {
    /// The inverse DFT's bases; `None` under
    /// [`Fft`](InverseSpectrumImpl::Fft).
    pub bases: Option<InverseDftBases>,

    /// `[N]`: the synthesis window.
    pub window: Tensor<1>,

    /// The hop between frames.
    #[module(skip)]
    pub hop: usize,

    /// Whether the frames are centred.
    #[module(skip)]
    pub center: bool,

    /// How each frame's spectrum is inverted.
    #[module(skip)]
    spectrum_impl: InverseSpectrumImpl,
}

/// The real inverse DFT's `[N/2 + 1, N]` bases, bin weights folded in: an
/// [`InverseStft`] inverts each frame by matmul against them.
#[derive(Module, Debug)]
pub struct InverseDftBases {
    /// `[N/2 + 1, N]`: the cosine basis.
    pub cos: Tensor<2>,

    /// `[N/2 + 1, N]`: the negated sine basis.
    pub sin: Tensor<2>,
}

impl InverseDftBases {
    /// The bases of an `n_fft`-point real inverse DFT, on `device`.
    pub fn new(
        n_fft: usize,
        device: &Device,
    ) -> Self {
        let shape = [rfft_bins(n_fft), n_fft];
        let table = |values: Vec<f64>| Tensor::from_data(TensorData::new(values, shape), device);
        let (cos, sin) = irfft_tables(n_fft);
        Self {
            cos: table(cos),
            sin: table(sin),
        }
    }
}

impl InverseStft {
    /// How each frame's spectrum is inverted: the config's
    /// [`spectrum_impl`](InverseStftConfig::spectrum_impl) as resolved on the
    /// device the synthesis was built on
    /// ([`InverseSpectrumImpl::try_resolve`]), so never
    /// [`Auto`](InverseSpectrumImpl::Auto).
    pub fn spectrum_impl(&self) -> InverseSpectrumImpl {
        self.spectrum_impl
    }

    /// `[B, F, N]` frames of `[B, K, F]` spectra.
    fn invert_frames(
        &self,
        real: Tensor<3>,
        imag: Tensor<3>,
    ) -> Tensor<3> {
        match &self.bases {
            Some(InverseDftBases { cos, sin }) => {
                real.swap_dims(1, 2).matmul(cos.clone().unsqueeze())
                    + imag.swap_dims(1, 2).matmul(sin.clone().unsqueeze())
            }
            None => {
                let [b, k, f] = real.dims();
                let n = self.n_fft();
                let flat = |part: Tensor<3>| part.swap_dims(1, 2).reshape([b * f, k]);
                irfft_rows(flat(real), flat(imag), n).reshape([b, f, n])
            }
        }
    }
}

impl InverseStftMeta for InverseStft {
    fn n_fft(&self) -> usize {
        self.window.dims()[0]
    }

    fn hop(&self) -> usize {
        self.hop
    }
}

/// `frames` `[B, F, N]` overlap-added at `hop`: `[B, (F - 1) hop + N]`. Each
/// frame is cut into hop-wide chunks (zero-padded to a whole number of
/// them), and chunk `j` of frame `f` lands on output chunk `f + j`.
fn overlap_add(
    frames: Tensor<3>,
    hop: usize,
) -> Tensor<2> {
    let [b, f, n] = crate::contracts::unpack_shape_contract!(["B", "F", "N"], &frames.dims());
    let chunks = n.div_ceil(hop);
    let padded = chunks * hop;
    let frames = if padded > n {
        let zeros = Tensor::zeros([b, f, padded - n], (&frames.device(), frames.dtype()));
        Tensor::cat(vec![frames, zeros], 2)
    } else {
        frames
    };
    let frames = frames.reshape([b, f, chunks, hop]);
    let mut sum = Tensor::<3>::zeros([b, f + chunks - 1, hop], (&frames.device(), frames.dtype()));
    for j in 0..chunks {
        let chunk = frames
            .clone()
            .slice(s![.., .., j..j + 1, ..])
            .reshape([b, f, hop]);
        let at = s![.., j..j + f, ..];
        sum = sum.clone().slice_assign(at, sum.slice(at) + chunk);
    }
    let signal = sum
        .reshape([b, (f + chunks - 1) * hop])
        .slice(s![.., ..(f - 1) * hop + n]);
    #[cfg(any(debug_assertions, test))]
    crate::contracts::assert_shape_contract_periodically!(
        ["B", "samples"],
        &signal.dims(),
        &[("B", b), ("samples", (f - 1) * hop + n)]
    );
    signal
}

impl InverseStft {
    /// The waveform of a sequence of spectra.
    ///
    /// # Arguments
    /// - `real`, `imag`: `[B, N/2 + 1, F]`, each frame's spectrum.
    /// - `length`: the samples to return (zero-padded past the synthesis' end);
    ///   `None`, all of them (less `N / 2` at each end when centred).
    ///
    /// # Returns
    /// - `[B, L]`.
    ///
    /// # Panics
    /// If the shapes disagree, or there are no frames.
    pub fn istft(
        &self,
        real: Tensor<3>,
        imag: Tensor<3>,
        length: Option<usize>,
    ) -> Tensor<2> {
        let (n, hop) = (self.n_fft(), self.hop);
        let [b, f] = unpack_shape_contract!(
            ["B", "K", "F"],
            &real.dims(),
            &["B", "F"],
            &[("K", self.n_bins())]
        );
        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            ["B", "K", "F"],
            &imag.dims(),
            &[("B", b), ("K", self.n_bins()), ("F", f)]
        );
        assert!(f > 0, "an inverse STFT of no frames");
        // [B, F, N]
        let frames = self.invert_frames(real, imag);
        let window = self.window.clone().reshape([1, 1, n]);
        let y = overlap_add(frames * window.clone(), hop);
        let envelope = overlap_add(window.square().expand([1, f, n]), hop);
        let y = y / envelope.clamp_min(1e-11);

        let total = (f - 1) * hop + n;
        let start = if self.center { n / 2 } else { 0 };
        let end = match length {
            Some(length) => start + length,
            None if self.center => total - n / 2,
            None => total,
        };
        if end <= total {
            y.slice(s![.., start..end])
        } else {
            let zeros = Tensor::zeros([b, end - total], (&y.device(), y.dtype()));
            Tensor::cat(vec![y.slice(s![.., start..]), zeros], 1)
        }
    }

    /// The first output sample's position in the synthesis: `N / 2` when
    /// centred, else 0.
    fn output_start(&self) -> usize {
        if self.center { self.n_fft() / 2 } else { 0 }
    }

    /// A stream through the synthesis, not yet started.
    ///
    /// # Panics
    /// For a hop past the FFT size (frames that do not overlap or touch).
    pub fn new_stream_context(&self) -> InverseStftStreamContext {
        assert!(
            self.hop <= self.n_fft(),
            "a streamed inverse STFT's hop is at most its FFT size; got {} > {}",
            self.hop,
            self.n_fft()
        );
        InverseStftStreamContext {
            numerator: None,
            envelope: None,
            batch: 0,
            dtype: None,
            frames: 0,
            next: self.output_start(),
            finished: false,
        }
    }

    /// The stream's next frames' spectra, to the samples they make final.
    ///
    /// A sample is final once no later frame reaches it: after `F` frames,
    /// the synthesis' first `F · hop` samples, the first `N / 2` of them
    /// skipped when centred. Joined with [`finish_stream`](Self::finish_stream)'s,
    /// the stream's samples are [`istft`](Self::istft)'s over all the frames,
    /// for any output that reaches the last frame's hop: every `length` of
    /// at least `F · hop` less the skip, and `None` at a hop of at most
    /// `N / 2`.
    ///
    /// # Arguments
    /// - `real`, `imag`: `[B, N/2 + 1, T]`, `T ≥ 1`, the next frames' spectra.
    ///
    /// # Returns
    /// `[B, n]`, the `n ≥ 1` samples now final; `None` when none is (a
    /// centred stream's first `N / 2`).
    ///
    /// # Panics
    /// As [`istft`](Self::istft); or for a finished stream.
    pub fn istft_stream(
        &self,
        real: Tensor<3>,
        imag: Tensor<3>,
        ctx: &mut InverseStftStreamContext,
    ) -> Option<Tensor<2>> {
        assert!(!ctx.finished, "a push to a finished inverse STFT stream");
        let (n, hop) = (self.n_fft(), self.hop);
        let [b, t] = unpack_shape_contract!(
            ["B", "K", "F"],
            &real.dims(),
            &["B", "F"],
            &[("K", self.n_bins())]
        );
        assert!(t > 0, "an inverse STFT stream's push of no frames");
        ctx.batch = b;
        ctx.dtype = Some(real.dtype());
        let frames = self.invert_frames(real, imag);
        let window = self.window.clone().reshape([1, 1, n]);
        let mut y = overlap_add(frames * window.clone(), hop);
        let mut envelope = overlap_add(window.square().expand([1, t, n]), hop);
        let tail = n - hop;
        if let (Some(num), Some(env)) = (ctx.numerator.take(), ctx.envelope.take()) {
            let head = s![.., 0..tail];
            y = y.clone().slice_assign(head, y.slice(head) + num);
            envelope = envelope
                .clone()
                .slice_assign(head, envelope.slice(head) + env);
        }
        let done = t * hop;
        let len = (t - 1) * hop + n;
        if tail > 0 {
            ctx.numerator = Some(y.clone().slice(s![.., done..len]));
            ctx.envelope = Some(envelope.clone().slice(s![.., done..len]));
        }
        let first = ctx.frames * hop;
        ctx.frames += t;
        let last = first + done;
        if last <= ctx.next {
            return None;
        }
        let from = ctx.next - first;
        ctx.next = last;
        Some(y.slice(s![.., from..done]) / envelope.slice(s![.., from..done]).clamp_min(1e-11))
    }

    /// The end of the stream: the samples no later frame would have reached,
    /// to the length [`istft`](Self::istft) would return.
    ///
    /// # Arguments
    /// - `length`: as `istft`'s, the samples of the whole output (zero-padded
    ///   past the synthesis' end); `None`, all of them (less `N / 2` at each
    ///   end when centred).
    ///
    /// # Returns
    /// `[B, n]`, the rest; `None` when nothing is left, no frame was pushed,
    /// or the stream was finished already.
    ///
    /// # Panics
    /// For a `length` shorter than the samples already returned.
    pub fn finish_stream(
        &self,
        ctx: &mut InverseStftStreamContext,
        length: Option<usize>,
    ) -> Option<Tensor<2>> {
        if ctx.finished {
            return None;
        }
        ctx.finished = true;
        let (n, hop) = (self.n_fft(), self.hop);
        let f = ctx.frames;
        if f == 0 {
            return None;
        }
        let start = self.output_start();
        let total = (f - 1) * hop + n;
        let end = match length {
            Some(length) => start + length,
            None if self.center => total - n / 2,
            None => total,
        };
        assert!(
            end >= ctx.next,
            "an inverse STFT stream cut to {end} samples has returned {} already",
            ctx.next
        );
        let first = f * hop;
        let mut parts = Vec::with_capacity(2);
        let synthesized = end.min(total);
        if synthesized > ctx.next {
            let num = ctx.numerator.take().expect("the synthesis' tail");
            let env = ctx.envelope.take().expect("the envelope's tail");
            let range = s![.., ctx.next - first..synthesized - first];
            parts.push(num.slice(range) / env.slice(range).clamp_min(1e-11));
        }
        if end > total.max(ctx.next) {
            let pad = end - total.max(ctx.next);
            let dtype = ctx.dtype.unwrap_or_else(|| self.window.dtype());
            parts.push(Tensor::zeros(
                [ctx.batch, pad],
                (&self.window.device(), dtype),
            ));
        }
        let returned = end - ctx.next;
        ctx.next = end;
        ctx.numerator = None;
        ctx.envelope = None;
        let rest = (!parts.is_empty()).then(|| Tensor::cat(parts, 1));
        // The rest is the stream's batch, through its cut.
        #[cfg(any(debug_assertions, test))]
        if let Some(rest) = &rest {
            crate::contracts::assert_shape_contract_periodically!(
                ["B", "returned"],
                &rest.dims(),
                &[("B", ctx.batch), ("returned", returned)]
            );
        }
        #[cfg(not(any(debug_assertions, test)))]
        let _ = returned;
        rest
    }
}

/// One stream through an [`InverseStft`]: the overlap-add's sums past the
/// last final sample, and where the output stands.
///
/// Made by [`InverseStft::new_stream_context`], driven by
/// [`istft_stream`](InverseStft::istft_stream) and
/// [`finish_stream`](InverseStft::finish_stream). Each batch row is one
/// stream.
///
/// A `Module` over bare tensors: the sums move with `to_device`, and are
/// neither recorded nor visited.
#[derive(Module, Debug)]
pub struct InverseStftStreamContext {
    /// `[B, N - hop]`: the windowed frames' overlap-add past the last final
    /// sample; `None` before the first frame, or at a hop of `N`.
    pub numerator: Option<Tensor<2>>,

    /// `[1, N - hop]`: the squared window's overlap-add there.
    pub envelope: Option<Tensor<2>>,

    /// The rows, `B`; 0 before the first frame.
    pub batch: usize,

    /// The spectra's dtype; `None` before the first frame.
    #[module(skip)]
    pub dtype: Option<burn::tensor::DType>,

    /// The frames pushed so far.
    pub frames: usize,

    /// The synthesis' next sample to return.
    pub next: usize,

    /// Whether [`finish_stream`](InverseStft::finish_stream) has run.
    pub finished: bool,
}

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use burn::tensor::{
        Distribution,
        Tolerance,
    };
    use serial_test::serial;

    use super::*;
    use crate::{
        errors::testing::ErrorMatcher,
        support::testing::{
            NamedTolerance,
            REORDER,
            TestBackend,
            assert_tensors_close,
            cpu_device,
            guarded_performance_device,
            seeded_tensor,
            tensor_to_vec_as,
        },
    };

    /// `x`'s centred, windowed frames' spectra, by a direct real DFT on the
    /// host in f64: `([B, K, F], [B, K, F])`.
    fn spectra(
        x: &[Vec<f64>],
        n: usize,
        hop: usize,
        window: &[f64],
    ) -> (Vec<f32>, Vec<f32>, usize) {
        let bins = n / 2 + 1;
        let len = x[0].len();
        let padded = len + n;
        let frames = (padded - n) / hop + 1;
        let (mut re, mut im) = (Vec::new(), Vec::new());
        for row in x {
            let mut p = vec![0.0; n / 2];
            p.extend(row);
            p.extend(vec![0.0; n - n / 2]);
            let (mut r, mut i) = (vec![0.0; bins * frames], vec![0.0; bins * frames]);
            for fr in 0..frames {
                for k in 0..bins {
                    let (mut a, mut c) = (0.0, 0.0);
                    for t in 0..n {
                        let v = p[fr * hop + t] * window[t];
                        let angle = 2.0 * PI * ((k * t) % n) as f64 / n as f64;
                        a += v * angle.cos();
                        c -= v * angle.sin();
                    }
                    r[k * frames + fr] = a;
                    i[k * frames + fr] = c;
                }
            }
            re.extend(r.into_iter().map(|v| v as f32));
            im.extend(i.into_iter().map(|v| v as f32));
        }
        (re, im, frames)
    }

    /// A centred analysis inverted gives the signal back, at sizes that are
    /// not powers of two, with a hop that does not divide the FFT size, and
    /// at ZONOS3's codec head's two sizes.
    #[test]
    #[serial]
    fn test_round_trip() {
        let device = cpu_device();
        for (n, hop, len) in [(12, 4, 37), (10, 4, 23), (736, 184, 900), (2208, 184, 1500)] {
            let istft: InverseStft = InverseStftConfig::new(n, hop).init(&device);
            assert_eq!(
                (istft.n_fft(), istft.hop(), istft.n_bins()),
                (n, hop, n / 2 + 1)
            );
            let x: Tensor<2> = seeded_tensor(n as u64, [2, len], Distribution::Default, &device);
            let rows: Vec<Vec<f64>> = (0..2)
                .map(|r| tensor_to_vec_as::<f64, _>(&x.clone().slice(s![r..r + 1])))
                .collect();
            let window = StftWindowConfig::Hann { periodic: true }.to_vec_window(n);
            let (re, im, frames) = spectra(&rows, n, hop, &window);
            let bins = n / 2 + 1;
            let real = Tensor::<3>::from_data(TensorData::new(re, [2, bins, frames]), &device);
            let imag = Tensor::<3>::from_data(TensorData::new(im, [2, bins, frames]), &device);
            let y = istft.istft(real, imag, Some(len));
            assert_tensors_close(&y, &x, REORDER);
        }
    }

    /// The FFT kernels' inverse STFT against
    /// [`DftMatmul`](InverseSpectrumImpl::DftMatmul)'s, of unit-scale spectra
    /// at 12 to 2208 points: absolute `1e-4`. CUDA runs the matmul in TF32,
    /// whose rounding is the difference there (at most 1.19e-4, RTX 3090),
    /// and gets absolute `2.5e-4`.
    const FFT_AGAINST_DFT_MATMUL: NamedTolerance = NamedTolerance::new(
        "inverse fft against dft matmul",
        0.0,
        1e-4,
    )
    .on_backend(TestBackend::Cuda, 0.0, 2.5e-4);

    /// [`Auto`](InverseSpectrumImpl::Auto) inverts as
    /// [`DftMatmul`](InverseSpectrumImpl::DftMatmul) does, whole and streamed a
    /// frame at a time, at ZONOS3's codec head's sizes and at lengths the
    /// kernels leave to the bases (12, a prime), on the CPU and the
    /// performance device: by the FFT kernels exactly where they run, with no
    /// bases, and by the bases bit for bit elsewhere.
    #[test]
    #[serial]
    fn test_auto_matches_dft_matmul() {
        let (gpu, _memory) = guarded_performance_device();
        for device in [cpu_device(), gpu] {
            for (n, hop) in [(12, 4), (736, 184), (2208, 184), (401, 100)] {
                let cfg = InverseStftConfig::new(n, hop);
                let kernels = fft_kernels_run(&device, n);
                let dft: InverseStft = cfg
                    .clone()
                    .with_spectrum_impl(InverseSpectrumImpl::DftMatmul)
                    .init(&device);
                let auto: InverseStft = cfg.init(&device);
                let want = match kernels {
                    true => InverseSpectrumImpl::Fft,
                    false => InverseSpectrumImpl::DftMatmul,
                };
                assert_eq!(auto.spectrum_impl(), want, "{device:?}, n={n}");
                assert_eq!(
                    auto.bases.is_none(),
                    kernels,
                    "{device:?}, n={n}: an Auto synthesis holds bases where the kernels do not run"
                );
                let bins = rfft_bins(n);
                let real: Tensor<3> =
                    seeded_tensor(n as u64, [2, bins, 6], Distribution::Default, &device);
                let imag: Tensor<3> =
                    seeded_tensor(n as u64 + 1, [2, bins, 6], Distribution::Default, &device);
                let want = dft.istft(real.clone(), imag.clone(), None);
                let check = |got: Tensor<2>| match kernels {
                    true => assert_tensors_close(&got, &want, FFT_AGAINST_DFT_MATMUL),
                    false => assert_eq!(
                        got.to_data_as::<f32>(),
                        want.to_data_as::<f32>(),
                        "{device:?}, n={n}"
                    ),
                };
                check(auto.istft(real.clone(), imag.clone(), None));

                // A frame at a time, through the stream.
                let mut ctx = auto.new_stream_context();
                let mut parts = Vec::new();
                for at in 0..6 {
                    parts.extend(auto.istft_stream(
                        real.clone().slice(s![.., .., at..at + 1]),
                        imag.clone().slice(s![.., .., at..at + 1]),
                        &mut ctx,
                    ));
                }
                parts.extend(auto.finish_stream(&mut ctx, None));
                let streamed = Tensor::cat(parts, 1);
                match kernels {
                    true => assert_tensors_close(&streamed, &want, FFT_AGAINST_DFT_MATMUL),
                    false => assert_tensors_close(&streamed, &want, Tolerance::absolute(1e-4)),
                }
            }
        }
    }

    /// An explicit [`Fft`](InverseSpectrumImpl::Fft) builds where the FFT
    /// kernels run and is refused elsewhere (the CPU, a prime length, the
    /// performance device without the kernels), as `Unsupported`,
    /// its message naming `InverseSpectrumImpl::Fft` and its help naming
    /// [`Auto`](InverseSpectrumImpl::Auto).
    #[test]
    #[serial]
    fn test_fft_is_refused_where_the_kernels_do_not_run() {
        let (gpu, _memory) = guarded_performance_device();
        for device in [cpu_device(), gpu] {
            for n in [736, 401] {
                let cfg =
                    InverseStftConfig::new(n, 100).with_spectrum_impl(InverseSpectrumImpl::Fft);
                let built = ModuleInit::<InverseStft>::try_init(&cfg, &device);
                if fft_kernels_run(&device, n) {
                    let built = built.unwrap();
                    assert_eq!(built.spectrum_impl(), InverseSpectrumImpl::Fft);
                    assert!(built.bases.is_none());
                    continue;
                }
                ErrorMatcher::unsupported()
                    .message_contains("InverseSpectrumImpl::Fft:")
                    .report_contains("InverseSpectrumImpl::Auto")
                    .assert_err(&built);
            }
        }
    }

    /// A synthesis built by [`Fft`](InverseSpectrumImpl::Fft) where the
    /// kernels run, then moved to the CPU, still inverts as
    /// [`DftMatmul`](InverseSpectrumImpl::DftMatmul) does there:
    /// [`irfft_rows`] falls back at run time.
    #[test]
    #[serial]
    fn test_a_moved_fft_synthesis_falls_back_at_run_time() {
        use burn::module::Module as _;

        let (gpu, _memory) = guarded_performance_device();
        let cpu = cpu_device();
        let (n, hop) = (736, 184);
        if !fft_kernels_run(&gpu, n) {
            return;
        }
        let cfg = InverseStftConfig::new(n, hop);
        let moved: InverseStft = cfg
            .clone()
            .with_spectrum_impl(InverseSpectrumImpl::Fft)
            .init(&gpu)
            .to_device(&cpu);
        let dft: InverseStft = cfg
            .with_spectrum_impl(InverseSpectrumImpl::DftMatmul)
            .init(&cpu);
        let bins = rfft_bins(n);
        let real: Tensor<3> = seeded_tensor(5, [2, bins, 6], Distribution::Default, &cpu);
        let imag: Tensor<3> = seeded_tensor(6, [2, bins, 6], Distribution::Default, &cpu);
        let want = dft.istft(real.clone(), imag.clone(), None);
        moved
            .istft(real, imag, None)
            .to_data_as::<f32>()
            .assert_approx_eq::<f32>(&want.to_data_as::<f32>(), Tolerance::absolute(1e-4));
    }

    /// A synthesis keeps the bases exactly as an analyzer computed the same
    /// way keeps its tables.
    #[test]
    #[serial]
    fn the_inverse_keeps_bases_as_the_forward_keeps_tables() {
        let (device, _memory) = guarded_performance_device();
        for (inverse, forward) in [
            (InverseSpectrumImpl::DftMatmul, SpectrumImpl::DftMatmul),
            (InverseSpectrumImpl::Fft, SpectrumImpl::Fft),
            (InverseSpectrumImpl::Auto, SpectrumImpl::Auto),
        ] {
            assert_eq!(SpectrumImpl::from(inverse), forward);
            for n in [400, 401, 736] {
                assert_eq!(
                    inverse.keeps_dft_bases(&device, n),
                    forward.keeps_dft_tables(&device, n),
                    "{inverse:?}, n={n}"
                );
            }
        }
    }

    /// [`InverseStftConfig`] defaults to [`Auto`](InverseSpectrumImpl::Auto),
    /// which round-trips through the config's JSON.
    #[test]
    fn test_auto_is_the_default_and_round_trips_through_json() {
        let cfg = InverseStftConfig::new(736, 184);
        assert_eq!(cfg.spectrum_impl, InverseSpectrumImpl::Auto);
        let json = serde_json::to_string(&cfg).unwrap();
        assert!(json.contains("\"Auto\""), "{json}");
        let back = InverseStftConfig::load_binary(json.as_bytes()).unwrap();
        assert_eq!(back.spectrum_impl, InverseSpectrumImpl::Auto);
    }

    /// The overlap-add places each frame at its hop, the frame wider than the
    /// hop or not a multiple of it; and on the performance device too.
    #[test]
    #[serial]
    fn test_overlap_add() {
        let (gpu, _memory) = guarded_performance_device();
        for device in [cpu_device(), gpu.clone()] {
            let frames = Tensor::<3>::from_data(
                [[[1.0f32, 2.0, 3.0, 4.0, 5.0], [10.0, 20.0, 30.0, 40.0, 50.0]]],
                &device,
            );
            let y = overlap_add(frames, 2);
            assert_eq!(
                tensor_to_vec_as::<f32, _>(&y),
                [1.0, 2.0, 13.0, 24.0, 35.0, 40.0, 50.0]
            );
        }
    }

    /// Lengths: `None` drops `N / 2` at each end when centred; a longer
    /// `length` pads with zeros.
    #[test]
    #[serial]
    fn test_lengths() {
        let device = cpu_device();
        let istft: InverseStft = InverseStftConfig::new(8, 2).init(&device);
        let spec = Tensor::<3>::ones([1, 5, 6], &device);
        // 6 frames: (6 - 1) * 2 + 8 = 18 samples, less 4 at each end.
        assert_eq!(
            istft.istft(spec.clone(), spec.clone(), None).dims(),
            [1, 10]
        );
        let long = istft.istft(spec.clone(), spec.clone(), Some(20));
        assert_eq!(long.dims(), [1, 20]);
        assert_eq!(
            tensor_to_vec_as::<f32, _>(&long.slice(s![.., 14..])),
            [0.0; 6]
        );
        let uncentred: InverseStft = InverseStftConfig::new(8, 2)
            .with_center(false)
            .init(&device);
        assert_eq!(uncentred.istft(spec.clone(), spec, None).dims(), [1, 18]);
        ErrorMatcher::constraint().assert_err(&InverseStftConfig::new(8, 9).try_init(&device));
        ErrorMatcher::constraint().assert_err(&InverseStftConfig::new(1, 1).try_init(&device));
    }

    /// A stream's samples, with its finish's, are the whole synthesis',
    /// whatever the chunks of frames: centred or not, a hop that divides the
    /// FFT size or not, one of the FFT size (no overlap), ZONOS3's head
    /// sizes; each to the whole's own length and to a longer one.
    #[test]
    #[serial]
    fn test_stream_matches_istft() {
        let device = cpu_device();
        let cases = [
            (12, 4, true),
            (10, 4, true),
            (10, 4, false),
            (6, 6, true),
            (736, 184, true),
            (2208, 184, true),
        ];
        for (i, &(n, hop, center)) in cases.iter().enumerate() {
            let istft: InverseStft = InverseStftConfig::new(n, hop)
                .with_center(center)
                .init(&device);
            let bins = n / 2 + 1;
            for f in [1, 3, 9] {
                let real: Tensor<3> = seeded_tensor(
                    (10 * i + f) as u64,
                    [2, bins, f],
                    Distribution::Default,
                    &device,
                );
                let imag: Tensor<3> = seeded_tensor(
                    (10 * i + f + 100) as u64,
                    [2, bins, f],
                    Distribution::Default,
                    &device,
                );
                for length in [None, Some(f * hop), Some(f * hop + n)] {
                    let start = if center { n / 2 } else { 0 };
                    let end = length.map_or((f - 1) * hop + n - start, |l| start + l);
                    if end < f * hop {
                        // A cut before the last frame's hop: no stream serves
                        // it (a hop past N / 2, the length `None`).
                        continue;
                    }
                    let whole = istft.istft(real.clone(), imag.clone(), length);
                    for size in [1, 2, f] {
                        let mut ctx = istft.new_stream_context();
                        let mut parts = Vec::new();
                        for at in (0..f).step_by(size) {
                            let end = (at + size).min(f);
                            parts.extend(istft.istft_stream(
                                real.clone().slice(s![.., .., at..end]),
                                imag.clone().slice(s![.., .., at..end]),
                                &mut ctx,
                            ));
                        }
                        parts.extend(istft.finish_stream(&mut ctx, length));
                        if parts.is_empty() {
                            // One centred frame, its own length: no samples.
                            assert_eq!(whole.dims()[1], 0);
                            continue;
                        }
                        assert_tensors_close(
                            &Tensor::cat(parts, 1),
                            &whole,
                            Tolerance::rel_abs(1e-5, 1e-5),
                        );
                    }
                }
            }
        }
    }

    /// A centred stream returns nothing until a frame passes `N / 2`; then
    /// each frame's hop, `F · hop - N / 2` in all.
    #[test]
    #[serial]
    fn test_stream_latency() {
        let device = cpu_device();
        let istft: InverseStft = InverseStftConfig::new(12, 4).init(&device);
        let mut ctx = istft.new_stream_context();
        let frame = || Tensor::<3>::ones([1, 7, 1], &device);
        assert!(istft.istft_stream(frame(), frame(), &mut ctx).is_none());
        let y = istft
            .istft_stream(frame(), frame(), &mut ctx)
            .expect("past N / 2");
        assert_eq!(y.dims(), [1, 2]);
        let y = istft
            .istft_stream(frame(), frame(), &mut ctx)
            .expect("a hop");
        assert_eq!(y.dims(), [1, 4]);
        assert_eq!(ctx.next, 3 * 4);
    }

    #[cfg(feature = "cuda")]
    mod cuda {
        use super::*;
        use crate::support::testing::DeviceMemoryGuard;

        /// On CUDA the FFT kernels run every length bunsen's speech models
        /// transform (the front ends' 400 and 512 points, ZONOS3's 736 and
        /// 2208): an explicit [`Fft`](InverseSpectrumImpl::Fft) builds there,
        /// and [`Auto`](InverseSpectrumImpl::Auto) resolves to it, with no
        /// bases.
        #[test]
        #[serial]
        fn test_fft_builds_and_auto_takes_it_on_cuda() {
            let device = Device::cuda(0);
            let _memory = DeviceMemoryGuard::new(&device);
            for n in [400, 512, 736, 2208] {
                assert!(fft_kernels_run(&device, n), "n={n}");
                assert_eq!(
                    InverseSpectrumImpl::Auto.resolve(&device, n),
                    InverseSpectrumImpl::Fft,
                    "n={n}"
                );
                let cfg = InverseStftConfig::new(n, 184);
                let fft = ModuleInit::<InverseStft>::try_init(
                    &cfg.clone().with_spectrum_impl(InverseSpectrumImpl::Fft),
                    &device,
                )
                .ok_or_panic();
                assert_eq!(fft.spectrum_impl(), InverseSpectrumImpl::Fft, "n={n}");
                let auto: InverseStft = cfg.init(&device);
                assert_eq!(auto.spectrum_impl(), InverseSpectrumImpl::Fft, "n={n}");
                assert!(auto.bases.is_none(), "n={n}");
            }
        }
    }
}
