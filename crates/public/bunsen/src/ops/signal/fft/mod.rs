//! # Real FFTs of any length
//!
//! [`rfft_rows`] and [`irfft_rows`] transform each row of a `[rows, len]`
//! tensor at any `n_fft`, not only powers of two. They follow the
//! `numpy.fft.rfft` / `numpy.fft.irfft` conventions: the forward transform is
//! unnormalized, `X[k] = Σ_n x[n]·e^(-2πikn/n_fft)` over the row zero-padded at
//! its end to `n_fft`; the inverse divides by `n_fft` and ignores the imaginary
//! parts of the DC and Nyquist bins.
//!
//! ## Kernels and the fallback
//!
//! Both are backend extensions (`FftOps`). A build with an accelerator feature
//! (`cuda`, `metal`, `vulkan` or `wgpu`, each of which turns on
//! `cube-kernels`) carries mixed-radix `CubeCL` kernels for burn's cube
//! backends (the `kernel` module, public in a `cube-kernels` build); every
//! other device, or a build without `cube-kernels`, computes the same transform
//! as a DFT by matmul against tables built for the call ([`fallback`], public
//! for callers that want that path, or its tables, by name).
//! [`has_fft_kernels`] says which path a device takes. The check is made at
//! run time because a dependent may enable a burn backend, or burn's fusion,
//! that bunsen was not built for, and an extension called on a backend without
//! an implementation panics.
//!
//! The kernels themselves take the lengths they run well
//! ([`fft_kernels_suit`]): those whose primes are small, or whose largest prime
//! repeats across enough of the row (a lone large prime, such as 1009, would
//! leave one unit of each cube working), and whose buffers fit the device's
//! shared memory. They run on every cube runtime, CUDA included, where they
//! are far more accurate than the matmul, which CUDA computes in TF32 (about
//! 1e-7 of the peak against 1e-4 on the speech models' transforms), and about
//! as fast on a whole front end, though about 2× slower on a bare spectrum.
//! The extension computes any other length by the matmul too, against tables
//! it builds for the call; [`fft_kernels_run`] says, for a device and a
//! length, whether the kernels run, so a caller that holds DFT tables of its
//! own keeps them where they do not. The kernels compute in `f32` whatever
//! their tensors' dtype.
//!
//! Both paths are differentiable: the backward of each transform is the other.
//!
//! ## Performance
//!
//! Measured on 2026-12-17 on an NVIDIA RTX 3090 (card 1 of two) in a
//! Threadripper 3990X under Linux 7.0, NVIDIA driver 595.112.07 and the CUDA
//! 13.0.3 toolkit; rustc 1.100.1, burn 0.22.1, cubecl 0.11.3 and wgpu 30.0.1;
//! bunsen 0.47.0 with the FFT kernels on CUDA (zspacelabs/bunsen#1512),
//! without burn's fusion. The `fft`
//! bench's warm times, in ms (Criterion's point estimates), of
//! [`DftMatmul`](crate::ops::signal::SpectrumImpl::DftMatmul) against
//! [`Auto`](crate::ops::signal::SpectrumImpl::Auto) (and
//! [`InverseSpectrumImpl`](crate::ops::signal::InverseSpectrumImpl)'s pair for
//! the inverse), which takes the kernels at every length here on both
//! devices; a ratio under 1 is `Auto` faster:
//!
//! | bench case | wgpu `DftMatmul` | wgpu `Auto` | wgpu ratio | CUDA `DftMatmul` | CUDA `Auto` | CUDA ratio |
//! |---|---:|---:|---:|---:|---:|---:|
//! | `log_mel/80`: Whisper's log-mel front end, 400-point, over 60 s | 2.019 | 1.449 | 0.72 | 0.762 | 0.963 | 1.26 |
//! | `log_mel/128`: the same at 128 mels (Qwen3-ASR's, Voxtral's) | 2.065 | 1.463 | 0.71 | 0.758 | 0.987 | 1.30 |
//! | `stft/512`: Parakeet's 512-point spectrum, 6000 frames | 0.740 | 0.541 | 0.73 | 0.314 | 0.697 | 2.22 |
//! | `istft/736`: ZONOS3's inverse STFT, 500 frames | 1.347 | 1.231 | 0.91 | 0.536 | 0.525 | 0.98 |
//! | `istft/2208`: the same at 2208 | 1.842 | 1.405 | 0.76 | 1.008 | 1.066 | 1.06 |
//! | `few_frames/stft_400/16`: a 2560-sample streaming push's 16 frames | 0.458 | 0.152 | 0.33 | 0.100 | 0.135 | 1.35 |
//! | `stft_backward/736`: the spectrum's power and its gradient | 2.579 | 3.356 | 1.30 | 1.894 | 5.561 | 2.94 |
//!
//! Whole front ends at the models' shapes, `DftMatmul` → `Auto`, in ms, timed
//! outside the bench, each case in a fresh process: its first call (which
//! compiles the kernels; the driver's shader cache already held them, and a
//! machine's first compile of them took up to 1.4 s), then the median of 30
//! calls, each ended by a device sync:
//!
//! | case | wgpu first call | wgpu warm | CUDA first call | CUDA warm |
//! |---|---:|---:|---:|---:|
//! | Whisper's log-mel (80), a 30 s window | 131 → 90 | 1.931 → 1.220 | 552 → 479 | 0.764 → 0.799 |
//! | the same, a 2560-sample streaming push | 66 → 55 | 1.429 → 0.916 | 387 → 390 | 0.764 → 0.780 |
//! | Parakeet's front end, a 30 s window | 114 → 88 | 3.651 → 3.312 | 393 → 383 | 3.964 → 3.906 |
//! | ZONOS3's inverse STFT at 736, 500 frames | 37 → 23 | 1.113 → 1.058 | 167 → 173 | 0.670 → 0.623 |
//! | the same at 2208 | 51 → 25 | 2.187 → 1.629 | 165 → 186 | 1.320 → 1.415 |
//!
//! On wgpu (here on Vulkan) the kernels win on every model path, warm and on
//! the first call; the one loss is the STFT's backward at 736. On CUDA they
//! cost 0.93-1.07× the matmul's time on the whole front ends above (1.26-1.30×
//! on the bench's 60 s log-mel), about 2× on the bare spectrum and 2.9× on the
//! backward at 736; their accuracy is what takes them there.
//! Built with `--features vulkan` (`CubeCL`'s SPIR-V compiler) in place of
//! `wgpu`, the bench's warm times are 1-27% lower, the backward at 736 ties
//! (2.473 → 2.447 ms), and first calls are slower (the 30 s log-mel's
//! 241 → 175 ms). The bench's commands:
//!
//! ```text
//! CUBECL_WGPU_DEFAULT_DEVICE='DiscreteGpu(1)' cargo bench -p bunsen --features wgpu --bench fft -- --noplot
//! CUDA_VISIBLE_DEVICES=1 cargo bench -p bunsen --features cuda --bench fft -- --noplot
//! ```

pub mod fallback;

#[cfg(feature = "cube-kernels")]
mod cube;
#[cfg(feature = "cube-kernels")]
mod extension;
#[cfg(feature = "cube-kernels")]
pub mod kernel;

use burn::{
    backend::{
        Backend,
        Dispatch,
        Slice,
        TensorMetadata,
        tensor::FloatTensor,
    },
    prelude::*,
};
#[cfg(feature = "cube-kernels")]
pub use extension::FftOps;

use crate::{
    contracts::unpack_shape_contract,
    errors::BunsenError,
};

/// The number of one-sided bins of an `n_fft`-point real transform:
/// `n_fft / 2 + 1`.
pub fn rfft_bins(n_fft: usize) -> usize {
    n_fft / 2 + 1
}

/// Whether bin `k` of an `n_fft`-point real transform is its own mirror: DC,
/// and Nyquist when `n_fft` is even. Every other bin stands for itself and its
/// mirror, so an inverse counts it twice.
pub fn is_edge_bin(
    k: usize,
    n_fft: usize,
) -> bool {
    k == 0 || 2 * k == n_fft
}

/// The real and imaginary `[rows, bins]` parts of a `[2, rows, bins]`
/// spectrum, as [`fallback::rfft`] and `FftOps::fft_rfft` return it.
///
/// Burn's backend API has no split or select-along-a-dim, so this is a slice
/// and a reshape per part.
///
/// # Panics
///
/// If `spectrum` is not `[2, rows, bins]`.
pub fn split_complex<B: Backend>(spectrum: FloatTensor<B>) -> (FloatTensor<B>, FloatTensor<B>) {
    let [rows, bins] = unpack_shape_contract!(
        ["parts", "rows", "bins"],
        &spectrum.shape(),
        &["rows", "bins"],
        &[("parts", 2)]
    );
    let part = |spectrum, part: usize| {
        let slices = [
            Slice::from(part..part + 1),
            Slice::from(0..rows),
            Slice::from(0..bins),
        ];
        B::float_reshape(B::float_slice(spectrum, &slices), Shape::new([rows, bins]))
    };
    (part(spectrum.clone(), 0), part(spectrum, 1))
}

/// The forward transform's arguments, checked as every path that takes them
/// checks them: a `[rows, len]` signal, `n_fft` at least 1 and at least `len`.
///
/// # Returns
///
/// `[rows, len]`.
#[track_caller]
fn rfft_args(
    signal: &[usize],
    n_fft: usize,
) -> [usize; 2] {
    let [rows, len] = unpack_shape_contract!(["rows", "len"], signal);
    assert!(
        n_fft >= 1 && len <= n_fft,
        "rfft: n_fft ({n_fft}) must be at least 1 and at least the row length ({len})"
    );
    [rows, len]
}

/// The inverse transform's arguments, checked as every path that takes them
/// checks them: `n_fft` at least 1, and `[rows, n_fft/2 + 1]` spectra alike.
///
/// # Returns
///
/// `rows`.
#[track_caller]
fn irfft_args(
    real: &[usize],
    imag: &[usize],
    n_fft: usize,
) -> usize {
    assert!(n_fft >= 1, "irfft: n_fft must be at least 1");
    let bins = rfft_bins(n_fft);
    let [rows] = unpack_shape_contract!(["rows", "bins"], real, &["rows"], &[("bins", bins)]);
    crate::contracts::assert_shape_contract!(
        ["rows", "bins"],
        imag,
        &[("rows", rows), ("bins", bins)]
    );
    rows
}

/// The largest radix whose stage beats the matmul however few butterflies
/// it has.
const MAX_CHEAP_RADIX: usize = 7;

/// The largest radix the kernels take at all.
const MAX_RADIX: usize = 23;

/// The fewest butterflies a stage of a radix above [`MAX_CHEAP_RADIX`] needs
/// to beat the matmul.
const MIN_GROUPS: usize = 32;

/// The largest prime factor of `n`, or 1 for `n <= 1`.
fn largest_prime_factor(mut n: usize) -> usize {
    let mut largest = 1;
    let mut p = 2;
    while p * p <= n {
        while n.is_multiple_of(p) {
            largest = p;
            n /= p;
        }
        p += 1;
    }
    match n > 1 {
        true => n,
        false => largest,
    }
}

/// Whether the FFT kernels run an `n_fft`-point transform faster than a DFT
/// by matmul against cached tables: its primes are at most 7, or at most 23
/// with at least 32 butterflies to the largest one's stage. Whisper's 400
/// (`2⁴·5²`) and ZONOS3's 736 and 2208 (`2⁵·23`, `2⁵·3·23`) are in; 92
/// (`4·23`) and any length with a prime of 29 or more are not.
/// Device-independent; [`fft_kernels_run`] adds the device.
///
/// A radix-`p` stage has `n_fft / p` butterflies of `p²` terms each, one
/// unit to a butterfly, so a large `p` costs each unit `p²` twiddles, and few
/// butterflies leave most of the cube idle.
pub fn fft_kernels_suit(n_fft: usize) -> bool {
    let radix = largest_prime_factor(n_fft);
    radix <= MAX_CHEAP_RADIX || (radix <= MAX_RADIX && n_fft / radix >= MIN_GROUPS)
}

/// Whether [`rfft_rows`] and [`irfft_rows`] run the FFT kernels for an
/// `n_fft`-point transform on `device`: a device that has them
/// ([`has_fft_kernels`]), a length they suit ([`fft_kernels_suit`]), and
/// shared buffers that fit the device. Elsewhere they compute a DFT by matmul
/// against tables built for each call, so a caller that keeps DFT tables of
/// its own uses them wherever this is false.
pub fn fft_kernels_run(
    device: &Device,
    n_fft: usize,
) -> bool {
    #[cfg(feature = "cube-kernels")]
    {
        has_fft_kernels(device) && cube::runs_kernel_on(device, n_fft)
    }
    #[cfg(not(feature = "cube-kernels"))]
    {
        let _ = (device, n_fft);
        false
    }
}

/// Whether this build runs the FFT kernels on `device`.
///
/// True for a device of one of burn's cube backends (CUDA, Metal, Vulkan,
/// `wgpu` and the rest), with or without autodiff, in a build with
/// `cube-kernels`, which each of bunsen's accelerator features turns on. A
/// cube device needs a cube backend in the build: one of bunsen's accelerator
/// features, or a burn backend a dependent enables. Under burn's fusion the
/// kernels also need bunsen's `fusion` feature, which registers them with it:
/// a dependent turns burn's fusion on through bunsen's. Elsewhere
/// [`rfft_rows`] and [`irfft_rows`] compute a DFT by matmul, as the kernels'
/// own backend does at a length they do not run well, or whose buffers do not
/// fit the device ([`fft_kernels_run`]).
pub fn has_fft_kernels(device: &Device) -> bool {
    #[cfg(feature = "cube-kernels")]
    {
        extension_runs_on(
            &Dispatch::name(device.as_dispatch()),
            cfg!(feature = "fusion"),
        )
    }
    #[cfg(not(feature = "cube-kernels"))]
    {
        let _ = device;
        false
    }
}

/// The error of an explicit FFT choice, `owner` (`"SpectrumImpl::Fft"`),
/// built where the FFT kernels do not run an `n_fft`-point transform on
/// `device` ([`fft_kernels_run`]).
///
/// An [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported)
/// error: the request is valid, and this device or build does not run it. Its
/// message names `owner`, its details say which of the rule's parts failed,
/// and its help names `auto`, the choice that falls back.
pub(crate) fn fft_kernels_refused(
    owner: &'static str,
    auto: &'static str,
    device: &Device,
    n_fft: usize,
) -> BunsenError {
    let backend = Dispatch::name(device.as_dispatch());
    BunsenError::unsupported(format!(
        "{owner}: the FFT kernels do not run a {n_fft}-point transform on {backend}"
    ))
    .with_details(format!(
        "cube-kernels in this build: {}\n\
         the device has the kernels (has_fft_kernels): {}\n\
         the kernels suit the length (fft_kernels_suit({n_fft})): {}\n\
         the kernels run (fft_kernels_run, which also checks the device's shared memory): false",
        cfg!(feature = "cube-kernels"),
        has_fft_kernels(device),
        fft_kernels_suit(n_fft),
    ))
    .with_help(format!(
        "{auto} takes the FFT kernels where they run and the DFT by matmul elsewhere"
    ))
}

/// Whether [`FftOps`] has an implementation for the dispatch backend named
/// `name`, which spells its stack (`dispatch<autodiff<fusion<cubecl<..>>>>`):
/// a cube backend, under fusion only when bunsen's `fusion` feature
/// (`fusion_registered`) registered the extension with it.
#[cfg_attr(not(feature = "cube-kernels"), allow(dead_code))]
fn extension_runs_on(
    name: &str,
    fusion_registered: bool,
) -> bool {
    name.contains("cubecl<") && (fusion_registered || !name.contains("fusion<"))
}

/// The one-sided spectrum of each row of a `[rows, len]` real signal,
/// zero-padded at its end to `n_fft`.
///
/// # Returns
///
/// The real and imaginary `[rows, n_fft/2 + 1]` parts.
///
/// # Panics
///
/// If `n_fft` is zero or `len > n_fft`.
pub fn rfft_rows(
    signal: Tensor<2>,
    n_fft: usize,
) -> (Tensor<2>, Tensor<2>) {
    let [rows, _] = rfft_args(&signal.dims(), n_fft);
    let spectrum = match has_fft_kernels(&signal.device()) {
        #[cfg(feature = "cube-kernels")]
        true => <Dispatch as FftOps>::fft_rfft(signal.into_dispatch(), n_fft),
        _ => fallback::rfft::<Dispatch>(signal.into_dispatch(), n_fft),
    };
    #[cfg(any(debug_assertions, test))]
    crate::contracts::assert_shape_contract_periodically!(
        ["parts", "rows", "bins"],
        &spectrum.shape(),
        &[("parts", 2), ("rows", rows), ("bins", rfft_bins(n_fft))]
    );
    #[cfg(not(any(debug_assertions, test)))]
    let _ = rows;
    let (real, imag) = split_complex::<Dispatch>(spectrum);
    (Tensor::from_dispatch(real), Tensor::from_dispatch(imag))
}

/// The `[rows, n_fft]` real signal of each row of a one-sided spectrum: the
/// inverse of [`rfft_rows`] at the same `n_fft`.
///
/// `real` and `imag` are `[rows, n_fft/2 + 1]`. The imaginary parts of the DC
/// bin, and of the Nyquist bin when `n_fft` is even, are ignored.
///
/// # Panics
///
/// If `n_fft` is zero, or the spectra are not `[rows, n_fft/2 + 1]` alike.
pub fn irfft_rows(
    real: Tensor<2>,
    imag: Tensor<2>,
    n_fft: usize,
) -> Tensor<2> {
    let rows = irfft_args(&real.dims(), &imag.dims(), n_fft);
    let signal: Tensor<2> = match has_fft_kernels(&real.device()) {
        #[cfg(feature = "cube-kernels")]
        true => Tensor::from_dispatch(<Dispatch as FftOps>::fft_irfft(
            real.into_dispatch(),
            imag.into_dispatch(),
            n_fft,
        )),
        _ => Tensor::from_dispatch(fallback::irfft::<Dispatch>(
            real.into_dispatch(),
            imag.into_dispatch(),
            n_fft,
        )),
    };
    #[cfg(any(debug_assertions, test))]
    crate::contracts::assert_shape_contract_periodically!(
        ["rows", "n_fft"],
        &signal.dims(),
        &[("rows", rows), ("n_fft", n_fft)]
    );
    #[cfg(not(any(debug_assertions, test)))]
    let _ = rows;
    signal
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::support::testing::{
        NamedBound,
        TestBackend,
        performance_device,
    };

    #[test]
    fn largest_prime_factor_of_the_front_ends_sizes() {
        for (n, p) in [
            (0, 1),
            (1, 1),
            (2, 2),
            (400, 5),
            (512, 2),
            (736, 23),
            (2208, 23),
            (1009, 1009),
        ] {
            assert_eq!(largest_prime_factor(n), p, "n={n}");
        }
    }

    /// The kernel takes small radices at any length, and radices up to 23
    /// with enough butterflies (the front ends' sizes); a radix of 11 to 23
    /// with few butterflies, or any larger one, goes to the matmul.
    #[test]
    fn the_kernel_suits_small_radices_and_well_spread_mid_ones() {
        for n in [1, 2, 5, 7, 48, 112, 400, 512, 736, 832, 1216, 2208, 32 * 23] {
            assert!(fft_kernels_suit(n), "n={n} should run the kernel");
        }
        for n in [11, 23, 92, 152, 368, 29, 97, 16 * 47, 16 * 127, 401, 1009] {
            assert!(!fft_kernels_suit(n), "n={n} should run the matmul");
        }
    }

    /// The extension runs on a cube backend, with or without autodiff, and
    /// under fusion only when bunsen registered it there; never on the CPU.
    #[test]
    fn the_extension_runs_on_the_cube_backends_it_is_registered_with() {
        for (name, registered, runs) in [
            ("dispatch<cubecl<wgpu<vulkan>>>", false, true),
            ("dispatch<autodiff<cubecl<cuda<f32>>>>", false, true),
            ("dispatch<fusion<cubecl<wgpu<vulkan>>>>", false, false),
            ("dispatch<fusion<cubecl<wgpu<vulkan>>>>", true, true),
            ("dispatch<autodiff<fusion<cubecl<cuda<f32>>>>>", true, true),
            ("dispatch<flex>", true, false),
            ("dispatch<autodiff<flex>>", false, false),
        ] {
            assert_eq!(
                extension_runs_on(name, registered),
                runs,
                "{name}, fusion registered: {registered}"
            );
        }
    }

    /// Whether the test device has the kernels: an accelerator feature, which
    /// turns on `cube-kernels` and makes `performance_device()` a cube device.
    const KERNEL_BUILD: bool = cfg!(any(
        feature = "cuda",
        feature = "metal",
        feature = "vulkan",
        feature = "wgpu"
    ));

    /// The kernels run where the device has them, CUDA included, at a
    /// length they suit whose buffers fit its shared memory (736 takes 12 KB,
    /// under the 32 KB of the smallest, Metal's); a million points fit no
    /// device.
    #[test]
    fn the_kernels_run_where_the_device_has_them_and_the_length_fits() {
        let device = performance_device();
        assert_eq!(fft_kernels_run(&device, 400), KERNEL_BUILD);
        assert_eq!(
            fft_kernels_run(&device.clone().autodiff(), 736),
            KERNEL_BUILD
        );
        assert!(!fft_kernels_run(&device, 401));
        assert!(!fft_kernels_run(&device, 1 << 20));
    }

    /// The test device takes the extension in a kernel build, so the tests
    /// below cover it there and the fallback elsewhere.
    #[test]
    fn the_test_device_has_the_kernels_exactly_in_an_accelerator_build() {
        let device = performance_device();
        assert_eq!(has_fft_kernels(&device), KERNEL_BUILD);
        assert_eq!(has_fft_kernels(&device.autodiff()), KERNEL_BUILD);
    }

    /// Called directly, the extension checks the shapes before it launches a
    /// kernel: an `imag` a bin short would otherwise be read past its end.
    #[cfg(feature = "cube-kernels")]
    #[test]
    fn the_extension_refuses_spectra_that_do_not_match() {
        let device = performance_device();
        if !fft_kernels_run(&device, 8) {
            return;
        }
        let real = Tensor::<2>::zeros([2, 5], &device);
        let imag = Tensor::<2>::zeros([2, 4], &device);
        let launch = std::panic::AssertUnwindSafe(|| {
            <Dispatch as FftOps>::fft_irfft(real.into_dispatch(), imag.into_dispatch(), 8)
        });
        let panic = std::panic::catch_unwind(launch).expect_err("a short `imag` must panic");
        let message = panic
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| panic.downcast_ref::<&str>().copied())
            .unwrap_or_default();
        assert!(
            message.contains("bins"),
            "the panic should be the spectra's shape contract: {message:?}"
        );
    }

    /// `2π·(n·k mod n_fft)/n_fft`, in `f64`.
    fn theta(
        n: usize,
        k: usize,
        n_fft: usize,
    ) -> f64 {
        core::f64::consts::TAU * ((n * k) % n_fft) as f64 / n_fft as f64
    }

    /// `numpy.fft.rfft` of each `len`-sample row of `data`, by direct
    /// summation in `f64`: the real parts of every row, then the imaginary.
    fn reference_rfft(
        data: &[f64],
        len: usize,
        n_fft: usize,
    ) -> (Vec<f64>, Vec<f64>) {
        data.chunks(len)
            .flat_map(|row| {
                (0..rfft_bins(n_fft)).map(move |k| {
                    row.iter()
                        .enumerate()
                        .fold((0.0, 0.0), |(re, im), (n, &x)| {
                            let angle = theta(n, k, n_fft);
                            (re + x * angle.cos(), im - x * angle.sin())
                        })
                })
            })
            .unzip()
    }

    fn signal(
        rows: usize,
        len: usize,
    ) -> Vec<f64> {
        (0..rows * len)
            .map(|i| ((i as f64) * 0.73).sin() + 0.25 * ((i as f64) * 1.9).cos())
            .collect()
    }

    /// The FFT kernels' largest error per unit of scale against an `f64`
    /// DFT: `2e-4`. CUDA gets `3e-6`, about three times its worst (RTX 3090:
    /// 1.7e-7 forward, 1.1e-6 for the inverse of the forward at 2208 points).
    const KERNEL_ERROR: NamedBound =
        NamedBound::new("fft kernels", 2e-4).on_backend(TestBackend::Cuda, 3e-6);

    /// The DFT by matmul's (on a device without the kernels, or at a length
    /// they leave to it): `2e-4` in `f32`. CUDA runs the matmul in TF32, with
    /// errors near `2⁻¹¹` (at worst 1.0e-3 inverting 97 points on an RTX
    /// 3090, 9.9e-4 inverting 400 on an RTX 5060), and gets `2e-3`.
    const MATMUL_ERROR: NamedBound =
        NamedBound::new("fft matmul", 2e-4).on_backend(TestBackend::Cuda, 2e-3);

    fn to_vec(tensor: Tensor<2>) -> Vec<f64> {
        tensor
            .into_data()
            .convert::<f64>()
            .try_to_vec::<f64>()
            .unwrap()
    }

    /// The largest absolute difference between `actual` and `expected`.
    fn max_error(
        actual: Tensor<2>,
        expected: &[f64],
    ) -> f64 {
        to_vec(actual)
            .iter()
            .zip(expected)
            .map(|(a, e)| (a - e).abs())
            .fold(0.0, f64::max)
    }

    /// Asserts `actual` within [`KERNEL_ERROR`] of `expected` per unit of
    /// `scale` where the kernels run an `n_fft`-point transform on its
    /// device, and within [`MATMUL_ERROR`] elsewhere.
    #[track_caller]
    fn assert_close(
        actual: Tensor<2>,
        expected: &[f64],
        scale: f64,
        n_fft: usize,
        what: &str,
    ) {
        let device = actual.device();
        let bound = match fft_kernels_run(&device, n_fft) {
            true => KERNEL_ERROR,
            false => MATMUL_ERROR,
        };
        let worst = max_error(actual, expected);
        bound.assert_holds(what, worst / scale, &device);
    }

    /// Lengths covering one and several stages, each prime radix the kernels
    /// meet in bunsen's front ends (2, 3, 5, 23; ZONOS3's 736 and 2208), a
    /// mid prime the kernels take (832, 13·64) and lengths they leave to the
    /// matmul (23 alone, 97), odd sizes without a Nyquist bin, and rows
    /// shorter than `n_fft`.
    const CASES: [(usize, usize); 13] = [
        (1, 1),
        (2, 2),
        (5, 5),
        (6, 7),
        (12, 12),
        (23, 23),
        (24, 30),
        (400, 400),
        (400, 512),
        (736, 736),
        (2208, 2208),
        (832, 832),
        (97, 97),
    ];

    #[test]
    fn rfft_rows_matches_a_direct_dft() {
        let device = performance_device();
        for (len, n_fft) in CASES {
            let rows = 3;
            let data = signal(rows, len);
            let x = Tensor::<2>::from_data(TensorData::new(data.clone(), [rows, len]), &device);
            let (re, im) = rfft_rows(x, n_fft);
            let (want_re, want_im) = reference_rfft(&data, len, n_fft);
            let scale = (len as f64).max(1.0);
            let what = |part| format!("rfft {part}, len={len} n_fft={n_fft}");
            assert_close(re, &want_re, scale, n_fft, &what("re"));
            assert_close(im, &want_im, scale, n_fft, &what("im"));
        }
    }

    /// The kernels compute in `f32` whatever the dtype: an `f16` row's
    /// spectrum is its exact spectrum, rounded to `f16` once. A twiddle
    /// angle in `f16` would miss its index's low bits past 2048 points.
    #[test]
    fn rfft_rows_of_f16_rows_rounds_only_the_output() {
        let device = performance_device();
        for n_fft in [736, 2208] {
            if !fft_kernels_run(&device, n_fft) {
                continue;
            }
            let x = Tensor::<2>::from_data(TensorData::new(signal(2, n_fft), [2, n_fft]), &device)
                .cast(burn::tensor::DType::F16);
            let rounded = to_vec(x.clone());
            let (re, im) = rfft_rows(x, n_fft);
            let (want_re, want_im) = reference_rfft(&rounded, n_fft, n_fft);
            let peak = want_re
                .iter()
                .chain(&want_im)
                .fold(0.0_f64, |m, v| m.max(v.abs()));
            for (got, want, part) in [(re, want_re, "re"), (im, want_im, "im")] {
                let worst = max_error(got, &want);
                assert!(
                    worst <= 1e-3 * peak,
                    "{part}, n_fft={n_fft}: max error {worst:e} against a peak of {peak:e}"
                );
            }
        }
    }

    #[test]
    fn irfft_rows_inverts_rfft_rows() {
        let device = performance_device();
        for (len, n_fft) in CASES {
            let rows = 2;
            let data = signal(rows, len);
            let x = Tensor::<2>::from_data(TensorData::new(data.clone(), [rows, len]), &device);
            let (re, im) = rfft_rows(x, n_fft);
            let back = irfft_rows(re, im, n_fft);
            let want: Vec<f64> = data
                .chunks(len)
                .flat_map(|row| {
                    row.iter()
                        .copied()
                        .chain(core::iter::repeat_n(0.0, n_fft - len))
                })
                .collect();
            assert_close(
                back,
                &want,
                1.0,
                n_fft,
                &format!("irfft(rfft), len={len} n_fft={n_fft}"),
            );
        }
    }

    /// Per-bin loss weights, distinct per bin.
    fn bin_weights(bins: usize) -> (Vec<f64>, Vec<f64>) {
        (0..bins)
            .map(|k| (1.0 + 0.3 * k as f64, 0.5 - 0.2 * k as f64))
            .unzip()
    }

    /// The gradient of `Σ c·re + d·im` over `rfft_rows` is
    /// `dx[n] = Σ_k c[k]·cos θ - d[k]·sin θ`, `θ = 2πkn/n_fft`.
    #[test]
    fn rfft_rows_backward_matches_the_analytic_gradient() {
        let device = performance_device().autodiff();
        for (len, n_fft) in [(5, 5), (7, 8), (12, 12), (23, 23)] {
            let bins = rfft_bins(n_fft);
            let x = Tensor::<2>::from_data(TensorData::new(signal(2, len), [2, len]), &device)
                .require_grad();
            let (c, d) = bin_weights(bins);
            let c_t = Tensor::<2>::from_data(TensorData::new(c.clone(), [1, bins]), &device);
            let d_t = Tensor::<2>::from_data(TensorData::new(d.clone(), [1, bins]), &device);
            let (re, im) = rfft_rows(x.clone(), n_fft);
            let grads = (re * c_t + im * d_t).sum().backward();
            let row: Vec<f64> = (0..len)
                .map(|n| {
                    (0..bins)
                        .map(|k| c[k] * theta(n, k, n_fft).cos() - d[k] * theta(n, k, n_fft).sin())
                        .sum()
                })
                .collect();
            let want = [row.clone(), row].concat();
            assert_close(
                x.grad(&grads).unwrap(),
                &want,
                bins as f64,
                n_fft,
                &format!("rfft backward, len={len} n_fft={n_fft}"),
            );
        }
    }

    /// The gradient of `Σ g·y` over `irfft_rows` is
    /// `dRe X[k] = w_k/n_fft·Σ_t g[t]·cos θ` and `dIm X[k] = -w_k/n_fft·Σ_t
    /// g[t]·sin θ`, `w_k` 1 at DC and Nyquist and 2 elsewhere.
    #[test]
    fn irfft_rows_backward_matches_the_analytic_gradient() {
        let device = performance_device().autodiff();
        for n_fft in [5, 8, 12, 23] {
            let bins = rfft_bins(n_fft);
            let (re0, im0) = bin_weights(bins);
            let re =
                Tensor::<2>::from_data(TensorData::new(re0, [1, bins]), &device).require_grad();
            let im =
                Tensor::<2>::from_data(TensorData::new(im0, [1, bins]), &device).require_grad();
            let g = signal(1, n_fft);
            let g_t = Tensor::<2>::from_data(TensorData::new(g.clone(), [1, n_fft]), &device);
            let grads = (irfft_rows(re.clone(), im.clone(), n_fft) * g_t)
                .sum()
                .backward();
            let (mut want_re, mut want_im) = (Vec::new(), Vec::new());
            for k in 0..bins {
                let w = match k == 0 || 2 * k == n_fft {
                    true => 1.0,
                    false => 2.0,
                } / n_fft as f64;
                let cos_sum: f64 = g
                    .iter()
                    .enumerate()
                    .map(|(t, gt)| gt * theta(t, k, n_fft).cos())
                    .sum();
                let sin_sum: f64 = g
                    .iter()
                    .enumerate()
                    .map(|(t, gt)| gt * theta(t, k, n_fft).sin())
                    .sum();
                want_re.push(w * cos_sum);
                want_im.push(-w * sin_sum);
            }
            assert_close(
                re.grad(&grads).unwrap(),
                &want_re,
                1.0,
                n_fft,
                &format!("irfft backward re, n_fft={n_fft}"),
            );
            assert_close(
                im.grad(&grads).unwrap(),
                &want_im,
                1.0,
                n_fft,
                &format!("irfft backward im, n_fft={n_fft}"),
            );
        }
    }

    #[test]
    fn split_complex_takes_the_real_and_imaginary_planes() {
        let device = performance_device();
        let spectrum = Tensor::<3>::from_data(
            [
                [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
                [[-1.0, -2.0, -3.0], [-4.0, -5.0, -6.0]],
            ],
            &device,
        );
        let (re, im) = split_complex::<Dispatch>(spectrum.into_dispatch());
        let (re, im) = (
            Tensor::<2>::from_dispatch(re),
            Tensor::<2>::from_dispatch(im),
        );
        assert_eq!(to_vec(re), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(to_vec(im), [-1.0, -2.0, -3.0, -4.0, -5.0, -6.0]);
    }

    #[test]
    #[should_panic(expected = "parts")]
    fn split_complex_rejects_a_spectrum_without_two_planes() {
        let device = performance_device();
        let spectrum = Tensor::<3>::zeros([3, 2, 4], &device);
        let _ = split_complex::<Dispatch>(spectrum.into_dispatch());
    }

    #[test]
    fn irfft_rows_ignores_the_dc_and_nyquist_imaginary_parts() {
        let device = performance_device();
        let n_fft = 6;
        let re = Tensor::<2>::from_data([[1.0, 2.0, -1.0, 0.5]], &device);
        let im = Tensor::<2>::from_data([[0.0, 0.5, 1.5, 0.0]], &device);
        let im_noisy = Tensor::<2>::from_data([[3.0, 0.5, 1.5, -2.0]], &device);
        let clean = irfft_rows(re.clone(), im, n_fft).into_data();
        let noisy = irfft_rows(re, im_noisy, n_fft).into_data();
        clean.assert_approx_eq::<f32>(&noisy, burn::tensor::Tolerance::absolute(1e-5));
    }
}
