//! The FFT op against the DFT by matmul, where bunsen's front ends use them.
//!
//! - `log_mel`: the log-mel front end over `jfk_moon` (60 s at 16 kHz,
//!   Whisper's 400-point grid, hop 160), at 80 and 128 mels.
//! - `stft`: [`SlidingStft::spectrum_parts`] over 6000 frames (60 s at hop
//!   160): Whisper's 400, a power of two (512, where burn's `Rfft` runs too),
//!   and a prime (401) the kernels leave to the tables.
//! - `istft`: [`InverseStft`] over 500 frames at ZONOS3's codec head's sizes
//!   (736, 2208) and at a prime (401).
//! - `stft_backward`: the spectrum's power and its gradient, on an autodiff
//!   device.
//! - `lengths`: the spectrum over 3000 frames at lengths either side of
//!   [`fft_kernels_suit`]'s rule: small radices (96, 112 = 16·7, 640) and
//!   radices to 23 with 32 or more butterflies (736, 832 = 64·13, 2208), which
//!   it gives the kernels, and 92 and 368 (4·23, 16·23), 552 (24·23), 752
//!   (16·47) and 1009, which it leaves to the tables. At those, `Auto` and
//!   `DftMatmul` run the same matmul, so the group times the kernels only where
//!   the rule already takes them, and cannot show that the rule is right: to
//!   time the kernels at a length it refuses, widen the rule by hand.
//! - `few_frames`: a streaming push's few frames (1, 16 and 128), where one
//!   cube per row leaves most of the device idle: the STFT at 400 and the
//!   inverse STFT at 736 and 2208.
//!
//! Each case runs `DftMatmul` against `Auto` (and `Rfft` at a power of two):
//! `Auto` runs the kernels where they run that length on the device
//! ([`fft_kernels_run`]), as an explicit `Fft` would, and the matmul
//! elsewhere, where an explicit `Fft` is refused. Run it on an accelerator,
//! with burn's fusion and without:
//!
//! `cargo bench -p bunsen --features vulkan --bench fft`
//! `cargo bench -p bunsen --features vulkan,fusion --bench fft`
//! `cargo bench -p bunsen --features cuda --bench fft`
//!
//! On CUDA the kernels' cost is the matmul's or a little more on a whole
//! front end, and about 2× on the bare spectrum. In a build without an
//! accelerator feature (each turns on `cube-kernels`), `Auto` and `DftMatmul`
//! are the same matmul, and the bench shows `Auto` costs nothing there.
//!
//! [`SlidingStft::spectrum_parts`]: bunsen::ops::signal::SlidingStft::spectrum_parts
//! [`fft_kernels_suit`]: bunsen::ops::signal::fft::fft_kernels_suit

use bunsen::{
    burner::module::ModuleInit,
    kits::speech::support::log_mel::{
        LogMelFrontEndConfig,
        log_mels_of,
    },
    ops::signal::{
        InverseSpectrumImpl,
        InverseStft,
        InverseStftConfig,
        SlidingStft,
        SlidingStftConfig,
        SpectrumImpl,
        fft::{
            fft_kernels_run,
            has_fft_kernels,
        },
    },
    support::{
        audio::load_audio_mono_sr,
        testing::performance_device,
    },
};
use burn::{
    Tensor,
    prelude::Device,
    tensor::{
        Distribution,
        TensorData,
    },
};
use criterion::{
    BenchmarkId,
    Criterion,
    criterion_group,
    criterion_main,
};

/// Whisper's hop, 10 ms at 16 kHz.
const HOP: usize = 160;

/// The STFT cases' frames: 60 s at [`HOP`].
const STFT_FRAMES: usize = 6000;

/// The inverse STFT cases' frames.
const ISTFT_FRAMES: usize = 500;

/// ZONOS3's codec head's hop.
const ISTFT_HOP: usize = 184;

/// Runs `f` and waits for the device, so a sample times the work and not
/// its submission.
fn synced(
    device: &Device,
    f: impl Fn(),
) -> impl Fn() {
    let device = device.clone();
    move || {
        f();
        device.sync().unwrap();
    }
}

fn bench_log_mel(c: &mut Criterion) {
    let device = performance_device();
    let clip = bunsen_test_audio::JFK_MOON;
    let samples = load_audio_mono_sr(clip.path(), clip.sample_rate).expect("jfk_moon decodes");
    let n = samples.len() / HOP * HOP;
    let wave: Tensor<2> =
        Tensor::from_data(TensorData::new(samples[..n].to_vec(), [1, n]), &device);

    let mut group = c.benchmark_group("log_mel");
    for n_mels in [80, 128] {
        for spectrum in [SpectrumImpl::DftMatmul, SpectrumImpl::Auto] {
            let converter = LogMelFrontEndConfig::new()
                .mel_converter_options(n_mels)
                .unwrap()
                .with_spectrum_impl(spectrum)
                .try_init(&device)
                .unwrap();
            let run = synced(&device, || {
                log_mels_of(&converter, wave.clone()).unwrap();
            });
            group.bench_function(BenchmarkId::new(format!("{spectrum:?}"), n_mels), |b| {
                b.iter(&run)
            });
        }
    }
    group.finish();
}

/// The [`SpectrumImpl`]s the bench compares at an `n_fft`-point spectrum:
/// `DftMatmul`, `Auto`, and `Rfft` at a power of two.
fn analyzers(n_fft: usize) -> Vec<SpectrumImpl> {
    let mut impls = vec![SpectrumImpl::DftMatmul, SpectrumImpl::Auto];
    if n_fft.is_power_of_two() {
        impls.push(SpectrumImpl::Rfft);
    }
    impls
}

/// An `n_fft`-point analyzer over whole `n_fft`-sample frames; its hop
/// (Whisper's, or the frame's own where that is shorter) frames a waveform
/// only, and [`SlidingStft::spectrum_parts`] takes frames.
fn analyzer(
    n_fft: usize,
    spectrum: SpectrumImpl,
    device: &Device,
) -> SlidingStft {
    SlidingStftConfig::new()
        .with_win_len(n_fft)
        .with_hop(HOP.min(n_fft))
        .with_n_fft(n_fft)
        .with_spectrum_impl(spectrum)
        .init(device)
}

fn bench_stft(c: &mut Criterion) {
    let device = performance_device();
    let mut group = c.benchmark_group("stft");
    for n_fft in [400, 512, 401] {
        let frames: Tensor<3> =
            Tensor::random([1, STFT_FRAMES, n_fft], Distribution::Default, &device);
        for spectrum in analyzers(n_fft) {
            let stft = analyzer(n_fft, spectrum, &device);
            let run = synced(&device, || {
                stft.spectrum_parts(frames.clone());
            });
            group.bench_function(BenchmarkId::new(format!("{spectrum:?}"), n_fft), |b| {
                b.iter(&run)
            });
        }
    }
    group.finish();
}

fn bench_istft(c: &mut Criterion) {
    let device = performance_device();
    let mut group = c.benchmark_group("istft");
    for n_fft in [736, 2208, 401] {
        let bins = n_fft / 2 + 1;
        let real: Tensor<3> =
            Tensor::random([1, bins, ISTFT_FRAMES], Distribution::Default, &device);
        let imag: Tensor<3> =
            Tensor::random([1, bins, ISTFT_FRAMES], Distribution::Default, &device);
        for spectrum in [InverseSpectrumImpl::DftMatmul, InverseSpectrumImpl::Auto] {
            let istft: InverseStft = InverseStftConfig::new(n_fft, ISTFT_HOP)
                .with_spectrum_impl(spectrum)
                .init(&device);
            let run = synced(&device, || {
                istft.istft(real.clone(), imag.clone(), None);
            });
            group.bench_function(BenchmarkId::new(format!("{spectrum:?}"), n_fft), |b| {
                b.iter(&run)
            });
        }
    }
    group.finish();
}

fn bench_stft_backward(c: &mut Criterion) {
    let device = performance_device().autodiff();
    let mut group = c.benchmark_group("stft_backward");
    for n_fft in [400, 736] {
        let frames: Tensor<3> =
            Tensor::random([1, STFT_FRAMES, n_fft], Distribution::Default, &device);
        for spectrum in [SpectrumImpl::DftMatmul, SpectrumImpl::Auto] {
            let stft = analyzer(n_fft, spectrum, &device);
            let run = synced(&device, || {
                let frames = frames.clone().require_grad();
                let (re, im) = stft.spectrum_parts(frames.clone());
                let grads = (re.square() + im.square()).sum().backward();
                frames.grad(&grads).unwrap();
            });
            group.bench_function(BenchmarkId::new(format!("{spectrum:?}"), n_fft), |b| {
                b.iter(&run)
            });
        }
    }
    group.finish();
}

fn bench_lengths(c: &mut Criterion) {
    let device = performance_device();
    let mut group = c.benchmark_group("lengths");
    for n_fft in [96, 112, 640, 736, 832, 2208, 92, 368, 552, 752, 1009] {
        let frames: Tensor<3> = Tensor::random([1, 3000, n_fft], Distribution::Default, &device);
        for spectrum in [SpectrumImpl::DftMatmul, SpectrumImpl::Auto] {
            let stft = analyzer(n_fft, spectrum, &device);
            let run = synced(&device, || {
                stft.spectrum_parts(frames.clone());
            });
            group.bench_function(BenchmarkId::new(format!("{spectrum:?}"), n_fft), |b| {
                b.iter(&run)
            });
        }
    }
    group.finish();
}

fn bench_few_frames(c: &mut Criterion) {
    let device = performance_device();
    let mut group = c.benchmark_group("few_frames");
    for frames in [1, 16, 128] {
        let input: Tensor<3> = Tensor::random([1, frames, 400], Distribution::Default, &device);
        for spectrum in [SpectrumImpl::DftMatmul, SpectrumImpl::Auto] {
            let stft = analyzer(400, spectrum, &device);
            let run = synced(&device, || {
                stft.spectrum_parts(input.clone());
            });
            group.bench_function(
                BenchmarkId::new(format!("stft_400/{spectrum:?}"), frames),
                |b| b.iter(&run),
            );
        }
        for n_fft in [736, 2208] {
            let bins = n_fft / 2 + 1;
            let real: Tensor<3> = Tensor::random([1, bins, frames], Distribution::Default, &device);
            let imag: Tensor<3> = Tensor::random([1, bins, frames], Distribution::Default, &device);
            for spectrum in [InverseSpectrumImpl::DftMatmul, InverseSpectrumImpl::Auto] {
                let istft: InverseStft = InverseStftConfig::new(n_fft, ISTFT_HOP)
                    .with_spectrum_impl(spectrum)
                    .init(&device);
                let run = synced(&device, || {
                    istft.istft(real.clone(), imag.clone(), None);
                });
                group.bench_function(
                    BenchmarkId::new(format!("istft_{n_fft}/{spectrum:?}"), frames),
                    |b| b.iter(&run),
                );
            }
        }
    }
    group.finish();
}

fn report_paths(_: &mut Criterion) {
    let device = performance_device();
    let runs: Vec<String> = [92, 97, 188, 400, 401, 464, 512, 736, 752, 1009, 2032, 2208]
        .iter()
        .map(|&n| format!("{n}={}", fft_kernels_run(&device, n)))
        .collect();
    eprintln!(
        "device {device:?}: has_fft_kernels={}; kernels run {}",
        has_fft_kernels(&device),
        runs.join(" "),
    );
}

criterion_group! {
    name = fft;
    config = Criterion::default().sample_size(20);
    targets = report_paths, bench_log_mel, bench_stft, bench_istft, bench_stft_backward,
        bench_lengths, bench_few_frames
}
criterion_main!(fft);
