//! bunsen's vocoder against caramel.py's `CaramelVocoder`, in float32 (the
//! release's vocoder is f32 whatever the model's dtype): the audio from take
//! A's patches, decoded whole and streamed 2 patches a chunk with the state
//! carried.
//!
//! Each tolerance's worst measurement is its record in the ledger,
//! `validation/tolerances.yml` (`tts::voxcpm::voxcpm`, by name).

use bunsen::support::testing::{
    NamedBound,
    guarded_performance_device,
};
use serial_test::serial;

use super::*;
use crate::voxcpm::voxcpm::fixtures::VOCODER;

/// The most a sample (strided, or in a window) may stray from the
/// reference's.
pub const SAMPLE_ABS: NamedBound = NamedBound::new("audio sample", 2e-6);

/// The most the audio's sums and RMS may stray, relative to the RMS times
/// the sample count (the sums) or to the RMS.
pub const STATS_REL: NamedBound = NamedBound::new("audio stats", 3e-6);

/// `audio` against the fixture's `part` (`audio` or `stream`): its length,
/// sums and RMS, strided sample and windows.
fn check_audio(
    fixture: &FixtureFile,
    part: &str,
    audio: &[f32],
    device: &Device,
) {
    let at = |k: &str| format!("{part}.{k}");
    let stride: usize = fixture.metadata("sample_stride").parse().unwrap();
    let stats = fixture.doubles(&at("stats"));
    assert_eq!(audio.len() as f64, stats[0], "{part}: the samples");
    let n = audio.len() as f64;
    let sum: f64 = audio.iter().map(|&x| f64::from(x)).sum();
    let abs_sum: f64 = audio.iter().map(|&x| f64::from(x).abs()).sum();
    let rms = (audio.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / n).sqrt();
    let scale = stats[3] * n;
    let rel = [
        (sum - stats[1]).abs() / scale,
        (abs_sum - stats[2]).abs() / scale,
        (rms - stats[3]).abs() / stats[3],
    ];
    let sample: Vec<f32> = audio.iter().step_by(stride).copied().collect();
    let mut worst = absolute_gap(&sample, &fixture.floats(&at("sample")));
    let windows = fixture.floats(&at("windows"));
    let width = fixture.shape(&at("windows"))[1];
    for (start, window) in fixture
        .ints(&at("window_starts"))
        .into_iter()
        .zip(windows.chunks(width))
    {
        let start = start as usize;
        worst = worst.max(absolute_gap(&audio[start..start + width], window));
    }
    eprintln!(
        "{part}: rms {:.3e}, stats rel {rel:?}, sample max {worst:.2e}",
        stats[3]
    );
    let worst_rel = rel.iter().copied().fold(0.0, f64::max);
    STATS_REL.assert_holds(&format!("{part}: stats {rel:?}"), worst_rel, device);
    SAMPLE_ABS.assert_holds(&format!("{part}: sample"), worst, device);
}

/// The fixture's latents, `[1, F, T]`, on `device`.
fn latents(
    fixture: &FixtureFile,
    device: &Device,
) -> Tensor<3> {
    let z: Tensor<2> = fixture_tensor(fixture, "latents", device, DType::F32);
    z.swap_dims(0, 1).unsqueeze_dim(0)
}

mod caramel_2 {
    use super::*;

    /// Take A's patches, decoded whole.
    #[test]
    #[serial]
    fn vocoder() {
        let (device, _memory) = guarded_performance_device();
        let construct = load_construct(MODEL, &device);
        let fixture = FixtureFile::load(VOCODER);
        let audio = construct.vocoder.forward(latents(&fixture, &device));
        check_audio(&fixture, "audio", &host(&audio), &device);
    }

    /// Take A's patches, streamed 2 patches a chunk with the state carried,
    /// as `CaramelEngine.stream` decodes: the chunks' lengths, and the
    /// joined audio against the reference's stream.
    #[test]
    #[serial]
    fn vocoder_stream() {
        let (device, _memory) = guarded_performance_device();
        let construct = load_construct(MODEL, &device);
        let fixture = FixtureFile::load(VOCODER);
        let z = latents(&fixture, &device);
        let t = z.dims()[2];
        let chunk: usize = fixture.metadata("chunk_latents").parse().unwrap();
        let decoder = &construct.vocoder;
        let mut ctx = decoder.new_stream_context();
        let chunks: Vec<Tensor<1>> = (0..t)
            .step_by(chunk)
            .map(|at| {
                let end = (at + chunk).min(t);
                decoder
                    .forward_stream(z.clone().slice(s![.., .., at..end]), &mut ctx)
                    .flatten::<1>(0, 2)
            })
            .collect();
        let lengths: Vec<i64> = chunks.iter().map(|c| c.dims()[0] as i64).collect();
        assert_eq!(lengths, fixture.ints("stream.chunks"), "the chunks");
        check_audio(&fixture, "stream", &host(&Tensor::cat(chunks, 0)), &device);
    }
}
