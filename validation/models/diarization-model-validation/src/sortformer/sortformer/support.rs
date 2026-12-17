pub(crate) use bunsen::support::testing::{
    NamedTolerance,
    TensorRecord,
    TestBackend,
};
pub(crate) use burn::prelude::*;
pub(crate) use serde::Deserialize;

/// The reference model, generated from the `parakeet-rs` export.
#[cfg(feature = "sortformer-reference")]
pub mod reference {
    pub use bind_sortformer_onnx::onnx_gen::*;
}

/// The mel channel count of `Nemotron-3-Diarization`.
pub const N_MELS: usize = 128;

/// The pre-encode embedding width: what the speaker cache and FIFO hold.
pub const D_ENC: usize = 512;

/// The speakers `Nemotron-3-Diarization` tells apart.
pub const N_SPEAKERS: usize = 8;

/// Mel frames per 80 ms frame, and 10 ms frames per 80 ms frame.
pub const SUBSAMPLING: usize = 8;

/// The fixture onnxruntime wrote: see the crate docs.
pub fn onnx_reference() -> OnnxReference {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/testdata/sortformer/sortformer/onnx_reference.json"
    );
    let text = std::fs::read_to_string(path).expect("read the onnx reference fixture");
    serde_json::from_str(&text).expect("parse the onnx reference fixture")
}

/// `testdata/sortformer/sortformer/onnx_reference.json`.
#[derive(Debug, Deserialize)]
pub struct OnnxReference {
    /// The export and revision the fixture was made from.
    pub source: String,

    /// The runtime that computed it.
    pub runtime: String,

    /// The Nemotron streaming step, at each geometry.
    pub nemotron: Vec<StepRecord>,

    /// The v2.1 export and revision.
    pub v2_1_source: String,

    /// The v2.1 streaming step, at each geometry.
    pub v2_1: Vec<V21StepRecord>,
}

/// The v2.1 speakers: 4.
pub const V2_N_SPEAKERS: usize = 4;

/// One v2.1 streaming step on synthetic input.
#[derive(Debug, Deserialize)]
pub struct V21StepRecord {
    /// The chunk's length, in mel frames.
    pub mel_frames: usize,

    /// The speaker cache's allocated frames.
    pub spkcache_frames: usize,

    /// The speaker cache's valid frames.
    pub spkcache_valid: usize,

    /// The FIFO's allocated frames.
    pub fifo_frames: usize,

    /// The FIFO's valid frames.
    pub fifo_valid: usize,

    /// `spkcache_fifo_chunk_preds [1, C+F+T/8, 4]`, the 80 ms predictions.
    pub preds: TensorRecord,

    /// `chunk_pre_encode_embs [1, T/8, 512]`.
    pub chunk_pre_encode_embs: TensorRecord,

    /// `chunk_pre_encode_lengths [1]`.
    pub chunk_pre_encode_lengths: Vec<i64>,
}

impl V21StepRecord {
    /// The 80 ms frames the predictions cover, as allocated.
    pub fn output_frames(&self) -> usize {
        self.spkcache_frames + self.fifo_frames + self.mel_frames.div_ceil(SUBSAMPLING)
    }
}

/// One streaming step on synthetic input.
#[derive(Debug, Deserialize)]
pub struct StepRecord {
    /// The chunk's length, in mel frames.
    pub mel_frames: usize,

    /// The speaker cache's allocated frames.
    pub spkcache_frames: usize,

    /// The speaker cache's valid frames.
    pub spkcache_valid: usize,

    /// The FIFO's allocated frames.
    pub fifo_frames: usize,

    /// The FIFO's valid frames.
    pub fifo_valid: usize,

    /// `preds_diar [1, C+F+T/8, 8]`, the 80 ms predictions.
    pub preds_diar: TensorRecord,

    /// `preds_hires [1, 8*(C+F+T/8), 8]`, the 10 ms predictions.
    pub preds_hires: TensorRecord,

    /// `chunk_pre_encode_embs [1, T/8, 512]`.
    pub chunk_pre_encode_embs: TensorRecord,

    /// `chunk_pre_encode_lengths [1]`.
    pub chunk_pre_encode_lengths: Vec<i64>,
}

impl StepRecord {
    /// The 80 ms frames the predictions cover: the cache's, the FIFO's and
    /// the chunk's, as allocated.
    pub fn output_frames(&self) -> usize {
        self.spkcache_frames + self.fifo_frames + self.mel_frames.div_ceil(SUBSAMPLING)
    }
}

/// A deterministic `[1, frames, N_MELS]` stand-in for log-mel features: a
/// tonal pattern that moves through time, and a ramp of noise. The formula
/// `validation/tools/gen_sortformer_fixtures.py` uses.
pub fn synthetic_chunk(
    frames: usize,
    device: &Device,
) -> Tensor<3> {
    use std::f64::consts::PI;
    let data: Vec<f32> = (0..frames * N_MELS)
        .map(|k| {
            let (t, f) = ((k / N_MELS) as f64, (k % N_MELS) as f64);
            let noise = ((t * 31.0 + f * 17.0) % 97.0) / 48.5 - 1.0;
            (3.0 * (2.0 * PI * (f / 16.0 + t / 30.0)).sin() + 0.3 * noise) as f32
        })
        .collect();
    Tensor::from_data(TensorData::new(data, [1, frames, N_MELS]), device)
}

/// A deterministic `[1, frames, D_ENC]` stand-in for pre-encode embeddings;
/// `salt` varies it.
pub fn synthetic_embeddings(
    frames: usize,
    salt: usize,
    device: &Device,
) -> Tensor<3> {
    use std::f64::consts::PI;
    let salt = salt as f64;
    let data: Vec<f32> = (0..frames * D_ENC)
        .map(|k| {
            let (r, c) = ((k / D_ENC) as f64, (k % D_ENC) as f64);
            let noise = ((r * 13.0 + c * 7.0 + salt * 29.0) % 89.0) / 44.5 - 1.0;
            (2.0 * (2.0 * PI * (c / 37.0 + r / 11.0 + salt / 5.0)).sin() + 0.5 * noise) as f32
        })
        .collect();
    Tensor::from_data(TensorData::new(data, [1, frames, D_ENC]), device)
}

/// A length, as the graph takes it: `[1]`, `i64` (the graph's own constants
/// are `i64`, and a backend's default integer may not be).
pub fn graph_length(
    value: usize,
    device: &Device,
) -> Tensor<1, Int> {
    Tensor::from_data(
        TensorData::from([value as i64]),
        (device, burn::tensor::DType::I64),
    )
}

/// `testdata/sortformer/sortformer/ami_reference.json`: `NeMo`'s own
/// diarization of `bunsen-test-audio`'s AMI excerpt
/// (`validation/tools/gen_sortformer_ami_fixture.py`).
#[derive(Debug, Deserialize)]
pub struct AmiReference {
    /// The checkpoint the reference ran.
    pub source: String,

    /// The clip.
    pub clip: String,

    /// Per latency preset.
    pub presets: std::collections::BTreeMap<String, AmiPreset>,
}

/// `NeMo`'s run of one preset.
#[derive(Debug, Deserialize)]
pub struct AmiPreset {
    /// The 10 ms speaker probabilities, `[1, frames, 8]`.
    pub probs: TensorRecord,

    /// md-eval's scores of the unfiltered turns against the RTTM, collar
    /// 0.25 s, overlap scored.
    pub der: DerRecord,
}

/// A diarization error rate and its parts, as fractions of the scored
/// reference speech.
#[derive(Debug, Deserialize)]
pub struct DerRecord {
    /// The error rate.
    pub der: f64,

    /// Speaker confusion.
    pub confusion: f64,

    /// False alarm.
    pub false_alarm: f64,

    /// Missed speech.
    pub missed: f64,
}

/// The fixture `NeMo` wrote: see [`AmiReference`].
pub fn ami_reference() -> AmiReference {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/testdata/sortformer/sortformer/ami_reference.json"
    );
    let text = std::fs::read_to_string(path).expect("read the AMI reference fixture");
    serde_json::from_str(&text).expect("parse the AMI reference fixture")
}

/// `testdata/sortformer/sortformer/ami_reference_v2.json`: `NeMo`'s own
/// diarization of the AMI excerpt by the streaming Sortformer v2 and v2.1
/// (`validation/tools/gen_sortformer_v2_ami_fixture.py`).
#[derive(Debug, Deserialize)]
pub struct AmiReferenceV2 {
    /// The runtime that computed it.
    pub runtime: String,

    /// The clip.
    pub clip: String,

    /// Per model: `v2`, `v2_1`.
    pub models: std::collections::BTreeMap<String, AmiModel>,
}

/// `NeMo`'s runs of one model.
#[derive(Debug, Deserialize)]
pub struct AmiModel {
    /// The checkpoint.
    pub source: String,

    /// Per latency preset; each preset's `probs` are the 80 ms
    /// probabilities, `[1, frames, 4]`.
    pub presets: std::collections::BTreeMap<String, AmiPreset>,
}

/// The fixture `NeMo` wrote: see [`AmiReferenceV2`].
pub fn ami_reference_v2() -> AmiReferenceV2 {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/testdata/sortformer/sortformer/ami_reference_v2.json"
    );
    let text = std::fs::read_to_string(path).expect("read the v2 AMI reference fixture");
    serde_json::from_str(&text).expect("parse the v2 AMI reference fixture")
}

/// The tolerance of the speaker probabilities, against onnxruntime's run of the
/// published graph: relative `1e-3`, absolute `1e-4`.
///
/// On CUDA, whose TF32 matmuls round differently: relative `1e-3` and absolute
/// `2e-3`, about twice its largest error in validation's cuda f32 pass
/// (8.8e-4).
pub const ONNX_PREDS: NamedTolerance =
    NamedTolerance::new("onnx preds", 1e-3, 1e-4).on_backend(TestBackend::Cuda, 1e-3, 2e-3);

/// The tolerance of the pre-encoder's chunk embeddings, against onnxruntime's
/// run of the published graph: relative `1e-3`, absolute `1e-3`.
///
/// On CUDA, whose TF32 matmuls round differently: relative `1e-3` and absolute
/// `6e-2`, about twice its largest error in validation's cuda f32 pass
/// (2.7e-2).
pub const ONNX_EMBEDDINGS: NamedTolerance =
    NamedTolerance::new("onnx embeddings", 1e-3, 1e-3).on_backend(TestBackend::Cuda, 1e-3, 6e-2);

#[cfg(feature = "checkpoints")]
pub use validation_support::weights_cache;

/// A Sortformer row's file under `key`, fetched into [`weights_cache`]
/// alone, without loading the row.
#[cfg(feature = "checkpoints")]
pub fn row_file(
    row: &str,
    key: &str,
) -> std::path::PathBuf {
    use bunsen::{
        data::resources::ResourceSet,
        kits::speech::diarization::sortformer::pretrained::default_sortformer_factory,
    };
    let (_, found) = default_sortformer_factory()
        .lookup(row)
        .unwrap_or_else(|e| panic!("{row}: {e}"));
    let mut map = ResourceSet::new(found.resource_set().name.clone());
    map.insert(
        found
            .resource_set()
            .try_get(key)
            .expect("the resource")
            .clone(),
    );
    weights_cache()
        .load(&map)
        .unwrap_or_else(|e| panic!("{row}: {e}"))
        .try_path(key)
        .expect("the fetched file")
        .to_path_buf()
}

/// `Nemotron-3-Diarization`, through bunsen's factory and [`weights_cache`].
#[cfg(feature = "checkpoints")]
pub fn load_construct(
    device: &Device
) -> std::sync::Arc<bunsen::kits::speech::diarization::sortformer::SortformerConstruct> {
    load_named_construct("nvidia/nemotron-3-diarization", device)
}

/// The Sortformer `model` names, through bunsen's factory and
/// [`weights_cache`].
#[cfg(feature = "checkpoints")]
pub fn load_named_construct(
    model: &str,
    device: &Device,
) -> std::sync::Arc<bunsen::kits::speech::diarization::sortformer::SortformerConstruct> {
    bunsen::kits::speech::diarization::sortformer::pretrained::default_sortformer_factory()
        .load_construct(
            model,
            &weights_cache(),
            device,
            bunsen::data::formats::LoadPolicy::min_precision(burn::tensor::FloatDType::F32),
        )
        .unwrap_or_else(|e| panic!("load {model}: {e}"))
}

#[cfg(test)]
mod tests {
    use bunsen::support::testing::int_tensor_to_vec;

    use super::*;

    /// The fixture is what the crate docs say it is, and covers the
    /// geometries the reference tests run; no model is needed.
    #[test]
    fn test_fixture_is_well_formed() {
        let fixture = onnx_reference();
        assert!(fixture.source.starts_with("altunenes/parakeet-rs@4d2a8bc7"));
        assert_eq!(fixture.nemotron.len(), 2);
        for step in &fixture.nemotron {
            let frames = step.output_frames();
            assert_eq!(step.preds_diar.shape, [1, frames, N_SPEAKERS]);
            assert_eq!(
                step.preds_hires.shape,
                [1, SUBSAMPLING * frames, N_SPEAKERS]
            );
            let te = step.mel_frames.div_ceil(SUBSAMPLING);
            assert_eq!(step.chunk_pre_encode_embs.shape, [1, te, D_ENC]);
            assert_eq!(step.chunk_pre_encode_lengths, [te as i64]);
            for record in [
                &step.preds_diar,
                &step.preds_hires,
                &step.chunk_pre_encode_embs,
            ] {
                assert_eq!(record.samples.len(), record.expected_samples());
            }
            // Probabilities.
            assert!(
                step.preds_hires
                    .samples
                    .iter()
                    .all(|p| (0.0..=1.0).contains(p))
            );
            assert!(step.preds_hires.samples.iter().any(|&p| p > 0.5));
        }
    }

    /// The v2.1 records cover the Nemotron geometries and a first step,
    /// with an empty cache and FIFO.
    #[test]
    fn test_v2_1_fixture_is_well_formed() {
        let fixture = onnx_reference();
        assert!(fixture.v2_1_source.starts_with("Scrybl/"));
        assert!(fixture.v2_1_source.contains("3be92087"));
        assert_eq!(fixture.v2_1.len(), 3);
        assert!(
            fixture
                .v2_1
                .iter()
                .any(|s| s.spkcache_frames == 0 && s.fifo_frames == 0)
        );
        for step in &fixture.v2_1 {
            assert_eq!(step.preds.shape, [1, step.output_frames(), V2_N_SPEAKERS]);
            let te = step.mel_frames.div_ceil(SUBSAMPLING);
            assert_eq!(step.chunk_pre_encode_embs.shape, [1, te, D_ENC]);
            assert_eq!(step.chunk_pre_encode_lengths, [te as i64]);
            for record in [&step.preds, &step.chunk_pre_encode_embs] {
                assert_eq!(record.samples.len(), record.expected_samples());
            }
            assert!(step.preds.samples.iter().all(|p| (0.0..=1.0).contains(p)));
        }
    }

    /// The AMI reference covers the presets the speech tests run, at the
    /// clip's 6000 frames of 10 ms.
    #[test]
    fn test_ami_reference_is_well_formed() {
        let fixture = ami_reference();
        assert!(fixture.source.contains("f667ed73"));
        assert_eq!(fixture.clip, "ami_en2002d_2132.wav");
        for name in ["low_latency", "offline"] {
            let preset = &fixture.presets[name];
            assert_eq!(preset.probs.shape, [1, 6000, N_SPEAKERS]);
            assert_eq!(preset.probs.samples.len(), preset.probs.expected_samples());
            assert!((0.0..1.0).contains(&preset.der.der));
        }
    }

    /// The v2 AMI reference covers both models at the presets the speech
    /// tests run, at the clip's 750 frames of 80 ms.
    #[test]
    fn test_ami_reference_v2_is_well_formed() {
        let fixture = ami_reference_v2();
        assert_eq!(fixture.clip, "ami_en2002d_2132.wav");
        for (model, revision) in [("v2", "84edd514"), ("v2_1", "cd03eee9")] {
            let runs = &fixture.models[model];
            assert!(runs.source.contains(revision), "{}", runs.source);
            for name in ["low_latency", "very_high_latency"] {
                let preset = &runs.presets[name];
                assert_eq!(preset.probs.shape, [1, 750, V2_N_SPEAKERS]);
                assert_eq!(preset.probs.samples.len(), preset.probs.expected_samples());
                assert!((0.0..1.0).contains(&preset.der.der));
            }
        }
    }

    /// The synthetic inputs have the shapes the fixture was made with.
    #[test]
    fn test_synthetic_inputs() {
        let device = bunsen::support::testing::cpu_device();
        assert_eq!(synthetic_chunk(16, &device).dims(), [1, 16, N_MELS]);
        assert_eq!(synthetic_embeddings(3, 1, &device).dims(), [1, 3, D_ENC]);
        let v: Vec<i64> = int_tensor_to_vec(&graph_length(7, &device));
        assert_eq!(v, [7]);
    }
}
