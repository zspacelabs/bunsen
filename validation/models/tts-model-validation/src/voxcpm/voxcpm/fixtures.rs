//! The committed fixtures: caramel.py's outputs on Caramel-2's release and
//! on each fine-tune's (`{leaf}.reference.safetensors`, by the leaf of the
//! row's name), as `validation/tools/gen_caramel2_fixtures.py` writes them
//! (`--row`), and the `voxcpm`
//! package's torch modules' on the same inputs, as
//! `validation/tools/gen_voxcpm_torch_fixtures.py` writes them (each
//! generator's docstring is its files' full description).
//!
//! Each is a safetensors file: its tensors by name (`F32`, `BF16` where the
//! bf16 run's values are bfloat16's, `F64` sums, `I32` ids and indices), and
//! its header's `__metadata__`, a map of strings, holding the pins and, where
//! a value is structured, JSON.

use std::{
    collections::BTreeMap,
    fs,
    path::{
        Path,
        PathBuf,
    },
};

use bunsen::data::formats::SafetensorsCheckpoint;
use burn::{
    prelude::TensorData,
    store::bridge,
};
use serde::Deserialize;

/// The prompt cases' ids, from caramel.py's tokenizer.
pub const PROMPTS: &str = "caramel-2.prompts.safetensors";

/// caramel.py's float32 run (behind its f32 shim) on the row `row`'s
/// release: both takes and the components (`{leaf}.reference.safetensors`,
/// the leaf of the row's name).
pub fn reference(row: &str) -> String {
    row_fixture(row, "reference")
}

/// The same in bfloat16, as the release runs
/// (`{leaf}.reference_bf16.safetensors`).
pub fn reference_bf16(row: &str) -> String {
    row_fixture(row, "reference_bf16")
}

/// The row `row`'s fixture `kind`: `{leaf}.{kind}.safetensors`, the leaf
/// the generator's `--row` names.
fn row_fixture(
    row: &str,
    kind: &str,
) -> String {
    let leaf = row.rsplit('/').next().unwrap_or(row);
    format!("{leaf}.{kind}.safetensors")
}

/// The vocoder's audio from take A's float32 patches, whole and streamed.
pub const VOCODER: &str = "caramel-2.vocoder.safetensors";

/// The `voxcpm` package's torch modules (`OpenBMB/VoxCPM` @ 300e4260) on
/// Caramel-2's weights, in float32 on the CPU, run on Caramel-2's
/// [`reference`]'s inputs (copied in, under the same names): the prefill,
/// the local encoder, the velocity and `flat125` solves at 16 and 7 steps.
pub const TORCH: &str = "caramel-2.torch.safetensors";

/// The inputs [`TORCH`] copies from Caramel-2's [`reference`], bitwise.
pub const TORCH_INPUTS: [&str; 6] = [
    "local_encoder.input",
    "flow.mu",
    "flow.cond",
    "flow.noise",
    "velocity.j",
    "velocity.x",
];

/// The step counts of [`TORCH`]'s `flat125` solves, each under
/// `flat125_<steps>.`.
pub const TORCH_FLAT125_STEPS: [usize; 2] = [16, 7];

/// The takes each reference file holds, each under `<name>.`.
pub const TAKES: [&str; 2] = ["take_a", "take_b"];

/// The patches each take's reference holds.
pub const STEPS: usize = 8;

/// The prompt cases [`PROMPTS`] holds, each under `<case>.ids`.
pub const PROMPT_CASES: [&str; 9] = [
    "plain",
    "punctuation",
    "whitespace",
    "tone_release",
    "tone_free",
    "pauses",
    "tag_alone",
    "tone_pause",
    "undeclared",
];

/// The fixture directory: this crate's `testdata`.
pub fn testdata() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/voxcpm/voxcpm")
}

/// One fixture file, read whole.
pub struct FixtureFile {
    name: String,
    metadata: BTreeMap<String, String>,
    tensors: BTreeMap<String, TensorData>,
}

impl FixtureFile {
    /// The fixture `name` (one of [`PROMPTS`], a row's [`reference`] or
    /// [`reference_bf16`], [`VOCODER`], [`TORCH`]) in [`testdata`].
    ///
    /// # Panics
    /// When the file does not read.
    pub fn load(name: &str) -> Self {
        let path = testdata().join(name);
        let tensors = SafetensorsCheckpoint::single(&path)
            .tensors()
            .unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
            .iter()
            .map(|t| {
                let data =
                    bridge::to_data(t).unwrap_or_else(|e| panic!("{name}: read {}: {e:?}", t.name));
                (t.name.clone(), data)
            })
            .collect();
        Self {
            name: name.to_string(),
            metadata: read_metadata(&path),
            tensors,
        }
    }

    /// The tensors' names.
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// Whether the file holds the tensor `key`.
    pub fn has(
        &self,
        key: &str,
    ) -> bool {
        self.tensors.contains_key(key)
    }

    /// The tensor `key`.
    ///
    /// # Panics
    /// When the file has none.
    pub fn tensor(
        &self,
        key: &str,
    ) -> &TensorData {
        self.tensors
            .get(key)
            .unwrap_or_else(|| panic!("{}: no tensor {key}", self.name))
    }

    /// The tensor `key`'s shape.
    pub fn shape(
        &self,
        key: &str,
    ) -> Vec<usize> {
        self.tensor(key).shape().as_slice().to_vec()
    }

    /// The tensor `key`'s values, as integers.
    pub fn ints(
        &self,
        key: &str,
    ) -> Vec<i64> {
        self.tensor(key)
            .clone()
            .convert::<i64>()
            .try_into_vec::<i64>()
            .unwrap()
    }

    /// The tensor `key`'s values, as `f32` (exactly, from `F32` or `BF16`).
    pub fn floats(
        &self,
        key: &str,
    ) -> Vec<f32> {
        self.tensor(key)
            .clone()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .unwrap()
    }

    /// The tensor `key`'s values, as `f64`.
    pub fn doubles(
        &self,
        key: &str,
    ) -> Vec<f64> {
        self.tensor(key)
            .clone()
            .convert::<f64>()
            .try_into_vec::<f64>()
            .unwrap()
    }

    /// The metadata entry `key`.
    ///
    /// # Panics
    /// When the file has none.
    pub fn metadata(
        &self,
        key: &str,
    ) -> &str {
        self.metadata
            .get(key)
            .unwrap_or_else(|| panic!("{}: no metadata {key}", self.name))
    }

    /// The metadata entry `key`, parsed as JSON.
    ///
    /// # Panics
    /// When the file has none, or it does not parse as a `T`.
    pub fn metadata_json<T: for<'de> Deserialize<'de>>(
        &self,
        key: &str,
    ) -> T {
        serde_json::from_str(self.metadata(key))
            .unwrap_or_else(|e| panic!("{}: metadata {key}: {e}", self.name))
    }

    /// The take `name`'s facts (a reference file's).
    pub fn take(
        &self,
        name: &str,
    ) -> TakeFacts {
        let mut takes: BTreeMap<String, TakeFacts> = self.metadata_json("takes");
        takes
            .remove(name)
            .unwrap_or_else(|| panic!("{}: no take {name}", self.name))
    }

    /// The prompt case `case`'s facts ([`PROMPTS`]').
    pub fn prompt(
        &self,
        case: &str,
    ) -> PromptFacts {
        let mut prompts: BTreeMap<String, PromptFacts> = self.metadata_json("prompts");
        prompts
            .remove(case)
            .unwrap_or_else(|| panic!("{}: no prompt {case}", self.name))
    }
}

/// A take, as the generator ran it.
#[derive(Clone, Debug, Deserialize)]
pub struct TakeFacts {
    /// The text.
    pub text: String,

    /// The stock voice.
    pub voice: String,

    /// The release's tone name (`normal` for none).
    pub tone: String,

    /// The text the release tokenized: the tone's instruction, then the text.
    pub prompt_text: String,

    /// The flow steps a patch is solved in.
    pub steps: usize,

    /// The guidance weights' schedule.
    pub schedule: String,

    /// The noise's seed.
    pub seed: u64,

    /// The voice's prefix positions.
    pub voice_prefix_len: usize,

    /// The positions before the first patch: the voice's and the prompt's.
    pub prefix_len: usize,

    /// The take's cap: the rows of its noise.
    pub cap: usize,

    /// The release's cache positions.
    pub cache_len: usize,

    /// The flow's zero-init steps.
    pub zero: usize,

    /// The patches recorded.
    pub patches: usize,

    /// The smallest distance of a recorded level from a rounding boundary.
    pub min_level_to_boundary: f64,

    /// The smallest recorded stop margin, logit 1 against logit 0.
    pub min_stop_margin: f64,
}

/// A prompt case, as the generator tokenized it.
#[derive(Clone, Debug, Deserialize)]
pub struct PromptFacts {
    /// The text.
    pub text: String,

    /// The tone: a release name, free text, or none.
    pub tone: Option<String>,

    /// The text the release tokenized.
    pub prompt_text: String,
}

/// A safetensors file's `__metadata__`.
///
/// # Panics
/// When the header does not read.
fn read_metadata(path: &Path) -> BTreeMap<String, String> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: serde_json::Value = serde_json::from_slice(&bytes[8..8 + len])
        .unwrap_or_else(|e| panic!("{}: header: {e}", path.display()));
    header
        .get("__metadata__")
        .map(|m| serde_json::from_value(m.clone()).unwrap())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voxcpm::voxcpm::{
        MODEL,
        ROWS,
        row_voices,
    };

    const PINS: [&str; 6] = [
        "caramel_py_sha256",
        "caramel_commit",
        "mlx",
        "weights.model.safetensors",
        "weights.vocoder.safetensors",
        "weights.voices.safetensors",
    ];

    /// Every file reads, carries the same pins, and has the shapes the
    /// generator documents: each row's reference files their row's, each
    /// over its own weights, the vocoder Caramel-2's in every row; Caramel-2's
    /// prompt and vocoder files its reference's pins.
    #[test]
    fn test_fixtures_read() {
        let caramel = FixtureFile::load(&reference(MODEL));
        for row in ROWS {
            let reference = FixtureFile::load(&reference(row));
            let bf16 = FixtureFile::load(&reference_bf16(row));
            let leaf = row.rsplit('/').next().unwrap();
            for pin in PINS {
                assert_eq!(bf16.metadata(pin), reference.metadata(pin), "{row} {pin}");
            }
            for pin in &PINS[..3] {
                assert_eq!(
                    reference.metadata(pin),
                    caramel.metadata(pin),
                    "{row} {pin}"
                );
            }
            assert_eq!(
                reference.metadata("weights.vocoder.safetensors"),
                caramel.metadata("weights.vocoder.safetensors"),
                "{row}: Caramel-2's vocoder"
            );
            assert_eq!(reference.metadata("compute"), "f32-shim");
            assert_eq!(bf16.metadata("compute"), "bf16");

            for file in [&reference, &bf16] {
                assert_eq!(file.metadata("row"), leaf);
                assert_eq!(file.metadata("steps"), STEPS.to_string());
                for name in TAKES {
                    let facts = file.take(name);
                    assert!(row_voices(row).contains(&facts.voice.as_str()), "{row}");
                    let at = |k: &str| format!("{name}.{k}");
                    assert_eq!(facts.patches, STEPS);
                    assert!(facts.cap >= STEPS);
                    let ids = file.shape(&at("ids"))[0];
                    assert_eq!(facts.prefix_len, facts.voice_prefix_len + ids);
                    assert_eq!(file.shape(&at("noise")), [STEPS, 1, 4, 64]);
                    assert_eq!(file.shape(&at("steps.lm_h")), [STEPS + 1, 2048]);
                    assert_eq!(file.shape(&at("steps.res_h")), [STEPS + 1, 2048]);
                    assert_eq!(file.shape(&at("steps.mu")), [STEPS, 2, 1024]);
                    assert_eq!(file.shape(&at("steps.stop_logits")), [STEPS, 2]);
                    assert_eq!(file.shape(&at("steps.stop")), [STEPS]);
                    assert_eq!(file.shape(&at("steps.levels")), [STEPS, 512]);
                    assert_eq!(file.shape(&at("steps.patches")), [STEPS, 4, 64]);
                    for hidden in ["base_hidden", "residual_hidden"] {
                        let key = |k: &str| at(&format!("prefill.{hidden}.{k}"));
                        assert_eq!(file.ints(&key("shape")), [1, ids as i64, 2048]);
                        assert_eq!(file.shape(&key("sums")), [3]);
                    }
                }
                assert_eq!(file.shape("flow16.trajectory"), [15, 1, 4, 64]);
                assert_eq!(file.shape("flow7.trajectory"), [6, 1, 4, 64]);
                assert_eq!(file.shape("velocity.out"), [3, 2, 4, 64]);
                assert_eq!(file.shape("time_table.16"), [16, 1024]);
                assert_eq!(file.shape("local_encoder.output"), [1, 3, 1024]);
            }
        }

        let prompts = FixtureFile::load(PROMPTS);
        let vocoder = FixtureFile::load(VOCODER);
        for file in [&prompts, &vocoder] {
            for pin in PINS {
                assert_eq!(file.metadata(pin), caramel.metadata(pin), "{pin}");
            }
        }
        for case in PROMPT_CASES {
            let facts = prompts.prompt(case);
            assert!(!facts.prompt_text.is_empty(), "{case}");
            let ids = prompts.ints(&format!("{case}.ids"));
            assert_eq!(ids.first(), Some(&1), "{case}: the BOS");
            assert_eq!(ids.last(), Some(&101), "{case}: the audio start");
        }

        assert_eq!(vocoder.shape("latents"), [32, 64]);
        for part in ["audio", "stream"] {
            let stats = vocoder.doubles(&format!("{part}.stats"));
            assert_eq!(stats[0], (32 * 1920) as f64, "{part}: the samples");
            let starts = vocoder.ints(&format!("{part}.window_starts"));
            let windows = vocoder.shape(&format!("{part}.windows"));
            assert_eq!(windows[0], starts.len());
            for start in starts {
                assert!(start as f64 + windows[1] as f64 <= stats[0]);
            }
        }
        let chunks = vocoder.ints("stream.chunks");
        assert_eq!(chunks.iter().sum::<i64>(), 32 * 1920);
    }

    /// The torch fixture is over the same weights as the reference, ran on
    /// its inputs bitwise, and has the shapes its generator documents.
    #[test]
    fn test_torch_fixture_read() {
        let reference = FixtureFile::load(&reference(MODEL));
        let torch = FixtureFile::load(TORCH);
        for pin in &PINS[3..] {
            assert_eq!(torch.metadata(pin), reference.metadata(pin), "{pin}");
        }
        assert_eq!(torch.metadata("compute"), "f32");
        assert_eq!(torch.metadata("device"), "cpu");
        assert_eq!(torch.metadata("inputs_from"), super::reference(MODEL));
        assert_eq!(torch.metadata("takes"), reference.metadata("takes"));
        for key in TORCH_INPUTS {
            assert_eq!(torch.shape(key), reference.shape(key), "{key}");
            assert_eq!(torch.tensor(key), reference.tensor(key), "{key}");
        }
        for name in TAKES {
            let at = |k: &str| format!("{name}.{k}");
            assert_eq!(torch.ints(&at("ids")), reference.ints(&at("ids")), "{name}");
            for hidden in ["base_hidden", "residual_hidden"] {
                let key = |k: &str| at(&format!("prefill.{hidden}.{k}"));
                assert_eq!(torch.ints(&key("shape")), reference.ints(&key("shape")));
                assert_eq!(torch.ints(&key("stride")), reference.ints(&key("stride")));
                assert_eq!(torch.shape(&key("sums")), [3]);
            }
            assert_eq!(torch.shape(&at("steps.lm_h")), [1, 2048]);
            assert_eq!(torch.shape(&at("steps.res_h")), [1, 2048]);
        }
        assert_eq!(torch.shape("local_encoder.output"), [1, 3, 1024]);
        assert_eq!(torch.shape("velocity.t"), [3]);
        assert_eq!(torch.shape("velocity.out"), [3, 2, 4, 64]);
        for steps in TORCH_FLAT125_STEPS {
            let evaluated = steps - 1;
            assert_eq!(
                torch.shape(&format!("flat125_{steps}.trajectory")),
                [evaluated, 1, 4, 64]
            );
            assert_eq!(torch.shape(&format!("flat125_{steps}.t")), [evaluated]);
        }
    }
}
