//! Toy-model fixtures.

use alloc::{
    collections::BTreeMap,
    format,
    string::{
        String,
        ToString,
    },
    vec::Vec,
};
use std::path::Path;

use burn::{
    prelude::*,
    store::{
        ModuleStore,
        SafetensorsStore,
        bridge,
        burn_pack::Tensor as PackTensor,
    },
    tensor::{
        DType,
        Tolerance,
    },
};

/// A toy model's fixture, read from a safetensors file: the reference's
/// inputs and outputs (the `io.*` tensors, by the name after `io.`) and the
/// model's weights (the rest, under their checkpoint names), read onto a
/// device.
///
/// `validation/tools/toy_fixture.py` writes them.
pub struct ToyFixture {
    io: BTreeMap<String, PackTensor>,
    weights: Vec<PackTensor>,
    device: Device,
}

impl ToyFixture {
    /// The fixture at `path`, its `io.*` tensors apart from its weights.
    ///
    /// # Panics
    /// When the file does not read.
    pub fn load(
        path: impl AsRef<Path>,
        device: &Device,
    ) -> Self {
        let (io, weights): (Vec<_>, Vec<_>) = Self::read(path.as_ref())
            .into_iter()
            .partition(|(name, _)| name.starts_with("io."));
        Self {
            io: io
                .into_iter()
                .map(|(name, t)| (name["io.".len()..].to_string(), t))
                .collect(),
            weights: weights.into_iter().map(|(_, t)| t).collect(),
            device: device.clone(),
        }
    }

    /// As [`load`](Self::load), for a fixture that stores its weights under
    /// `weights_prefix` (`"model."`): the prefix is stripped from each
    /// weight's name.
    ///
    /// # Panics
    /// When the file does not read, or holds a tensor under neither `io.` nor
    /// `weights_prefix`.
    pub fn load_prefixed(
        path: impl AsRef<Path>,
        weights_prefix: &str,
        device: &Device,
    ) -> Self {
        let mut fixture = Self::load(path, device);
        for tensor in &mut fixture.weights {
            let name = tensor.name.strip_prefix(weights_prefix).unwrap_or_else(|| {
                panic!(
                    "the toy fixture's {:?} is under neither \"io.\" nor {weights_prefix:?}",
                    tensor.name
                )
            });
            tensor.name = name.to_string();
        }
        fixture
    }

    /// Answers alone, at `path`: every tensor is an io tensor, under its own
    /// name (a fixture whose weights are a checkpoint of their own).
    ///
    /// # Panics
    /// When the file does not read.
    pub fn load_io(
        path: impl AsRef<Path>,
        device: &Device,
    ) -> Self {
        Self {
            io: Self::read(path.as_ref()).into_iter().collect(),
            weights: Vec::new(),
            device: device.clone(),
        }
    }

    fn read(path: &Path) -> BTreeMap<String, PackTensor> {
        SafetensorsStore::from_file(path)
            .get_all_tensors()
            .unwrap_or_else(|e| panic!("read the toy fixture {}: {e}", path.display()))
            .clone()
    }

    /// The device the io tensors are read onto.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The weights, for a loader; leaves none behind.
    pub fn take_weights(&mut self) -> Vec<PackTensor> {
        core::mem::take(&mut self.weights)
    }

    /// Whether the fixture has the io tensor `key`.
    pub fn has(
        &self,
        key: &str,
    ) -> bool {
        self.io.contains_key(key)
    }

    /// The io tensor `key`, on the fixture's device, in its default float.
    ///
    /// # Panics
    /// When there is no such tensor, or it is not of rank `D`.
    pub fn io<const D: usize>(
        &self,
        key: &str,
    ) -> Tensor<D> {
        let tensor = self
            .io
            .get(key)
            .unwrap_or_else(|| panic!("the toy fixture has no io tensor {key:?}"));
        Tensor::from_data(
            bridge::to_data(tensor).expect("read an io tensor"),
            &self.device,
        )
    }

    /// The io tensor `key`, on the fixture's device, in `dtype`: a float64
    /// io tensor read at its full precision for a float64 check.
    ///
    /// # Panics
    /// As [`io`](Self::io).
    pub fn io_as<const D: usize>(
        &self,
        key: &str,
        dtype: DType,
    ) -> Tensor<D> {
        let tensor = self
            .io
            .get(key)
            .unwrap_or_else(|| panic!("the toy fixture has no io tensor {key:?}"));
        Tensor::from_data(
            bridge::to_data(tensor).expect("read an io tensor"),
            (&self.device, dtype),
        )
    }

    /// The io tensor `key`, which a fixture stores as floats, as integers.
    ///
    /// # Panics
    /// As [`io`](Self::io).
    pub fn int<const D: usize>(
        &self,
        key: &str,
    ) -> Tensor<D, Int> {
        self.io::<D>(key).int()
    }

    /// `actual` is the io tensor `key`, as [`assert_io_close`]; a failure is
    /// labelled `"{what} {key}"`, or `key` alone when `what` is empty.
    ///
    /// # Panics
    /// When they differ, or as [`io`](Self::io).
    #[track_caller]
    pub fn assert_io<const D: usize>(
        &self,
        what: &str,
        key: &str,
        actual: Tensor<D>,
    ) {
        let label = match what {
            "" => key.to_string(),
            what => format!("{what} {key}"),
        };
        assert_io_close(&label, actual, self.io(key));
    }

    /// The `input_ids` io tensor, which a fixture stores as floats, as ids.
    pub fn ids(&self) -> Tensor<2, Int> {
        self.int("input_ids")
    }

    /// The io tensor `key`, which a fixture stores as floats, as `usize`s,
    /// row-major: lengths, ids, codes.
    ///
    /// # Panics
    /// As [`io`](Self::io), or when a value is negative.
    pub fn usizes(
        &self,
        key: &str,
    ) -> Vec<usize> {
        self.host(key)
            .into_iter()
            .map(|v| {
                assert!(v >= 0.0, "the io tensor {key:?} holds {v}, not a count");
                v as usize
            })
            .collect()
    }

    /// The rank-2 io tensor `key`, which a fixture stores as floats, as rows
    /// of `u32`s: a `[frames, groups]` code table.
    ///
    /// # Panics
    /// As [`io`](Self::io), or when a value is negative.
    pub fn rows_u32(
        &self,
        key: &str,
    ) -> Vec<Vec<u32>> {
        let [_, width] = self.io::<2>(key).dims();
        self.usizes(key)
            .chunks(width.max(1))
            .map(|row| row.iter().map(|&v| v as u32).collect())
            .collect()
    }

    /// A view of the io tensors under `prefix.`: a case of a fixture that
    /// holds several (`english.prompt_embeds`, `english.codes`).
    pub fn scope(
        &self,
        prefix: &str,
    ) -> ToyScope<'_> {
        ToyScope {
            fixture: self,
            prefix: prefix.to_string(),
        }
    }

    /// The io tensor `key`'s values on the host, as `f32`.
    fn host(
        &self,
        key: &str,
    ) -> Vec<f32> {
        let tensor = self
            .io
            .get(key)
            .unwrap_or_else(|| panic!("the toy fixture has no io tensor {key:?}"));
        bridge::to_data(tensor)
            .expect("read an io tensor")
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("the io tensor's values")
    }
}

/// The io tensors of a [`ToyFixture`] under one prefix
/// ([`ToyFixture::scope`]): `key` reads `{prefix}.{key}`.
pub struct ToyScope<'a> {
    fixture: &'a ToyFixture,
    prefix: String,
}

impl ToyScope<'_> {
    /// The full name of `key`: `{prefix}.{key}`.
    pub fn key(
        &self,
        key: &str,
    ) -> String {
        format!("{}.{key}", self.prefix)
    }

    /// Whether the fixture has `{prefix}.{key}`.
    pub fn has(
        &self,
        key: &str,
    ) -> bool {
        self.fixture.has(&self.key(key))
    }

    /// The io tensor `{prefix}.{key}`, as [`ToyFixture::io`].
    pub fn io<const D: usize>(
        &self,
        key: &str,
    ) -> Tensor<D> {
        self.fixture.io(&self.key(key))
    }

    /// The io tensor `{prefix}.{key}` as integers, as [`ToyFixture::int`].
    pub fn int<const D: usize>(
        &self,
        key: &str,
    ) -> Tensor<D, Int> {
        self.fixture.int(&self.key(key))
    }

    /// The io tensor `{prefix}.{key}` as rows, as [`ToyFixture::rows_u32`].
    pub fn rows_u32(
        &self,
        key: &str,
    ) -> Vec<Vec<u32>> {
        self.fixture.rows_u32(&self.key(key))
    }

    /// `actual` is the io tensor `{prefix}.{key}`, as
    /// [`ToyFixture::assert_io`]; a failure is labelled with the full name.
    ///
    /// # Panics
    /// When they differ.
    #[track_caller]
    pub fn assert_io<const D: usize>(
        &self,
        key: &str,
        actual: Tensor<D>,
    ) {
        self.fixture.assert_io("", &self.key(key), actual);
    }
}

/// `actual` is the fixture's `expected`: the same shape, and every value
/// within [`TOY`](super::TOY), relative `1e-3` and absolute `1e-4` (a float64
/// reference, stored as float32, against a run on a test device), burn's
/// default on CUDA.
///
/// # Panics
/// When they differ; the message names `what`.
#[track_caller]
pub fn assert_io_close<const D: usize>(
    what: &str,
    actual: Tensor<D>,
    expected: Tensor<D>,
) {
    assert_io_close_within(what, actual, expected, super::TOY);
}

/// [`assert_io_close`] within `tolerance`: for a toy whose reference is
/// computed partly in float32 (a `transformers` model that widens some steps
/// to float32 only). Prints the largest absolute difference, the measure a
/// tolerance is set from.
///
/// # Returns
/// The largest absolute difference.
///
/// # Panics
/// When they differ; the message names `what`.
#[track_caller]
pub fn assert_io_close_within<const D: usize>(
    what: &str,
    actual: Tensor<D>,
    expected: Tensor<D>,
    tolerance: impl super::DeviceTolerance,
) -> f32 {
    let device = actual.device();
    let named = tolerance.named();
    assert_eq!(actual.dims(), expected.dims(), "{what}: shape");
    let (actual, expected) = (actual.to_data_as::<f32>(), expected.to_data_as::<f32>());
    let gap = actual
        .iter::<f32>()
        .zip(expected.iter::<f32>())
        .map(|(a, e)| (a - e).abs())
        .fold(0.0, f32::max);
    eprintln!("{what}: off by at most {gap:.2e}");
    super::common_assertions::report(&device, &actual, &expected, named);
    actual.assert_approx_eq::<f32>(&expected, tolerance.on(&device));
    gap
}

#[cfg(test)]
mod tests {
    use std::fs;

    use safetensors::SafeTensors;
    use sha2::{
        Digest,
        Sha256,
    };

    use super::*;
    use crate::{
        data::formats::read_safetensors_header,
        support::testing::{
            cpu_device,
            testdata,
        },
    };

    /// The pins every `voxcpm/` safetensors file carries, the same in each.
    const VOXCPM_PINS: [&str; 15] = [
        "caramel_py_sha256",
        "caramel_commit",
        "mlx",
        "mlx-cpu",
        "tokenizers",
        "numpy",
        "scipy",
        "soundfile",
        "pyloudnorm",
        "python",
        "platform",
        "generator",
        "compute",
        "device",
        "seed",
    ];

    /// A safetensors file's `__metadata__`.
    fn safetensors_metadata(path: &Path) -> BTreeMap<String, String> {
        let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        let (_, metadata) = SafeTensors::read_metadata(&bytes).unwrap();
        metadata
            .metadata()
            .clone()
            .unwrap_or_default()
            .into_iter()
            .collect()
    }

    fn sha256_hex(path: &Path) -> String {
        Sha256::digest(fs::read(path).unwrap())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }

    /// `testdata/voxcpm/`, as `validation/tools/gen_voxcpm_toy_fixtures.py`
    /// writes it: the directory holds exactly the files `toy.io.safetensors`'
    /// manifest names, each with its digest; every safetensors file carries
    /// the generator's pins (`caramel.py`'s and the packages'); the config is
    /// the one the io file was made with; the release-layout files have the
    /// config's shapes and the release's dtypes; and the io tensors read
    /// through [`ToyFixture`] at the shapes the takes' facts give.
    #[test]
    fn test_voxcpm_toy_fixture_pins() {
        let dir = testdata!("voxcpm");
        let io_path = dir.join("toy.io.safetensors");
        let io_meta = safetensors_metadata(&io_path);
        assert_eq!(
            io_meta["caramel_py_sha256"],
            "d9950fcaf615df64dcf381fb87fc3a3ec9d662c6e0141121a87ee43009bae47b"
        );
        assert_eq!(
            io_meta["caramel_commit"],
            "f44268ee688ffb1d857c65905e0e35a5e5dd30f8"
        );
        assert_eq!(io_meta["mlx"], "0.32.5");
        assert_eq!(io_meta["compute"], "f32-shim");

        let manifest: BTreeMap<String, String> = serde_json::from_str(&io_meta["files"]).unwrap();
        let mut on_disk: Vec<String> = fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        on_disk.sort();
        let mut named: Vec<String> = manifest.keys().cloned().collect();
        named.push("toy.io.safetensors".to_string());
        named.sort();
        assert_eq!(on_disk, named);
        for (name, digest) in &manifest {
            let path = dir.join(name);
            assert_eq!(&sha256_hex(&path), digest, "{name}");
            if name.ends_with(".safetensors") {
                let meta = safetensors_metadata(&path);
                for pin in VOXCPM_PINS {
                    assert_eq!(meta.get(pin), io_meta.get(pin), "{name}: {pin}");
                }
            }
        }

        let config: serde_json::Value =
            serde_json::from_slice(&fs::read(dir.join("toy.config.json")).unwrap()).unwrap();
        assert_eq!(
            config,
            serde_json::from_str::<serde_json::Value>(&io_meta["config"]).unwrap()
        );
        let n = |v: &serde_json::Value| v.as_u64().unwrap() as usize;
        let backbone = &config["backbone"];
        let [hidden, head, kv] = [
            n(&backbone["hidden_size"]),
            n(&backbone["head_dim"]),
            n(&backbone["num_kv_heads"]),
        ];
        let [patch, feat] = [n(&config["patch_size"]), n(&config["feat_dim"])];

        let model = read_safetensors_header(&dir.join("toy.model.safetensors")).unwrap();
        assert!(model.values().all(|e| e.dtype == "BF16"));
        assert_eq!(
            model["base_lm.embed_tokens.weight"].shape,
            [n(&backbone["vocab_size"]), hidden]
        );
        assert_eq!(
            model["feat_encoder.special_token"].shape,
            [1, 1, 1, n(&config["encoder"]["hidden_size"])]
        );
        assert_eq!(
            model["feat_decoder.estimator.out_proj.weight"].shape,
            [feat, n(&config["flow"]["hidden_size"])]
        );
        let vocoder = read_safetensors_header(&dir.join("toy.vocoder.safetensors")).unwrap();
        assert!(vocoder.values().all(|e| e.dtype == "F32"));
        assert_eq!(vocoder["in0.w"].shape, [feat, 7, 1]);
        let voices = read_safetensors_header(&dir.join("toy.voices.safetensors")).unwrap();
        for voice in ["caramel-2-female", "caramel-2-male"] {
            let bk = &voices[&format!("{voice}.bk")];
            assert_eq!(bk.dtype, "BF16");
            assert_eq!(
                [bk.shape[0], bk.shape[1], bk.shape[2], bk.shape[4]],
                [n(&backbone["num_layers"]), 1, kv, head]
            );
            assert_eq!(voices[&format!("{voice}.vec")].shape, [feat]);
        }

        let device = cpu_device();
        let io = ToyFixture::load_io(&io_path, &device);
        for take in ["take_a", "take_b"] {
            let facts: serde_json::Value = serde_json::from_str(&io_meta[take]).unwrap();
            let patches = n(&facts["patches"]);
            let ids = io.usizes(&format!("{take}.ids"));
            assert_eq!(ids.first(), Some(&1), "{take}: BOS");
            assert_eq!(ids.last(), Some(&101), "{take}: audio_start");
            assert_eq!(
                io.io::<3>(&format!("{take}.steps.patches")).dims(),
                [patches, patch, feat]
            );
            assert_eq!(
                io.io::<2>(&format!("{take}.steps.lm_h")).dims(),
                [patches + 1, hidden]
            );
            assert_eq!(
                io.io::<4>(&format!("{take}.noise")).dims(),
                [n(&facts["cap"]), 1, patch, feat]
            );
            assert_eq!(
                facts["stopped"].as_bool().unwrap(),
                patches < n(&facts["cap"])
            );
        }

        let dac = ToyFixture::load(dir.join("dac.safetensors"), &device);
        let [_, channels, frames] = dac.io::<3>("latents").dims();
        assert_eq!(channels, feat);
        let hop: usize = config["vocoder_rates"]
            .as_array()
            .unwrap()
            .iter()
            .map(n)
            .product();
        assert_eq!(dac.io::<3>("audio").dims(), [1, 1, frames * hop]);
        let fsq = ToyFixture::load(dir.join("fsq.safetensors"), &device);
        assert_eq!(fsq.io::<2>("levels").dims()[1], n(&config["fsq_dim"]));
        for general in ["rope", "timestep", "flow"] {
            let fixture = ToyFixture::load_io(dir.join(format!("{general}.safetensors")), &device);
            assert!(!fixture.io.is_empty(), "{general}");
        }
    }

    /// The prefix is stripped from every weight, and the io tensors read
    /// as floats and as integers.
    #[test]
    fn test_load_prefixed() {
        let mut fixture = ToyFixture::load_prefixed(
            testdata!("parakeet/toy.safetensors"),
            "model.",
            &cpu_device(),
        );
        let weights = fixture.take_weights();
        assert!(!weights.is_empty());
        assert!(weights.iter().all(|w| !w.name.starts_with("model.")));
        assert!(fixture.take_weights().is_empty());
        let x = fixture.io::<3>("subsampling");
        fixture.assert_io("the toy", "subsampling", x.clone());
        fixture.assert_io("", "subsampling", x);
    }

    /// A weight under another prefix is refused, by name.
    #[test]
    #[should_panic(expected = "is under neither \"io.\" nor \"weights.\"")]
    fn test_load_prefixed_refuses_a_stray_tensor() {
        ToyFixture::load_prefixed(
            testdata!("parakeet/toy.safetensors"),
            "weights.",
            &cpu_device(),
        );
    }
}
