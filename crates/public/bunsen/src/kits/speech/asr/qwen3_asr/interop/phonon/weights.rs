//! Reading a `FermionResearch` Phonon-1 archive.
use alloc::collections::BTreeMap;
use std::path::Path;

use burn::{
    prelude::TensorData,
    store::{
        ModuleStore,
        SafetensorsStore,
        bridge,
        burn_pack::Tensor as PackTensor,
    },
};
use serde::Deserialize;

use crate::{
    data::formats::{
        fermion::{
            PhononArchive,
            decode_quint5,
        },
        mlx::dequantize_mlx_affine,
    },
    errors::{
        BunsenError,
        BunsenErrorCategory,
        BunsenResult,
        ForeignResultExt,
        ResultContext,
    },
    kits::{
        speech::asr::qwen3_asr::interop::transformers::Qwen3AsrFeatureExtractorMirror,
        support::tokens::ByteLevelVocabulary,
    },
};

/// The member of a Phonon-1 archive that describes its packing.
pub const PHONON_1_MANIFEST: &str = "packed_manifest.json";

/// The member of a Phonon-1 archive that holds its feature extractor's
/// settings: the original library's `WhisperFeatureExtractor`'s.
pub const PREPROCESSOR_CONFIG: &str = "preprocessor_config.json";

/// A decoder linear's shape, from the manifest's `modules`.
#[derive(Debug, Deserialize)]
struct ModuleShapeMirror {
    name: String,
    in_features: usize,
}

/// An MLX affine-quantized tensor's packing.
#[derive(Debug, Deserialize)]
struct AffinePackingMirror {
    name: String,
    bits: u32,
    group_size: usize,
    mode: String,
    /// A linear's input width.
    #[serde(default)]
    in_features: Option<usize>,
    /// An embedding's width.
    #[serde(default)]
    dims: Option<usize>,
}

#[derive(Debug, Default, Deserialize)]
struct HybridQuantizationMirror {
    #[serde(default)]
    audio_linears: Vec<AffinePackingMirror>,
    #[serde(default)]
    embedding: Option<AffinePackingMirror>,
}

#[derive(Debug, Deserialize)]
struct ShardMirror {
    name: String,
}

/// `packed_manifest.json`: how a Phonon-1 checkpoint is packed.
#[derive(Debug, Deserialize)]
struct Phonon1ManifestMirror {
    modules: Vec<ModuleShapeMirror>,
    #[serde(default)]
    hybrid_quantization: Option<HybridQuantizationMirror>,
    shards: Vec<ShardMirror>,
}

impl Phonon1ManifestMirror {
    fn parse(json: &[u8]) -> BunsenResult<Self> {
        serde_json::from_slice(json).or_category_with(BunsenErrorCategory::Malformed, || {
            format!("a Phonon-1 `{PHONON_1_MANIFEST}`")
        })
    }

    /// The affine packing of every MLX-quantized tensor, by module name.
    fn affine(&self) -> BTreeMap<&str, &AffinePackingMirror> {
        let Some(hq) = &self.hybrid_quantization else {
            return BTreeMap::new();
        };
        hq.audio_linears
            .iter()
            .chain(hq.embedding.as_ref())
            .map(|p| (p.name.as_str(), p))
            .collect()
    }

    /// Every decoder linear's input width, by module name.
    fn in_features(&self) -> BTreeMap<&str, usize> {
        self.modules
            .iter()
            .map(|m| (m.name.as_str(), m.in_features))
            .collect()
    }
}

/// A Phonon-1 archive's contents, as [`read_phonon1_archive`] reads them.
#[derive(Debug)]
pub struct Phonon1Archive {
    /// The weights, dense, named as `transformers`'
    /// `Qwen3ASRForConditionalGeneration` state dict.
    pub tensors: Vec<PackTensor>,

    /// The vocabulary: `vocab.json` and `tokenizer_config.json`'s added
    /// tokens.
    pub vocab: ByteLevelVocabulary,

    /// The feature extractor's settings, its `preprocessor_config.json`, when
    /// it carries one.
    pub feature_extractor: Option<Qwen3AsrFeatureExtractorMirror>,
}

/// Reads a Phonon-1 archive (`phonon-*.bps.tar.zst`): its weights, expanded
/// to dense tensors named as `transformers`' `Qwen3ASRForConditionalGeneration`
/// state dict, its vocabulary, and its feature extractor's settings.
///
/// `FermionResearch`'s Phonon-1 builds of `Qwen3-ASR-0.6B` pack their
/// checkpoint three ways, as `packed_manifest.json` describes:
///
/// - the text decoder's linears in the five-symbol quint5 code
///   ([`decode_quint5`]), their input widths from the manifest's `modules`;
/// - the audio tower's linears and the token embedding (tied to the output
///   head) either MLX affine-quantized ([`dequantize_mlx_affine`]; the bits and
///   group size per tensor from the manifest's `hybrid_quantization`) or
///   `bf16`;
/// - every other tensor `bf16`, the stem's convolution kernels in MLX's `[out,
///   h, w, in]` layout, which this transposes to `[out, in, h, w]`.
///
/// Every value is the stored model's, exactly: quint5 levels and affine codes
/// expand without approximation.
///
/// # Errors
/// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed) when
/// the archive cannot be read, a member is missing, or a tensor does not fit
/// its packing; the error carries `path`.
pub fn read_phonon1_archive(path: &Path) -> BunsenResult<Phonon1Archive> {
    let read = || -> BunsenResult<Phonon1Archive> {
        let mut archive = PhononArchive::read(path)?;
        let manifest = Phonon1ManifestMirror::parse(archive.try_bytes(PHONON_1_MANIFEST)?)?;
        let text = |archive: &PhononArchive, name: &str| -> BunsenResult<String> {
            String::from_utf8(archive.try_bytes(name)?.to_vec())
                .or_category_with(BunsenErrorCategory::Malformed, || {
                    format!("`{name}` is not UTF-8")
                })
        };
        let vocab = ByteLevelVocabulary::from_vocab_json(
            &text(&archive, "vocab.json")?,
            Some(&text(&archive, "tokenizer_config.json")?),
        )?;
        let feature_extractor = match archive.get(PREPROCESSOR_CONFIG) {
            Some(_) => Some(
                serde_json::from_str(&text(&archive, PREPROCESSOR_CONFIG)?)
                    .or_category_with(BunsenErrorCategory::Malformed, || {
                        format!("`{PREPROCESSOR_CONFIG}`")
                    })?,
            ),
            None => None,
        };

        let mut stored = Vec::new();
        for shard in &manifest.shards {
            let bytes = archive.take(&shard.name).ok_or_else(|| {
                BunsenError::malformed(format!("a Phonon-1 archive without `{}`", shard.name))
            })?;
            let tensors = SafetensorsStore::from_bytes(Some(bytes))
                .get_all_tensors()
                .or_category(BunsenErrorCategory::Malformed, "the store refused a shard")
                .with_context(|| shard.name.clone())?
                .values()
                .cloned()
                .map(burn::store::StoreTensor::into_pack)
                .collect::<Vec<_>>();
            stored.extend(tensors);
        }
        Ok(Phonon1Archive {
            tensors: expand_phonon1(&manifest, stored)?,
            vocab,
            feature_extractor,
        })
    };
    read().map_err(|e| e.context(path.display()))
}

/// The dense, `transformers`-named tensors of a Phonon-1 checkpoint's stored
/// tensors.
fn expand_phonon1(
    manifest: &Phonon1ManifestMirror,
    stored: Vec<PackTensor>,
) -> BunsenResult<Vec<PackTensor>> {
    let affine = manifest.affine();
    let in_features = manifest.in_features();
    let mut by_name: BTreeMap<String, PackTensor> =
        stored.into_iter().map(|t| (t.name.clone(), t)).collect();
    let mut out = Vec::new();
    for (module, packing) in &affine {
        if packing.mode != "affine" {
            return Err(BunsenError::malformed(format!(
                "`{module}` is packed `{}`, not affine",
                packing.mode
            )));
        }
        let words = take(&mut by_name, format!("{module}.weight"))?;
        let scales = f32_values(take(&mut by_name, format!("{module}.scales"))?)?;
        let biases = f32_values(take(&mut by_name, format!("{module}.biases"))?)?;
        let [rows, packed] = dims2(&words)?;
        let cols = packed * 32 / packing.bits as usize;
        if let Some(width) = packing.in_features.or(packing.dims)
            && width != cols
        {
            return Err(BunsenError::malformed(format!(
                "`{module}` packs {cols} columns, not the manifest's {width}"
            )));
        }
        let words = bridge::into_data(words)
            .map_err(pack_error)?
            .try_into_vec::<u32>()
            .or_category_with(BunsenErrorCategory::Malformed, || {
                format!("`{module}`'s codes")
            })?;
        let values = dequantize_mlx_affine(
            &words,
            &scales,
            &biases,
            rows,
            cols,
            packing.bits,
            packing.group_size,
        )
        .map_err(|e| e.context(module.to_string()))?;
        out.push(dense(
            transformers_name(&format!("{module}.weight")),
            values,
            vec![rows, cols],
        ));
    }

    let quint5: Vec<String> = by_name
        .keys()
        .filter_map(|n| n.strip_suffix(".quint5_q"))
        .map(String::from)
        .collect();
    for module in quint5 {
        let cols = *in_features.get(module.as_str()).ok_or_else(|| {
            BunsenError::malformed(format!("no input width for `{module}` in the manifest"))
        })?;
        let packed = take(&mut by_name, format!("{module}.quint5_q"))?;
        let alpha = f32_values(take(&mut by_name, format!("{module}.base_alpha"))?)?;
        let residual = f32_values(take(&mut by_name, format!("{module}.residual_scale"))?)?;
        let [rows, _] = dims2(&packed)?;
        let packed = bridge::into_data(packed)
            .map_err(pack_error)?
            .try_into_vec::<u8>()
            .or_category_with(BunsenErrorCategory::Malformed, || {
                format!("`{module}`'s codes")
            })?;
        let values = decode_quint5(&packed, rows, cols, &alpha, &residual)
            .map_err(|e| e.context(module.clone()))?;
        out.push(dense(
            transformers_name(&format!("{module}.weight")),
            values,
            vec![rows, cols],
        ));
    }

    for (name, tensor) in by_name {
        let is_conv = name.starts_with("audio_tower.conv2d") && name.ends_with(".weight");
        let data = bridge::into_data(tensor).map_err(pack_error)?;
        let data = if is_conv {
            // MLX's `[out, h, w, in]` to PyTorch's `[out, in, h, w]`.
            let shape = data.shape().to_vec();
            let [o, h, w, c] = shape[..] else {
                return Err(BunsenError::malformed(format!(
                    "`{name}` has shape {shape:?}, not [out, h, w, in]"
                )));
            };
            let src = data
                .try_into_vec_as::<f32>()
                .or_category_with(BunsenErrorCategory::Malformed, || format!("`{name}`"))?;
            let mut dst = vec![0.0f32; src.len()];
            for oi in 0..o {
                for hi in 0..h {
                    for wi in 0..w {
                        for ci in 0..c {
                            dst[((oi * c + ci) * h + hi) * w + wi] =
                                src[((oi * h + hi) * w + wi) * c + ci];
                        }
                    }
                }
            }
            TensorData::new(dst, [o, c, h, w])
        } else {
            data
        };
        out.push(bridge::from_data(data, transformers_name(&name), None));
    }
    Ok(out)
}

/// Removes a stored tensor by name.
fn take(
    by_name: &mut BTreeMap<String, PackTensor>,
    name: String,
) -> BunsenResult<PackTensor> {
    by_name
        .remove(&name)
        .ok_or_else(|| BunsenError::malformed(format!("a Phonon-1 checkpoint without `{name}`")))
}

/// A Phonon-1 tensor's `transformers` name: the audio tower and text model
/// under `model.`, the tower's `proj1` / `proj2` as the projector.
fn transformers_name(name: &str) -> String {
    if let Some(rest) = name.strip_prefix("audio_tower.proj1.") {
        format!("model.multi_modal_projector.linear_1.{rest}")
    } else if let Some(rest) = name.strip_prefix("audio_tower.proj2.") {
        format!("model.multi_modal_projector.linear_2.{rest}")
    } else if let Some(rest) = name.strip_prefix("model.") {
        format!("model.language_model.{rest}")
    } else {
        format!("model.{name}")
    }
}

fn dense(
    name: String,
    values: Vec<f32>,
    shape: Vec<usize>,
) -> PackTensor {
    bridge::from_data(TensorData::new(values, shape), name, None)
}

fn dims2(t: &PackTensor) -> BunsenResult<[usize; 2]> {
    match t.shape[..] {
        [a, b] => Ok([a, b]),
        _ => Err(BunsenError::malformed(format!(
            "`{}` has shape {:?}, not a matrix",
            t.name, t.shape
        ))),
    }
}

fn f32_values(t: PackTensor) -> BunsenResult<Vec<f32>> {
    let name = t.name.clone();
    bridge::into_data(t)
        .map_err(pack_error)?
        .try_into_vec_as::<f32>()
        .or_category_with(BunsenErrorCategory::Malformed, || format!("`{name}`"))
}

fn pack_error(e: impl core::error::Error + Send + Sync + 'static) -> BunsenError {
    BunsenError::malformed("a tensor the store cannot read").with_cause(e)
}

#[cfg(test)]
mod tests {
    use burn::tensor::{
        DType,
        bf16,
    };

    use super::*;

    fn bf16_tensor(
        name: &str,
        values: &[f32],
        shape: Vec<usize>,
    ) -> PackTensor {
        bridge::from_data(
            TensorData::new(values.to_vec(), shape).convert::<bf16>(),
            name.to_string(),
            None,
        )
    }

    fn manifest() -> Phonon1ManifestMirror {
        Phonon1ManifestMirror::parse(
            br#"{
                "modules": [{"name": "model.layers.0.mlp.up_proj", "in_features": 3,
                             "out_features": 2}],
                "hybrid_quantization": {"audio_linears": [
                    {"name": "audio_tower.proj1", "bits": 4, "group_size": 4,
                     "mode": "affine"}]},
                "shards": [{"name": "model-00001.safetensors"}]
            }"#,
        )
        .unwrap()
    }

    /// Every packing expands to the dense tensor its decoder gives, under its
    /// `transformers` name, and a stem kernel is transposed to `[out, in, h,
    /// w]`.
    #[test]
    fn test_expand() {
        // One row of eight 4-bit codes, 0..8, in one little-endian word.
        let word: u32 = (0..8u32).map(|q| q << (4 * q)).sum();
        let quint5_row = [0u8, 0, 0];
        let stored = vec![
            bridge::from_data(
                TensorData::new(vec![word], [1, 1]),
                "audio_tower.proj1.weight".into(),
                None,
            ),
            bf16_tensor("audio_tower.proj1.scales", &[0.5, 2.0], vec![1, 2]),
            bf16_tensor("audio_tower.proj1.biases", &[-1.0, 1.0], vec![1, 2]),
            bf16_tensor("audio_tower.proj1.bias", &[3.0], vec![1]),
            bridge::from_data(
                TensorData::new([quint5_row, quint5_row].concat(), [2, 3]),
                "model.layers.0.mlp.up_proj.quint5_q".into(),
                None,
            ),
            bf16_tensor(
                "model.layers.0.mlp.up_proj.base_alpha",
                &[1.0, 2.0],
                vec![2],
            ),
            bf16_tensor(
                "model.layers.0.mlp.up_proj.residual_scale",
                &[0.25],
                vec![1],
            ),
            bf16_tensor(
                "audio_tower.conv2d1.weight",
                &(0..12).map(|v| v as f32).collect::<Vec<_>>(),
                vec![1, 2, 3, 2],
            ),
            bf16_tensor("model.norm.weight", &[1.0, 1.0], vec![2]),
        ];
        let out: BTreeMap<String, PackTensor> = expand_phonon1(&manifest(), stored)
            .unwrap()
            .into_iter()
            .map(|t| (t.name.clone(), t))
            .collect();
        let values = |name: &str| -> (Vec<usize>, Vec<f32>) {
            let data = bridge::to_data(&out[name]).unwrap();
            (
                data.shape().to_vec(),
                data.try_into_vec_as::<f32>().unwrap(),
            )
        };

        assert_eq!(
            values("model.multi_modal_projector.linear_1.weight"),
            (
                vec![1, 8],
                vec![-1.0, -0.5, 0.0, 0.5, 9.0, 11.0, 13.0, 15.0]
            )
        );
        assert_eq!(
            values("model.multi_modal_projector.linear_1.bias"),
            (vec![1], vec![3.0])
        );
        // Symbol 0 everywhere: `-alpha - residual`.
        assert_eq!(
            values("model.language_model.layers.0.mlp.up_proj.weight"),
            (vec![2, 3], vec![-1.25, -1.25, -1.25, -2.25, -2.25, -2.25])
        );
        // `[1, h=2, w=3, in=2]` to `[1, in, h, w]`.
        assert_eq!(
            values("model.audio_tower.conv2d1.weight"),
            (
                vec![1, 2, 2, 3],
                vec![0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 1.0, 3.0, 5.0, 7.0, 9.0, 11.0]
            )
        );
        assert_eq!(out["model.language_model.norm.weight"].dtype, DType::BF16);
        assert_eq!(out.len(), 5);
    }

    /// A packed tensor without its companions is refused, by name.
    #[test]
    fn test_missing_companion() {
        let stored = vec![bridge::from_data(
            TensorData::new(vec![0u32], [1, 1]),
            "audio_tower.proj1.weight".into(),
            None,
        )];
        let err = expand_phonon1(&manifest(), stored).unwrap_err();
        assert!(
            err.to_string().contains("audio_tower.proj1.scales"),
            "{err}"
        );
    }
}

/// The model of `loaded`'s Phonon-1 archive (its `checkpoint`), built from
/// `config` (the catalog row's geometry), the vocabulary the archive carries,
/// and the front end its `preprocessor_config.json` describes, when it carries
/// one; the weights in the stored dtype where `policy` and the device allow
/// it, never f16.
///
/// # Errors
/// As [`read_phonon1_archive`], as the `transformers` loader, and as
/// [`Qwen3AsrFeatureExtractorMirror`]'s conversion and model check.
#[cfg(feature = "cache")]
pub fn load_qwen3_asr(
    loaded: &crate::data::resources::LoadedResourceSet,
    config: &crate::kits::speech::asr::qwen3_asr::Qwen3AsrConfig,
    device: &burn::tensor::Device,
    policy: crate::data::formats::LoadPolicy,
) -> BunsenResult<(
    crate::kits::speech::asr::qwen3_asr::Qwen3Asr,
    ByteLevelVocabulary,
    Option<crate::kits::speech::asr::qwen3_asr::blocks::Qwen3AsrFrontEndConfig>,
)> {
    use crate::kits::speech::asr::qwen3_asr::{
        interop::transformers::build_qwen3_asr,
        pretrained::CHECKPOINT,
    };
    let path = loaded.try_path(CHECKPOINT)?;
    let archive = read_phonon1_archive(path)?;
    let front_end = match &archive.feature_extractor {
        Some(extractor) => Some(
            extractor
                .check_model(config)
                .and_then(|()| extractor.front_end_config())
                .map_err(|e| e.context(path.display()))?,
        ),
        None => None,
    };
    Ok((
        build_qwen3_asr(archive.tensors, config, device, policy)?,
        archive.vocab,
        front_end,
    ))
}
