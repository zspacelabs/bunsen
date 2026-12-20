//! Loading a `burn-onnx`-keyed burnpack.
use std::path::Path;

use burn::{
    store::{
        BurnpackStore,
        KeyRemapper,
        ModuleSnapshot,
        burn_pack::Error as BurnpackError,
    },
    tensor::Device,
};

use crate::{
    blocks::maps::MapSeq1d,
    burner::module::ModuleInit,
    errors::{
        BunsenError,
        BunsenErrorCategory,
        BunsenResult,
        ResultContext,
        WithOkOrPanic,
        sys_at,
    },
    kits::speech::vad::silero_vad::{
        SileroVad,
        SileroVadCollection,
        SileroVadSignalConfig,
    },
};

/// A branch's `burn-onnx` node names onto a [`SileroVad`]'s module paths as
/// its burnpack names them (enum variants included), from the node index of
/// its STFT conv (`conv1d{c}`) and of its first LSTM linear (`linear{l}`).
fn burn_onnx_paths(
    c: usize,
    l: usize,
) -> Vec<(String, String)> {
    let mut paths = vec![(format!("conv1d{c}"), "stft".to_string())];
    paths.extend((0..4).map(|i| {
        (
            format!("conv1d{}", c + 1 + i),
            MapSeq1d::step_conv_store_path("encoder", i),
        )
    }));
    paths.extend([
        (format!("linear{l}"), "lstm.hidden".to_string()),
        (format!("linear{}", l + 1), "lstm.features".to_string()),
        (format!("conv1d{}", c + 5), "decoder".to_string()),
    ]);
    paths
}

/// The 16 kHz branch's node names and module paths.
fn burn_onnx_16khz_paths() -> Vec<(String, String)> {
    burn_onnx_paths(37, 13)
}

/// The 8 kHz branch's node names and module paths.
fn burn_onnx_8khz_paths() -> Vec<(String, String)> {
    burn_onnx_paths(43, 15)
}

/// The 16 kHz branch's `burn-onnx` node names onto a [`SileroVad`]'s module
/// paths.
pub fn burn_onnx_16khz_remapper() -> KeyRemapper {
    KeyRemapper::from_patterns(burn_onnx_16khz_paths()).ok_or_panic()
}

/// The 8 kHz branch's `burn-onnx` node names onto a [`SileroVad`]'s module
/// paths.
pub fn burn_onnx_8khz_remapper() -> KeyRemapper {
    KeyRemapper::from_patterns(burn_onnx_8khz_paths()).ok_or_panic()
}

/// `cfg`'s model, loaded from a burnpack store under `remapper`.
///
/// # Errors
/// - as `cfg`'s [`try_init`](ModuleInit::try_init);
/// - [`Malformed`](crate::errors::BunsenErrorCategory::Malformed), with the
///   [`BurnpackError`] as its cause, when the store is not a burnpack or lacks
///   a tensor the model needs;
///   [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for a
///   burnpack version this build does not read;
///   [`Sys`](crate::errors::BunsenErrorCategory::Sys) when reading it fails.
pub fn load_silero_vad_from_burnpack<C>(
    store: BurnpackStore,
    cfg: C,
    remapper: KeyRemapper,
    device: &Device,
) -> BunsenResult<SileroVad>
where
    C: ModuleInit<SileroVad>,
{
    let mut store = store.remap(remapper);
    let mut module = cfg.try_init(device)?;
    module.load_from(&mut store).map_err(burnpack_load_error)?;
    Ok(module)
}

/// [`load_silero_vad_from_burnpack`] of the file at `path`, under a frame
/// naming it.
fn load_silero_vad_from_burnpack_path<C>(
    path: &Path,
    cfg: C,
    remapper: KeyRemapper,
    device: &Device,
) -> BunsenResult<SileroVad>
where
    C: ModuleInit<SileroVad>,
{
    std::fs::metadata(path).map_err(sys_at("open", path))?;
    load_silero_vad_from_burnpack(BurnpackStore::from_file(path), cfg, remapper, device)
        .with_context(|| format!("loading {}", path.display()))
}

/// Sorts a [`BurnpackError`] from loading a module by what it means.
fn burnpack_load_error(error: BurnpackError) -> BunsenError {
    let kind = match &error {
        BurnpackError::IoError(_) => BunsenErrorCategory::Sys,
        BurnpackError::InvalidVersion => BunsenErrorCategory::Unsupported,
        _ => BunsenErrorCategory::Malformed,
    };
    BunsenError::from_cause(kind, error)
}

/// The 16 kHz model of a burnpack's bytes.
///
/// # Errors
/// As [`load_silero_vad_from_burnpack`].
pub fn load_silero_vad_16khz_from_burnpack_bytes(
    bytes: burn::tensor::Bytes,
    device: &Device,
) -> BunsenResult<SileroVad> {
    load_silero_vad_from_burnpack(
        BurnpackStore::from_bytes(Some(bytes)),
        SileroVadSignalConfig::standard_16khz(),
        burn_onnx_16khz_remapper(),
        device,
    )
}

/// The 16 kHz model of the burnpack at `path`.
///
/// # Errors
/// [`Absent`](crate::errors::BunsenErrorCategory::Absent) when `path` is
/// missing or forbidden; otherwise as [`load_silero_vad_from_burnpack`],
/// under a frame naming the file.
pub fn load_silero_vad_16khz_from_burnpack_path(
    path: impl AsRef<Path>,
    device: &Device,
) -> BunsenResult<SileroVad> {
    load_silero_vad_from_burnpack_path(
        path.as_ref(),
        SileroVadSignalConfig::standard_16khz(),
        burn_onnx_16khz_remapper(),
        device,
    )
}

/// The 8 kHz model of a burnpack's bytes.
///
/// # Errors
/// As [`load_silero_vad_from_burnpack`].
pub fn load_silero_vad_8khz_from_burnpack_bytes(
    bytes: burn::tensor::Bytes,
    device: &Device,
) -> BunsenResult<SileroVad> {
    load_silero_vad_from_burnpack(
        BurnpackStore::from_bytes(Some(bytes)),
        SileroVadSignalConfig::standard_8khz(),
        burn_onnx_8khz_remapper(),
        device,
    )
}

/// The 8 kHz model of the burnpack at `path`.
///
/// # Errors
/// [`Absent`](crate::errors::BunsenErrorCategory::Absent) when `path` is
/// missing or forbidden; otherwise as [`load_silero_vad_from_burnpack`],
/// under a frame naming the file.
pub fn load_silero_vad_8khz_from_burnpack_path(
    path: impl AsRef<Path>,
    device: &Device,
) -> BunsenResult<SileroVad> {
    load_silero_vad_from_burnpack_path(
        path.as_ref(),
        SileroVadSignalConfig::standard_8khz(),
        burn_onnx_8khz_remapper(),
        device,
    )
}

/// Both branches, 16 kHz and 8 kHz, of a burnpack's bytes.
///
/// # Errors
/// As [`load_silero_vad_from_burnpack`].
pub fn load_silero_vad_collection_from_burnpack_bytes(
    bytes: burn::tensor::Bytes,
    device: &Device,
) -> BunsenResult<SileroVadCollection> {
    Ok(SileroVadCollection::from_16khz_8khz(
        load_silero_vad_16khz_from_burnpack_bytes(bytes.clone(), device)?,
        load_silero_vad_8khz_from_burnpack_bytes(bytes, device)?,
    ))
}

/// Both branches, 16 kHz and 8 kHz, of the burnpack at `path`.
///
/// # Errors
/// As [`load_silero_vad_16khz_from_burnpack_path`].
pub fn load_silero_vad_collection_from_burnpack_path(
    path: impl AsRef<Path>,
    device: &Device,
) -> BunsenResult<SileroVadCollection> {
    let path = path.as_ref();
    Ok(SileroVadCollection::from_16khz_8khz(
        load_silero_vad_16khz_from_burnpack_path(path, device)?,
        load_silero_vad_8khz_from_burnpack_path(path, device)?,
    ))
}

#[cfg(test)]
mod tests {
    use serial_test::serial;

    use super::*;
    use crate::support::testing::cpu_device;

    /// Every remapped path is one of the model's own, as a burnpack store
    /// names them (enum variants included): a parameter of each branch's model
    /// starts with it.
    #[test]
    #[serial]
    fn test_remapped_paths_are_the_models() {
        let device = cpu_device();
        for (paths, config) in [
            (
                burn_onnx_16khz_paths(),
                SileroVadSignalConfig::standard_16khz(),
            ),
            (
                burn_onnx_8khz_paths(),
                SileroVadSignalConfig::standard_8khz(),
            ),
        ] {
            let model: SileroVad = config.init(&device);
            let names: Vec<String> = model
                .collect(None, None, false)
                .into_iter()
                .map(|t| t.name)
                .collect();
            for (node, path) in paths {
                assert!(
                    names.iter().any(|n| n.starts_with(&format!("{path}."))),
                    "{node} -> {path}: not among {names:?}"
                );
            }
        }
    }
}
