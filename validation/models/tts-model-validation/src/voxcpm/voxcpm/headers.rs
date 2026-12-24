//! The checkpoint's three files held to the model from their headers alone
//! (`header::`): each file's header read, its tensors held to the model, the
//! vocoder and the voices the row's `config.json` builds, on the CPU, their
//! parameters never allocated.

use bunsen::{
    burner::{
        descriptors::dtype_from_str,
        module::ModuleInit,
    },
    data::{
        formats::{
            header_tensors,
            read_checkpoint_headers,
        },
        resources::ResourceSet,
    },
    kits::speech::tts::voxcpm::{
        blocks::VoxCpmModel,
        interop::caramel::{
            CaramelConfigMirror,
            caramel_vocoder_config,
            check_caramel_model_tensors,
            check_caramel_vocoder_tensors,
            check_caramel_voices,
        },
        pretrained::{
            CHECKPOINT,
            CONFIG,
            VOCODER,
            VOICES,
            default_caramel_factory,
        },
    },
    support::testing::cpu_device,
};
use burn::store::burn_pack::Tensor as PackTensor;

use super::*;

/// The tensors of the file `key` of `map` (the row `row`'s), from its header
/// alone.
fn file_header(
    row: &str,
    map: &ResourceSet,
    key: &str,
) -> Vec<PackTensor> {
    let entries = read_checkpoint_headers(&weights_cache(), map, key)
        .unwrap_or_else(|e| panic!("{row} {key}: {e}"))
        .into_iter()
        .map(|(name, entry)| {
            let dtype = dtype_from_str(&entry.dtype)
                .unwrap_or_else(|e| panic!("{name}: a tensor of {}: {e}", entry.dtype));
            (name, dtype, entry.shape)
        });
    header_tensors(entries)
}

/// The row's files, from their headers: the model's every parameter loaded
/// by the checkpoint and every tensor of it used; the vocoder's, at the
/// width the vocoder file gives; the voices whole, every shape the model's,
/// the release's voices by name ([`row_voices`]).
fn check_row_header(row: &str) {
    let device = cpu_device();
    let map = default_caramel_factory()
        .resolve(row, &weights_cache())
        .unwrap_or_else(|e| panic!("{row}: {e}"))
        .model
        .to_resource_set();
    let config =
        ResourceSet::new(map.name.clone()).with_resource(map.try_get(CONFIG).unwrap().clone());
    let loaded = weights_cache()
        .load(&config)
        .unwrap_or_else(|e| panic!("{row}: {e}"));
    let mirror = CaramelConfigMirror::from_path(loaded.try_path(CONFIG).unwrap()).unwrap();
    let config = mirror.model_config().unwrap();

    let model: VoxCpmModel = config.init(&device);
    let checked = check_caramel_model_tensors(&model, file_header(row, &map, CHECKPOINT))
        .unwrap_or_else(|e| panic!("{row} model: {e:#}"));
    eprintln!("{row} model: {} parameters checked", checked.applied.len());

    let tensors = file_header(row, &map, VOCODER);
    let vocoder = caramel_vocoder_config(&mirror, &tensors).unwrap();
    let checked = check_caramel_vocoder_tensors(&vocoder.init(&device), tensors)
        .unwrap_or_else(|e| panic!("{row} vocoder: {e:#}"));
    eprintln!(
        "{row} vocoder: {} parameters checked",
        checked.applied.len()
    );

    let voices = check_caramel_voices(file_header(row, &map, VOICES), &config)
        .unwrap_or_else(|e| panic!("{row} voices: {e:#}"));
    eprintln!("{row} voices: {voices:?}");
    let mut want: Vec<&str> = row_voices(row).to_vec();
    want.sort_unstable();
    assert_eq!(
        voices.keys().map(String::as_str).collect::<Vec<_>>(),
        want,
        "{row}: the stock voices"
    );
}

/// [`check_row_header`] on each row.
mod header {
    use super::*;

    crate::voxcpm_rows!(check_row_header);
}
