//! Audits of a kit's factory and its pinned rows, and the toy harness of a
//! `transformers` language-model kit: a toy's
//! [load](crate::blocks::transformers::models::language_decoder::testing::LmToy::load)
//! and the [checks](crate::kits::support::pretrained::testing::assert_lm_toys)
//! every such toy shares.

use alloc::{
    format,
    string::{
        String,
        ToString,
    },
    vec::Vec,
};
use std::path::Path;

use burn::tensor::Device;

use super::{
    TransformersLmDecoderKit,
    TransformersLmKit,
};
use crate::{
    blocks::transformers::models::language_decoder::{
        LmContractMeta,
        LmDecoderModel,
        LmDecoderVariantConfig,
        testing::LmToy,
    },
    burner::module::{
        ModuleInit,
        ToStructureConfig,
    },
    data::{
        builds::{
            BuildFactory,
            CHECKPOINT,
            ConstructInit,
        },
        catalog::resolve::ResolvedBuild,
    },
    kits::support::transformers::interop::config_from_path,
    ops::transformers::attention::testing::assert_decoder_toy,
    support::testing::{
        ToyFixture,
        assert_close_to_largest,
        cpu_device,
        gap_to_largest,
        guarded_performance_device,
    },
};

/// Asserts that `factory` serves `C`'s kit through the built-in catalog
/// alone.
///
/// # Panics
/// When it doesn't.
#[track_caller]
pub fn assert_catalog_provider<C: ConstructInit>(factory: &BuildFactory<C>) {
    assert_eq!(factory.kit(), C::KIT);
    let names: Vec<&str> = factory.providers().iter().map(|p| p.name()).collect();
    assert_eq!(names, ["catalog"], "{}'s providers", C::KIT);
}

/// Asserts that every row `factory` lists validates, has a checkpoint (one
/// file or a shard index) and each of `keys`, and that every resource in it
/// is pinned to one URL, which contains `url_part` when given.
///
/// # Returns
/// The rows, by name, for the kit's own further checks.
///
/// # Panics
/// When a row breaks any of that; the message names the row and the slot.
#[track_caller]
pub fn assert_rows_pinned<C: ConstructInit>(
    factory: &BuildFactory<C>,
    keys: &[&str],
    url_part: Option<&str>,
) -> Vec<(String, ResolvedBuild)> {
    let mut rows = Vec::new();
    for (_, row) in factory.list() {
        let name = row.name.to_string();
        let map = row.resource_set();
        map.try_validate()
            .unwrap_or_else(|e| panic!("{name}: {e:#}"));
        map.try_get_checkpoint(CHECKPOINT)
            .unwrap_or_else(|e| panic!("{name}: {e:#}"));
        for key in keys {
            assert!(map.get(key).is_some(), "{name}: {key}");
        }
        for resource in map.resources.values() {
            assert!(resource.is_pinned(), "{name}: {} is pinned", resource.slot);
            let urls = resource.urls();
            assert_eq!(urls.len(), 1, "{name}: {}'s one URL", resource.slot);
            if let Some(part) = url_part {
                assert!(urls[0].contains(part), "{name}: {}", urls[0]);
            }
        }
        rows.push((name, row));
    }
    rows
}

/// Asserts the rows of a `transformers` language model kit `K`: that
/// `factory` serves them through the built-in catalog alone
/// ([`assert_catalog_provider`]); lists exactly `names`, in order, each
/// `{prefix}/{name}` (`prefix` is `qwen/qwen3`) and found by its short name;
/// that each row is pinned with each of `keys` ([`assert_rows_pinned`], its
/// URLs containing `url_part` when given); and that the kit's
/// [`DEFAULT_MODEL`](TransformersLmKit::DEFAULT_MODEL) is one of them.
///
/// # Returns
/// The rows, by name, for the kit's own further checks.
///
/// # Panics
/// When the rows break any of that; the message names the row.
#[track_caller]
pub fn assert_lm_rows<K: TransformersLmKit>(
    factory: &BuildFactory<K>,
    prefix: &str,
    names: &[&str],
    keys: &[&str],
    url_part: Option<&str>,
) -> Vec<(String, ResolvedBuild)> {
    assert_catalog_provider(factory);
    assert_eq!(
        factory.ids(),
        names
            .iter()
            .map(|n| format!("catalog:{prefix}/{n}"))
            .collect::<Vec<_>>(),
        "{}'s rows",
        K::KIT
    );
    let rows = assert_rows_pinned(factory, keys, url_part);
    for name in names {
        let (_, row) = factory
            .lookup(name)
            .unwrap_or_else(|e| panic!("{name}: {e:#}"));
        assert_eq!(row.name, format!("{prefix}/{name}"));
    }
    let (_, default) = factory
        .lookup(K::DEFAULT_MODEL)
        .unwrap_or_else(|e| panic!("{}'s default: {e:#}", K::KIT));
    assert_eq!(default.name, K::DEFAULT_MODEL, "{}'s default", K::KIT);
    rows
}

/// Asserts that each row of `names` has its `config.json` committed under
/// `dir` (`{dir}/{name}.config.json`) at the digest the row pins, and that
/// the committed file reads as the kit `K`'s config
/// ([`TransformersLmKit::config`]).
///
/// # Panics
/// When a row has no `config.json`, the file is not the pinned one, or it
/// does not read; the message names the row.
#[cfg(feature = "cache")]
#[track_caller]
pub fn assert_committed_configs<K: TransformersLmKit>(
    factory: &BuildFactory<K>,
    names: &[&str],
    dir: &std::path::Path,
) {
    use crate::{
        data::{
            builds::CONFIG,
            cache::sha256_of,
        },
        kits::support::transformers::interop::config_from_path,
    };

    for name in names {
        let (_, row) = factory
            .lookup(name)
            .unwrap_or_else(|e| panic!("{name}: {e:#}"));
        let map = row.resource_set();
        let path = dir.join(format!("{name}.config.json"));
        let pinned = map
            .get(CONFIG)
            .unwrap_or_else(|| panic!("{name}: a config.json"));
        assert_eq!(
            Some(sha256_of(&path).unwrap_or_else(|e| panic!("{name}: {e:#}"))),
            pinned.sha256,
            "{name}: the committed config.json is the pinned one"
        );
        config_from_path(&path, K::config).unwrap_or_else(|e| panic!("{name}: {e:#}"));
    }
}

/// Asserts that the kit `K`'s toy `name` under `dir` (`{name}.config.json`
/// and `{name}.safetensors`), checked from its header alone
/// ([`check_header`](super::check_header)), loads every parameter of the
/// model the kit's loader builds of it, and that the loader loads it too;
/// through a cache in a temporary directory, on the CPU.
///
/// # Returns
/// What the check found: every parameter applied, and the tensors left
/// unused, for the kit's own further checks.
///
/// # Panics
/// When the check or the load fails, or the check applies other than every
/// parameter.
#[cfg(feature = "cache")]
#[track_caller]
pub fn assert_toy_header_checks<K: super::TransformersLmKit>(
    dir: &std::path::Path,
    name: &str,
) -> crate::data::formats::NamedTensorsApplied {
    use crate::{
        burner::module::module_param_shapes,
        data::{
            builds::CONFIG,
            cache::BunsenDiskCacheOptions,
            formats::LoadPolicy,
            resources::{
                Resource,
                ResourceCache,
                ResourceCacheOptions,
                ResourceSet,
            },
        },
        support::testing::cpu_device,
    };

    let temp = tempfile::tempdir().unwrap();
    let cache = ResourceCache::try_new(
        ResourceCacheOptions::default().with_disk(
            BunsenDiskCacheOptions::default()
                .with_cache_dir(Some(temp.path().join("cache")))
                .without_transfer_observers(),
        ),
    )
    .unwrap();
    let mut checkpoint = Resource::given(K::CHECKPOINT, dir.join(format!("{name}.safetensors")));
    checkpoint.format = Some(crate::data::resources::SAFETENSORS.to_string());
    let map = ResourceSet::new(name)
        .with_resource(Resource::given(
            CONFIG,
            dir.join(format!("{name}.config.json")),
        ))
        .with_resource(checkpoint);
    let device = cpu_device();

    let mut checked = super::check_header::<K>(&map, &cache, &device)
        .unwrap_or_else(|e| panic!("{name}'s header check: {e:#}"));
    let loaded = cache.load(&map).unwrap();
    let (config, _) = super::read_config::<K>(&loaded).unwrap();
    let model = K::load(&loaded, &config, &device, LoadPolicy::performance())
        .unwrap_or_else(|e| panic!("{name}'s load: {e:#}"));
    let mut params: Vec<String> = module_param_shapes(&model)
        .into_iter()
        .map(|p| p.path)
        .collect();
    params.sort();
    checked.applied.sort();
    assert_eq!(
        checked.applied, params,
        "{name}: the check applies every parameter"
    );
    checked
}

/// The checkpoint name of a `transformers` language model's own head, which
/// a toy of a tied model carries as a decoy, not the embedding.
const CHECKPOINT_HEAD: &str = "lm_head.weight";

/// The module path of an [`LmDecoderModel`]'s own head's weight.
const MODEL_HEAD: &str = "decoder.head.proj.weight";

/// What [`LmToy::load_with`] varies of a toy's load; the default is
/// [`LmToy::load`]'s.
#[derive(Debug, Clone, Default)]
pub struct LmToyLoadOptions {
    /// The rows of each chunk of the token table
    /// ([`TokenEmbeddingConfig::chunk_rows`](crate::blocks::transformers::embedding::TokenEmbeddingConfig::chunk_rows));
    /// `None`, the kit's config's.
    pub chunk_rows: Option<usize>,

    /// Prefixes of checkpoint names the kit's model has no place for (a
    /// vision tower, `model.visual.`): the toy carries tensors under each,
    /// and they are left unused.
    pub dropped: Vec<String>,
}

impl LmToyLoadOptions {
    /// These options, the token table in chunks of `rows` rows.
    pub fn with_chunk_rows(
        mut self,
        rows: usize,
    ) -> Self {
        self.chunk_rows = Some(rows);
        self
    }

    /// These options, the checkpoint's tensors under `prefix` dropped.
    pub fn with_dropped(
        mut self,
        prefix: impl Into<String>,
    ) -> Self {
        self.dropped.push(prefix.into());
        self
    }
}

impl LmToy {
    /// The kit `K`'s toy `name` under `dir`, on `device`: its config read
    /// from `{name}.config.json` through the kit's
    /// [`config`](TransformersLmDecoderKit::config), its model built, and
    /// its weights loaded from `{name}.safetensors` through the kit's
    /// [`load_tensors`](TransformersLmKit::load_tensors), so the reader and
    /// the loader are under test too.
    ///
    /// The load uses every tensor of the checkpoint but a tied model's decoy
    /// head (`lm_head.weight`, which a tied loader must not read), and loads
    /// an untied model's own head.
    ///
    /// # Panics
    /// When the toy does not read or load, or the load leaves other than the
    /// decoy unused.
    #[track_caller]
    pub fn load<K>(
        dir: &Path,
        name: &str,
        device: &Device,
    ) -> Self
    where
        K: TransformersLmDecoderKit,
        <K as TransformersLmDecoderKit>::Config:
            LmContractMeta + ToStructureConfig<Structure = LmDecoderVariantConfig>,
    {
        Self::load_with::<K>(dir, name, device, &LmToyLoadOptions::default())
    }

    /// As [`load`](Self::load), varied by `options`: the token table in
    /// chunks, and checkpoint tensors the model has no place for, which must
    /// be in the toy and are left unused.
    ///
    /// # Panics
    /// As [`load`](Self::load), and when the toy has no tensor under one of
    /// the dropped prefixes.
    #[track_caller]
    pub fn load_with<K>(
        dir: &Path,
        name: &str,
        device: &Device,
        options: &LmToyLoadOptions,
    ) -> Self
    where
        K: TransformersLmDecoderKit,
        <K as TransformersLmDecoderKit>::Config:
            LmContractMeta + ToStructureConfig<Structure = LmDecoderVariantConfig>,
    {
        let config = config_from_path(
            &dir.join(format!("{name}.config.json")),
            <K as TransformersLmDecoderKit>::config,
        )
        .unwrap_or_else(|e| panic!("{name}'s config: {e:#}"));
        let mut fixture = ToyFixture::load(dir.join(format!("{name}.safetensors")), device);
        let mut variant = config.to_structure();
        if let Some(rows) = options.chunk_rows {
            variant.embedding.chunk_rows = Some(rows);
        }
        let mut model: LmDecoderModel = variant.init(device);
        let tensors = fixture.take_weights();
        let decoy = config.tied_head() && tensors.iter().any(|t| t.name == CHECKPOINT_HEAD);
        let applied = K::load_tensors(&config, &mut model, tensors, None)
            .unwrap_or_else(|e| panic!("{name}'s load: {e:#}"));

        let is_dropped = |n: &String| options.dropped.iter().any(|p| n.starts_with(p.as_str()));
        for prefix in &options.dropped {
            assert!(
                applied
                    .unused
                    .iter()
                    .any(|n| n.starts_with(prefix.as_str())),
                "{name}: the toy carries {prefix}"
            );
        }
        let rest: Vec<&String> = applied.unused.iter().filter(|n| !is_dropped(n)).collect();
        if decoy {
            assert_eq!(rest, [MODEL_HEAD], "{name}: only the decoy head is unused");
        } else {
            assert!(rest.is_empty(), "{name}: unused {rest:?}");
        }
        if !config.tied_head() {
            assert!(
                applied.applied.iter().any(|p| p == MODEL_HEAD),
                "{name}: its own head is loaded"
            );
        }
        LmToy {
            name: name.to_string(),
            model,
            fixture,
            device: device.clone(),
        }
    }
}

/// The checks every toy of a `transformers` language-model kit `K` whose
/// decoder caches attention alone shares, for each of `names` under `dir`
/// ([`LmToy::load`]):
///
/// - on [`guarded_performance_device`], a prefill of three positions and then
///   one step per token, through a cache of every storage that starts too small
///   and grows, is the fixture's uncached `logits` ([`assert_decoder_toy`]);
/// - on [`cpu_device`], with bf16 parameters, as a `LoadPolicy::as_stored` load
///   places them, the model runs end to end with no mixed op, which burn-flex
///   refuses, so a missed cast fails; the logits leave it in f32
///   ([`LmToy::bf16_logits`]) within `bf16_fraction` of the largest logit
///   ([`assert_close_to_largest`]); each toy's gap is printed
///   ([`gap_to_largest`]), the measurement a fraction is set from;
/// - with the `cache` feature, the toy checked from its header alone, as a
///   checkpoint too large to fetch is: every parameter of the model its loader
///   builds is loaded ([`assert_toy_header_checks`]).
///
/// A kit's own forward test (the layers it taps differ) stays the kit's. Call
/// it from a `#[serial]` test: it holds the performance device.
///
/// # Panics
/// When a check fails; the message names the toy.
#[track_caller]
pub fn assert_lm_toys<K>(
    dir: &Path,
    names: &[&str],
    bf16_fraction: f32,
) where
    K: TransformersLmDecoderKit,
    <K as TransformersLmDecoderKit>::Config:
        LmContractMeta + ToStructureConfig<Structure = LmDecoderVariantConfig>,
{
    {
        let (device, _memory) = guarded_performance_device();
        for name in names {
            let toy = LmToy::load::<K>(dir, name, &device);
            let logits = toy.fixture.io("logits");
            assert_decoder_toy(&toy, logits.clone(), logits, 3);
        }
    }

    let device = cpu_device();
    for name in names {
        let toy = LmToy::load::<K>(dir, name, &device);
        let bf16 = toy.bf16_logits();
        let expected = toy.fixture.io("logits");
        let gap = gap_to_largest(bf16.clone(), expected.clone());
        eprintln!("{name}: bf16 logits off by {gap} of the largest");
        assert_close_to_largest(name, bf16, expected, bf16_fraction);
    }

    #[cfg(feature = "cache")]
    for name in names {
        assert_toy_header_checks::<K>(dir, name);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        kits::language::generation::attention_lm::pretrained::LlamaConstructConfig,
        support::testing::testdata,
    };

    /// A toy loads with its token table in chunks; a tied toy's decoy head
    /// is the one tensor left unused.
    #[test]
    fn test_a_toy_loads_chunked() {
        let toy = LmToy::load_with::<LlamaConstructConfig>(
            &testdata!("llama"),
            "toy_llama3",
            &cpu_device(),
            &LmToyLoadOptions::default().with_chunk_rows(20),
        );
        assert_eq!(toy.name, "toy_llama3");
        assert_eq!(toy.model.embedding.weight.chunk_rows().len(), 3);
    }

    /// A dropped prefix the toy does not carry is refused: the load checks
    /// what it was told to drop is there.
    #[test]
    #[should_panic(expected = "toy: the toy carries model.visual.")]
    fn test_a_dropped_prefix_must_be_carried() {
        LmToy::load_with::<LlamaConstructConfig>(
            &testdata!("llama"),
            "toy",
            &cpu_device(),
            &LmToyLoadOptions::default().with_dropped("model.visual."),
        );
    }
}
