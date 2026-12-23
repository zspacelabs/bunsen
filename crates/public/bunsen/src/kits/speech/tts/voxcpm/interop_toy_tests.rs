//! Caramel-2's release files through [`interop::caramel`](super::interop::caramel):
//! the toy's, in the release's layouts, each consumed whole, its vocoder
//! against caramel.py's decode and its voices read back; and the release's
//! own, held to the model from their headers alone.
//!
//! `testdata/voxcpm/` holds the toy
//! (`validation/tools/gen_voxcpm_toy_fixtures.py`): `toy.model.safetensors`
//! (118 tensors), `toy.vocoder.safetensors` (53, in MLX's layouts),
//! `toy.voices.safetensors` (two voices of 5 tensors), with caramel.py's audio
//! for both takes (`take_{a,b}.audio`, whole) and take B's stream (`take_b.
//! stream`, in chunks of 2 patches, `CaramelEngine.stream`),
//! and `dac.safetensors`, the same vocoder in bunsen's record names and
//! layouts, transposed by the generator. `testdata/voxcpm-release/` holds the
//! release's header snapshot: its `config.json` and the headers of its
//! `model.safetensors` (415 tensors), `vocoder.safetensors` (145) and
//! `voices.safetensors` (10), no weights.
//!
//! Measured on wgpu f32, within the toy tolerance
//! ([`TOY`](crate::support::testing::TOY)): the toy vocoder's audio is
//! caramel.py's within `1.3e-6` (take A, whole), `4.4e-6` (take B, whole)
//! and `5.0e-6` (take B's stream); the stream is the whole decode within
//! `4.5e-6`, where caramel.py's own stream is its whole decode within
//! `1.9e-6` (its `take_b_stream_vs_whole_gap`): a stream twin is compared
//! within a tolerance, never exactly.

use alloc::{
    collections::BTreeMap,
    format,
    string::{
        String,
        ToString,
    },
    vec::Vec,
};

use burn::{
    Tensor,
    store::{
        ModuleSnapshot,
        bridge,
        burn_pack::Tensor as PackTensor,
    },
    tensor::{
        Device,
        TensorData,
        s,
    },
};
use serde_json::Value;
use serial_test::serial;

use crate::{
    blocks::signals::DacDecoder,
    burner::{
        descriptors::dtype_from_str,
        module::{
            ModuleInit,
            module_param_shapes,
        },
    },
    data::formats::{
        TensorKeySetError,
        apply_named_tensors,
        header_tensors,
        read_safetensors_header,
    },
    errors::BunsenErrorCategory,
    kits::speech::tts::voxcpm::{
        interop::caramel::{
            CaramelConfigMirror,
            caramel_vocoder_config,
            check_caramel_model_tensors,
            check_caramel_vocoder_tensors,
            check_caramel_voices,
            load_caramel_model_tensors,
            load_caramel_vocoder_tensors,
            read_caramel_voices,
        },
        testing::VoxCpmToy,
    },
    ops::transformers::attention::KVCacheConfig,
    support::testing::{
        ToyFixture,
        assert_io_close,
        cpu_device,
        guarded_performance_device,
        testdata,
    },
};

/// The toy.
fn toy(device: &Device) -> VoxCpmToy {
    VoxCpmToy::load(testdata!("voxcpm"), device)
}

/// Each tensor of `module`, by its record path.
fn records(module: &impl ModuleSnapshot) -> BTreeMap<String, TensorData> {
    module
        .collect(None, None, false)
        .iter()
        .map(|t| {
            (
                t.name.clone(),
                bridge::to_data(t).expect("a module's tensor"),
            )
        })
        .collect()
}

/// Each of `module`'s parameter paths, sorted.
fn param_paths(module: &impl burn::module::Module) -> Vec<String> {
    let mut paths: Vec<String> = module_param_shapes(module)
        .into_iter()
        .map(|p| p.path)
        .collect();
    paths.sort();
    paths
}

/// The tensors a header names, without data.
fn header(entries: impl IntoIterator<Item = (String, String, Vec<usize>)>) -> Vec<PackTensor> {
    header_tensors(entries.into_iter().map(|(name, dtype, shape)| {
        let dtype = dtype_from_str(&dtype).unwrap_or_else(|e| panic!("{name}: {e}"));
        (name, dtype, shape)
    }))
}

/// The header of the toy file `name`, as data-less tensors.
fn toy_header(name: &str) -> Vec<PackTensor> {
    let entries = read_safetensors_header(&testdata!("voxcpm").join(name)).expect("a toy header");
    header(entries.into_iter().map(|(k, e)| (k, e.dtype, e.shape)))
}

/// The release's header snapshot
/// (`testdata/voxcpm-release/caramel-2.headers.json`).
fn release_snapshot() -> Value {
    let path = testdata!("voxcpm-release/caramel-2.headers.json");
    serde_json::from_slice(&std::fs::read(&path).expect("read the snapshot"))
        .expect("parse the snapshot")
}

/// The snapshot's header of the release file `file`, as data-less tensors.
fn release_header(
    snapshot: &Value,
    file: &str,
) -> Vec<PackTensor> {
    let section = snapshot[file].as_object().expect("a file's header");
    header(section.iter().map(|(name, entry)| {
        let shape = entry["shape"]
            .as_array()
            .expect("a shape")
            .iter()
            .map(|d| d.as_u64().expect("a dimension") as usize)
            .collect();
        (
            name.clone(),
            entry["dtype"].as_str().expect("a dtype").to_string(),
            shape,
        )
    }))
}

/// The toy's `model.safetensors` loads whole: each of its 118 tensors loads a
/// parameter, every parameter is loaded, none is left; its header alone
/// checks the same. The whole-file map loads what the parts' maps load
/// (`VoxCpmToy`'s per-part loads, which the layers' toy tests ran), bit for
/// bit.
#[test]
#[serial]
fn test_toy_model_file() {
    let (device, _memory) = guarded_performance_device();
    let toy = toy(&device);
    assert_eq!(toy.weights.len(), 118);
    let mut model = toy.model_config().init(&device);
    let applied = load_caramel_model_tensors(&mut model, toy.weights.clone(), None).unwrap();
    assert!(applied.unused.is_empty(), "{:?}", applied.unused);
    let mut loaded = applied.applied;
    loaded.sort();
    assert_eq!(loaded, param_paths(&model));
    assert_eq!(loaded.len(), 118);

    let fresh = toy.model_config().init(&device);
    let checked = check_caramel_model_tensors(&fresh, toy_header("toy.model.safetensors")).unwrap();
    let mut checked = checked.applied;
    checked.sort();
    assert_eq!(checked, loaded);

    let whole = records(&model);
    let parts = [
        ("backbone.", records(&toy.backbone())),
        ("local_encoder.", records(&toy.local_encoder())),
        ("local_dit.", records(&toy.local_dit())),
    ];
    let mut count = 0;
    for (at, part) in parts {
        for (path, data) in part {
            let path = format!("{at}{path}");
            whole[&path].assert_eq(&data, true);
            count += 1;
        }
    }
    assert_eq!(count, whole.len());
}

/// A model file with a tensor the model has none for, or without one it
/// needs, is refused.
#[test]
#[serial]
fn test_toy_model_file_refused() {
    let device = cpu_device();
    let toy = toy(&device);
    let model = toy.model_config().init(&device);

    let mut extra = toy_header("toy.model.safetensors");
    let mut stray = extra[0].clone();
    stray.name = "feat_decoder.stray.weight".to_string();
    extra.push(stray);
    let err = check_caramel_model_tensors(&model, extra).unwrap_err();
    let keys = err.find::<TensorKeySetError>().expect("a key-set error");
    assert_eq!(keys.unexpected, ["feat_decoder.stray.weight"]);

    let short: Vec<_> = toy_header("toy.model.safetensors")
        .into_iter()
        .filter(|t| t.name != "stop_head.weight")
        .collect();
    let err = check_caramel_model_tensors(&model, short).unwrap_err();
    assert_eq!(err.category(), BunsenErrorCategory::Malformed);
    assert!(err.to_string().contains("stop_head"), "{err}");
}

/// The toy's `vocoder.safetensors` loads whole, in its MLX layouts: each of
/// its 53 tensors loads a parameter, every parameter is loaded; the width
/// is read from the file; its header alone checks the same; and every
/// parameter is, bit for bit, the generator's own transposition of the same
/// weights into bunsen's layouts (`dac.safetensors`).
#[test]
#[serial]
fn test_toy_vocoder_file() {
    let device = cpu_device();
    let toy = toy(&device);
    assert_eq!(toy.vocoder_weights.len(), 53);
    let config = toy.vocoder_config();
    assert_eq!(
        (config.latent_width, config.width, config.rates.clone()),
        (8, 16, alloc::vec![3, 2])
    );
    let mut decoder = config.init(&device);
    let applied =
        load_caramel_vocoder_tensors(&mut decoder, toy.vocoder_weights.clone(), None).unwrap();
    assert!(applied.unused.is_empty(), "{:?}", applied.unused);
    let mut loaded = applied.applied;
    loaded.sort();
    assert_eq!(loaded, param_paths(&decoder));
    assert_eq!(loaded.len(), 53);

    let checked =
        check_caramel_vocoder_tensors(&config.init(&device), toy_header("toy.vocoder.safetensors"))
            .unwrap();
    assert_eq!(checked.applied.len(), 53);

    let mut reference: DacDecoder = config.init(&device);
    let mut fixture = ToyFixture::load(testdata!("voxcpm/dac.safetensors"), &device);
    let applied = apply_named_tensors(&mut reference, fixture.take_weights(), |n| Some(n.into()))
        .expect("the bunsen-layout vocoder");
    assert!(applied.unused.is_empty(), "{:?}", applied.unused);
    let (ours, theirs) = (records(&decoder), records(&reference));
    assert_eq!(
        ours.keys().collect::<Vec<_>>(),
        theirs.keys().collect::<Vec<_>>()
    );
    for (path, data) in ours {
        data.assert_eq(&theirs[&path], true);
    }
}

/// A vocoder file whose width tensor is missing or misshapen is refused.
#[test]
fn test_vocoder_width_refused() {
    let mirror = CaramelConfigMirror::from_path(&testdata!("voxcpm/toy.config.json")).unwrap();
    let header = toy_header("toy.vocoder.safetensors");
    let without: Vec<_> = header.iter().filter(|t| t.name != "in1.w").collect();
    let err = caramel_vocoder_config(&mirror, without).unwrap_err();
    assert!(err.find::<TensorKeySetError>().is_some(), "{err}");
    let in0: Vec<_> = header
        .iter()
        .filter(|t| t.name == "in0.w")
        .map(|t| {
            let mut t = t.clone();
            t.name = "in1.w".to_string();
            t
        })
        .collect();
    let err = caramel_vocoder_config(&mirror, &in0).unwrap_err();
    assert_eq!(err.category(), BunsenErrorCategory::Malformed);
}

/// `[N, P, F]` patches as the vocoder's `[1, F, N · P]` latents.
fn latents(patches: Tensor<3>) -> Tensor<3> {
    let [n, p, f] = patches.dims();
    patches.reshape([1, n * p, f]).swap_dims(1, 2)
}

/// The toy vocoder decodes each take's patches as caramel.py's
/// `CaramelVocoder.decode` does, whole; and take B's in chunks of 2 patches
/// with the stream carried, as `CaramelEngine.stream` does: the same chunk
/// lengths, its samples, and the whole decode's within a tolerance (never
/// exactly: caramel.py's own stream differs from its whole decode by about
/// `1.9e-6`).
#[test]
#[serial]
fn test_toy_vocoder_decode() {
    let (device, _memory) = guarded_performance_device();
    let toy = toy(&device);
    let decoder = toy.vocoder();
    for take in ["take_a", "take_b"] {
        let z = latents(toy.io.io(&format!("{take}.steps.patches")));
        let audio = decoder.forward(z).flatten::<1>(0, 2);
        assert_io_close(
            &format!("{take} audio"),
            audio,
            toy.io.io(&format!("{take}.audio")),
        );
    }

    let z = latents(toy.io.io("take_b.steps.patches"));
    let t = z.dims()[2];
    let chunk = 2 * toy.config.patch_size;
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
    let want: Vec<i64> = toy
        .io
        .int::<1>("take_b.stream_chunks")
        .into_data()
        .convert::<i64>()
        .try_into_vec::<i64>()
        .unwrap();
    assert_eq!(lengths, want);
    let stream = Tensor::cat(chunks, 0);
    assert_io_close("take_b stream", stream.clone(), toy.io.io("take_b.stream"));
    assert_io_close("take_b stream vs whole", stream, toy.io.io("take_b.audio"));
}

/// The toy's voices read whole, each as stored: the female voice's 5
/// positions and the male's 3, every tensor its file's values (bf16 widened
/// exactly); and back out of a decode's cache, each layer's keys and values
/// as the file stores them (`[L, 1, H_kv, T, D]` → each layer's `[B, H_kv,
/// T, D]`, a one-row voice filling every row), the round trip.
#[test]
#[serial]
fn test_toy_voices() {
    let device = cpu_device();
    let toy = toy(&device);
    let names: Vec<&String> = toy.voices.keys().collect();
    assert_eq!(names, ["caramel-2-female", "caramel-2-male"]);
    let file = ToyFixture::load_io(testdata!("voxcpm/toy.voices.safetensors"), &device);
    let config = toy.model_config();
    let lm = &config.backbone.lm;
    for (name, positions) in [("caramel-2-female", 5), ("caramel-2-male", 3)] {
        let voice = toy.voice(name);
        assert_eq!(voice.len(), positions);
        assert_eq!(voice.base.keys.dims(), [2, 1, 2, positions, 8]);
        assert_eq!(voice.residual.values.dims(), [2, 1, 2, positions, 8]);
        assert_eq!(voice.latent.dims(), [8]);
        for (key, tensor) in [
            ("bk", voice.base.keys.clone()),
            ("bv", voice.base.values.clone()),
            ("rk", voice.residual.keys.clone()),
            ("rv", voice.residual.values.clone()),
        ] {
            tensor
                .into_data()
                .assert_eq(&file.io::<5>(&format!("{name}.{key}")).into_data(), true);
        }
        voice
            .latent
            .clone()
            .into_data()
            .assert_eq(&file.io::<1>(&format!("{name}.vec")).into_data(), true);

        for (prefix, layers, keys, values) in [
            (&voice.base, lm.n_layers, "bk", "bv"),
            (&voice.residual, config.backbone.residual_layers, "rk", "rv"),
        ] {
            let mut cache =
                KVCacheConfig::new(2, lm.n_kv_heads, toy.max_length(), lm.head_dim, layers)
                    .init(&device);
            prefix.write_to(&mut cache, burn::tensor::DType::F32);
            assert_eq!(cache.pos(), positions);
            for l in 0..layers {
                let (k, v) = cache.history(l);
                for (got, key) in [(k, keys), (v, values)] {
                    let stored = file
                        .io::<5>(&format!("{name}.{key}"))
                        .narrow(0, l, 1)
                        .squeeze_dim::<4>(0);
                    for row in 0..2 {
                        got.clone()
                            .narrow(0, row, 1)
                            .into_data()
                            .assert_eq(&stored.clone().into_data(), true);
                    }
                }
            }
        }
    }
}

/// A voices file with a stray tensor, a voice missing a part, or a prefix
/// of another geometry is refused before any data is read.
#[test]
fn test_voices_refused() {
    let device = cpu_device();
    let config = CaramelConfigMirror::from_path(&testdata!("voxcpm/toy.config.json"))
        .unwrap()
        .model_config()
        .unwrap();
    let header = toy_header("toy.voices.safetensors");
    let positions = check_caramel_voices(header.clone(), &config).unwrap();
    assert_eq!(
        positions.into_iter().collect::<Vec<_>>(),
        [
            ("caramel-2-female".to_string(), 5),
            ("caramel-2-male".to_string(), 3)
        ]
    );

    let mut stray = header.clone();
    let mut extra = stray[0].clone();
    extra.name = "caramel-2-female.bq".to_string();
    stray.push(extra);
    let err = check_caramel_voices(stray, &config).unwrap_err();
    let keys = err.find::<TensorKeySetError>().expect("a key-set error");
    assert_eq!(keys.unexpected, ["caramel-2-female.bq"]);

    let short: Vec<_> = header
        .iter()
        .filter(|t| t.name != "caramel-2-male.rv")
        .cloned()
        .collect();
    let err = read_caramel_voices(short, &config, &device).unwrap_err();
    let keys = err.find::<TensorKeySetError>().expect("a key-set error");
    assert_eq!(keys.missing, ["caramel-2-male.rv"]);

    let mut wider = config.clone();
    wider.backbone.lm.head_dim = 16;
    let err = check_caramel_voices(header, &wider).unwrap_err();
    assert_eq!(err.category(), BunsenErrorCategory::Malformed);
    assert!(err.to_string().contains("caramel-2-female.bk"), "{err}");
}

/// The release itself, from its header snapshot: its `config.json` lowers
/// to Caramel-2's model (14 base and 4 residual layers of width 2048, local
/// stacks of 12 layers of width 1024, patches of 4 latents of 64) and its
/// vocoder (width 2048, 1920 samples a latent, derived), and every one of
/// its files is consumed whole by the model it describes: `model.safetensors`'
/// 415 tensors, `vocoder.safetensors`' 145, `voices.safetensors`' two voices
/// (61 and 36 positions). On the CPU, the parameters never allocated.
#[test]
#[serial]
fn test_release_headers() {
    let device = cpu_device();
    let snapshot = release_snapshot();
    let mirror: CaramelConfigMirror =
        serde_json::from_value(snapshot["config.json"].clone()).expect("the release's config");
    assert_eq!(mirror.model, "caramel-2");
    assert_eq!(mirror.sample_rate, 48000);
    let config = mirror.model_config().unwrap();
    let lm = &config.backbone.lm;
    assert_eq!(
        [
            lm.n_vocab,
            lm.d_model,
            lm.n_layers,
            lm.n_heads,
            lm.n_kv_heads,
            lm.head_dim,
            lm.d_ff
        ],
        [73448, 2048, 14, 16, 2, 128, 3072]
    );
    assert_eq!(config.backbone.residual_layers, 4);
    assert_eq!(
        [
            config.local_encoder.lm.n_layers,
            config.local_encoder.lm.d_model
        ],
        [12, 1024]
    );
    assert_eq!(
        [config.local_dit.lm.n_layers, config.local_dit.lm.d_model],
        [12, 1024]
    );
    assert_eq!([config.patch_size, config.max_length], [4, 8192]);

    let model = config.init(&device);
    let tensors = release_header(&snapshot, "model.safetensors");
    assert_eq!(tensors.len(), 415);
    let checked = check_caramel_model_tensors(&model, tensors).unwrap();
    assert_eq!(checked.applied.len(), 415);
    assert_eq!(checked.applied.len(), module_param_shapes(&model).len());

    let tensors = release_header(&snapshot, "vocoder.safetensors");
    assert_eq!(tensors.len(), 145);
    let vocoder = caramel_vocoder_config(&mirror, &tensors).unwrap();
    assert_eq!((vocoder.width, vocoder.hop()), (2048, 1920));
    let decoder = vocoder.init(&device);
    let checked = check_caramel_vocoder_tensors(&decoder, tensors).unwrap();
    assert_eq!(checked.applied.len(), 145);
    assert_eq!(checked.applied.len(), module_param_shapes(&decoder).len());

    let tensors = release_header(&snapshot, "voices.safetensors");
    assert_eq!(tensors.len(), 10);
    let positions = check_caramel_voices(tensors, &config).unwrap();
    assert_eq!(
        positions.into_iter().collect::<Vec<_>>(),
        [
            ("caramel-2-female".to_string(), 61),
            ("caramel-2-male".to_string(), 36)
        ]
    );
}
