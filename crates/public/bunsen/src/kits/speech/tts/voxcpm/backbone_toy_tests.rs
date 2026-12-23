//! The toy language models against caramel.py's: the prefill over a voice's
//! key/value prefixes, and every step of both takes, teacher-forced with the
//! takes' own patches.
//!
//! `testdata/voxcpm/` holds a tiny Caramel-2 in the release's layouts and
//! caramel.py's outputs on it, computed in f32 from the bf16-stored weights
//! (`validation/tools/gen_voxcpm_toy_fixtures.py`), read through
//! [`VoxCpmToy`]. The language models are 2 layers each, width 32, 4 query
//! heads of 8 over 2 key/value heads, the base under `LongRoPE` (its long
//! list), the residual unrotated; the quantization 8 channels at scale 9.
//! Take A is the female voice (a 5-position prefix) and 21 text ids, 7
//! patches; take B the male voice (3 positions) and 5 ids, 34 patches. Both
//! caches hold the config's `max_length`, 48 positions, as caramel.py's.
//!
//! Every comparison is within the toy tolerance
//! ([`TOY`](crate::support::testing::TOY): relative `1e-3`, absolute
//! `1e-4`). Measured on wgpu f32, against values of magnitude up to about
//! 4.8 (the levels, 8.8): the prefill's hidden states `1.4e-6` (base) and
//! `3.1e-6` (residual), the residual input `1.1e-6`, its caches `7.8e-6`
//! (the base keys; the rest `2.6e-6`). Over the steps: the stop logits
//! `2.6e-7`, `mu` `2.9e-6`, the patch's row `1.4e-6`, the base output
//! `2.3e-6`, the levels `1.3e-5`, the residual input `1.1e-6`, `lm_h`
//! `9.8e-7` and `res_h` `3.7e-6`, none growing over take B's 34 steps; the
//! cache rows `1.0e-5`, the base keys', which grow with the position (from
//! `1.2e-6` at position 8 to `1.0e-5` at 41, as the rotary angles grow:
//! caramel.py computes them in f32), the rest `2.2e-6`. Take B's closest level
//! is `1.2e-3` from a rounding boundary, far past these: every level rounds as
//! the reference's.

use alloc::{
    collections::BTreeMap,
    format,
    string::String,
    vec::Vec,
};

use burn::{
    Tensor,
    prelude::Int,
};
use serial_test::serial;

use crate::{
    blocks::transformers::decoders::stack::DecoderStackCache,
    kits::speech::tts::voxcpm::{
        VoxCpmVoice,
        blocks::{
            VoxCpmBackbone,
            VoxCpmBackbonePrefill,
        },
        testing::VoxCpmToy,
    },
    ops::transformers::attention::KVCacheStorage,
    support::testing::{
        TOY,
        assert_io_close_within,
        guarded_performance_device,
        testdata,
    },
};

/// The takes, and their voices.
const TAKES: [(&str, &str); 2] = [("take_a", "caramel-2-female"), ("take_b", "caramel-2-male")];

/// Each comparison's largest gap over every case.
#[derive(Default)]
struct Gaps(BTreeMap<String, f32>);

impl Gaps {
    /// `actual` is `expected` within [`TOY`]; the gap is kept under `kind`.
    #[track_caller]
    fn check<const D: usize>(
        &mut self,
        kind: &str,
        what: String,
        actual: Tensor<D>,
        expected: Tensor<D>,
    ) {
        let gap = assert_io_close_within(&what, actual, expected, TOY);
        let max = self.0.entry(kind.into()).or_insert(0.0);
        *max = max.max(gap);
    }

    /// Prints each kind's largest gap.
    fn report(&self) {
        for (kind, gap) in &self.0 {
            eprintln!("largest {kind} gap: {gap:.2e}");
        }
    }
}

/// Each of `cache`'s `layers` layers' history at positions `start..start +
/// len`, stacked: `[L, B, H_kv, len, D]`, keys then values.
fn histories(
    cache: &DecoderStackCache,
    layers: usize,
    start: usize,
    len: usize,
) -> [Tensor<5>; 2] {
    let (keys, values): (Vec<_>, Vec<_>) = (0..layers)
        .map(|l| {
            let (k, v) = cache.cache.history(l);
            (k.narrow(2, start, len), v.narrow(2, start, len))
        })
        .unzip();
    [Tensor::stack(keys, 0), Tensor::stack(values, 0)]
}

/// The take's prefill over its voice, in caches of `max_length` positions.
fn prefill(
    toy: &VoxCpmToy,
    backbone: &VoxCpmBackbone,
    take: &str,
    voice: &str,
) -> VoxCpmBackbonePrefill {
    let VoxCpmVoice { base, residual, .. } = toy.voice(voice);
    let ids: Tensor<1, Int> = toy.io.int(&format!("{take}.ids"));
    backbone.prefill(
        ids.unsqueeze_dim(0),
        &base,
        &residual,
        toy.max_length(),
        KVCacheStorage::Auto,
    )
}

/// `_prepare_prefix`: the base model's hidden states over the text, the
/// residual model's input and hidden states, `lm_h` and `res_h`, and both
/// caches (the voice's prefix, then the text's keys and values).
#[test]
#[serial]
fn test_toy_prefill() {
    let (device, _memory) = guarded_performance_device();
    let toy = VoxCpmToy::load(testdata!("voxcpm"), &device);
    let backbone = toy.backbone();
    let io = &toy.io;
    let mut gaps = Gaps::default();
    for (take, voice) in TAKES {
        let out = prefill(&toy, &backbone, take, voice);
        let key = |k: &str| format!("{take}.{k}");
        let row = |k: &str| io.io::<2>(&key(k)).narrow(0, 0, 1);
        gaps.check(
            "hidden",
            key("prefill.base_hidden"),
            out.base_hidden.clone(),
            io.io(&key("prefill.base_hidden")),
        );
        gaps.check(
            "hidden",
            key("prefill.residual_input"),
            backbone.fuse(out.base_hidden.clone(), out.base_hidden.zeros_like()),
            io.io(&key("prefill.residual_input")),
        );
        gaps.check(
            "hidden",
            key("prefill.residual_hidden"),
            out.residual_hidden,
            io.io(&key("prefill.residual_hidden")),
        );
        let state = out.state;
        gaps.check("hidden", key("lm_h"), state.lm_hidden, row("steps.lm_h"));
        gaps.check(
            "hidden",
            key("res_h"),
            state.residual_hidden,
            row("steps.res_h"),
        );
        for (name, cache) in [("base", &state.base), ("residual", &state.residual)] {
            let expected_k = io.io::<5>(&key(&format!("prefill.{name}_k")));
            let [layers, _, _, positions, _] = expected_k.dims();
            assert_eq!(
                cache.pos(),
                positions,
                "{take} {name}: the cache's position"
            );
            let [k, v] = histories(cache, layers, 0, positions);
            gaps.check("cache", key(&format!("prefill.{name}_k")), k, expected_k);
            gaps.check(
                "cache",
                key(&format!("prefill.{name}_v")),
                v,
                io.io(&key(&format!("prefill.{name}_v"))),
            );
        }
    }
    gaps.report();
}

/// `_get_ar_step` at every step of both takes, each step fed the take's own
/// patch: the stop logits and `mu` from the state before the step; the
/// patch's row, the base output, its levels and the residual input on the
/// way; `lm_h` and `res_h` after it; and the cache rows it wrote.
#[test]
#[serial]
fn test_toy_ar_steps() {
    let (device, _memory) = guarded_performance_device();
    let toy = VoxCpmToy::load(testdata!("voxcpm"), &device);
    let backbone = toy.backbone();
    let encoder = toy.local_encoder();
    let io = &toy.io;
    let mut gaps = Gaps::default();
    for (take, voice) in TAKES {
        let key = |k: &str| format!("{take}.steps.{k}");
        let at = |k: &str, i: usize| io.io::<2>(&key(k)).narrow(0, i, 1);
        let patches = io.io::<3>(&key("patches"));
        let stops = io.usizes(&key("stop"));
        let mut state = prefill(&toy, &backbone, take, voice).state;
        let start = state.base.pos();
        for (i, &stop) in stops.iter().enumerate() {
            let step = |k: &str| format!("{take} step {i} {k}");
            let logits = backbone.stop_logits(state.lm_hidden.clone());
            let argmax = logits.clone().argmax(1).into_scalar::<i64>() as usize;
            assert_eq!(argmax, stop, "{}", step("stop"));
            gaps.check(
                "stop_logits",
                step("stop_logits"),
                logits,
                at("stop_logits", i),
            );
            gaps.check(
                "mu",
                step("mu"),
                backbone.mu(&state),
                io.io::<3>(&key("mu")).narrow(0, i, 1),
            );

            let patch = patches.clone().narrow(0, i, 1).unsqueeze_dim::<4>(0);
            let row = encoder.forward(patch).squeeze_dim::<2>(1);
            let out = backbone.step(&mut state, row);
            gaps.check("emb", step("emb"), out.lm_input.clone(), at("emb", i));
            gaps.check(
                "base_out",
                step("base_out"),
                out.base_hidden.clone(),
                at("base_out", i),
            );
            gaps.check(
                "levels",
                step("levels"),
                backbone.fsq.levels(out.base_hidden),
                at("levels", i),
            );
            gaps.check(
                "res_in",
                step("res_in"),
                backbone
                    .fuse(
                        state.lm_hidden.clone().unsqueeze_dim(1),
                        out.lm_input.unsqueeze_dim(1),
                    )
                    .squeeze_dim::<2>(1),
                at("res_in", i),
            );
            gaps.check(
                "hidden",
                step("lm_h"),
                state.lm_hidden.clone(),
                at("lm_h", i + 1),
            );
            gaps.check(
                "hidden",
                step("res_h"),
                state.residual_hidden.clone(),
                at("res_h", i + 1),
            );

            assert_eq!(state.base.pos(), start + i + 1);
            assert_eq!(state.residual.pos(), start + i + 1);
            for (name, cache) in [("base", &state.base), ("residual", &state.residual)] {
                let expected = |kv: &str| {
                    io.io::<5>(&key(&format!("{name}_{kv}_row")))
                        .narrow(0, i, 1)
                        .squeeze_dim::<4>(0)
                };
                let layers = expected("k").dims()[0];
                let [k, v] = histories(cache, layers, start + i, 1);
                gaps.check(
                    "cache_row",
                    step(&format!("{name}_k_row")),
                    k.squeeze_dim(3),
                    expected("k"),
                );
                gaps.check(
                    "cache_row",
                    step(&format!("{name}_v_row")),
                    v.squeeze_dim(3),
                    expected("v"),
                );
            }
        }
    }
    gaps.report();
}
