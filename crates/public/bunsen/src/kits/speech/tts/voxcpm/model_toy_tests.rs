//! The toy takes against caramel.py's: the prompts' ids, every patch of both
//! takes free-running from the takes' noise and teacher-forced, and a batch
//! of two rows.
//!
//! `testdata/voxcpm/` holds a tiny Caramel-2 in the release's layouts and
//! caramel.py's outputs on it, computed in f32 from the bf16-stored weights
//! (`validation/tools/gen_voxcpm_toy_fixtures.py`), read through
//! [`VoxCpmToy`], and a word-level `toy.tokenizer.json`. Take A is the
//! female voice, the `happy` tone and 21 ids, at `generate`'s settings (16
//! flow steps): its stop ends it after 7 patches (cap 21). Take B is the male
//! voice, no tone and 5 ids, at `stream`'s (7 steps): its stop at patch 0 is
//! under the minimum, and it runs to its cap, 34 patches. The batch is take
//! A's request at best of 2 (seeds 697 and 698): its row 0 is take A, its row
//! 1 is cut at 13 patches by caramel.py's runaway cap (row 0 stopped at 7:
//! `int(7 · 1.35) + 4`, derived), as the take's runaway cap cuts it.
//!
//! Every comparison is within the toy tolerance
//! ([`TOY`](crate::support::testing::TOY): relative `1e-3`, absolute
//! `1e-4`). Measured on wgpu f32, against patches of magnitude up to about
//! 4.8 (the quantizer's levels, 8.8):
//!
//! - teacher-forced (each step fed the reference's previous patch): the patches
//!   `1.3e-5` (take A) and `2.6e-5` (take B), the stop logits `2.6e-7`;
//! - free-running: the patches `4.8e-5` (take A) and `3.3e-5` (take B, not
//!   growing over its 34 patches); the levels `1.3e-4` and `2.0e-4`, an order
//!   past the teacher-forced steps' (`1.3e-5`), as each patch's gap feeds the
//!   next step. The level nearest a rounding boundary is `1.7e-2` from it in
//!   take A and `1.2e-3` in take B (patch 25), about 6 times take B's largest
//!   level gap (derived) and off by nothing itself: no level rounds otherwise
//!   than the reference's, which the free run asserts;
//! - the batch: row 0 is take A within its free run's gap, row 1 the
//!   reference's row 1 within `6.7e-6` over its 13 patches (alone, it runs on
//!   to the take's cap, 21, its stop never counting); each row is its own
//!   one-row take with no gap, over the patches the batch kept.

use alloc::{
    format,
    string::String,
    vec::Vec,
};

use burn::Tensor;
use serial_test::serial;

use crate::{
    kits::{
        speech::tts::voxcpm::{
            VoxCpmPromptConfig,
            VoxCpmTake,
            VoxCpmTakeConfig,
            VoxCpmTakeRow,
            blocks::VoxCpmModel,
            caramel_tone,
            testing::VoxCpmToy,
        },
        support::tokens::BunsenTokenizer,
    },
    support::testing::{
        TOY,
        assert_io_close_within,
        guarded_performance_device,
        tensor_to_vec_as,
        testdata,
    },
};

/// A take: its fixture name, voice, text, tone and flow steps.
struct Take {
    name: &'static str,
    voice: &'static str,
    text: &'static str,
    tone: &'static str,
    steps: usize,
}

/// The fixture's takes.
const TAKES: [Take; 2] = [
    Take {
        name: "take_a",
        voice: "caramel-2-female",
        text: "Hello, this is a toy test of the voice.",
        tone: "happy",
        steps: 16,
    },
    Take {
        name: "take_b",
        voice: "caramel-2-male",
        text: "hello world.",
        tone: "normal",
        steps: 7,
    },
];

/// The fixture's prompt cases: name, text, and tone (a release name or free
/// text).
const PROMPTS: [(&str, &str, Option<&str>); 8] = [
    ("plain", "hello world.", None),
    ("whitespace", "  hello \n\t world   .  ", None),
    ("tone_release", "hello world.", Some("happy")),
    (
        "tone_free",
        "hello world.",
        Some("speak slowly and clearly"),
    ),
    ("pauses", "hello <p:200> world<p:500>.<p:900>toy", None),
    ("tag_alone", "<p:500>", None),
    ("tone_pause", "hello<p:200>world", Some("happy")),
    ("undeclared", "hello <p:300> world.", None),
];

/// The toy's tokenizer.
fn tokenizer() -> BunsenTokenizer {
    BunsenTokenizer::from_file(&testdata!("voxcpm").join("toy.tokenizer.json"))
        .expect("read the toy tokenizer")
}

/// An int io tensor as ids.
fn ids(
    toy: &VoxCpmToy,
    key: &str,
) -> Vec<i64> {
    toy.io.usizes(key).into_iter().map(|id| id as i64).collect()
}

/// The release's take settings at `steps` flow steps.
fn take_config(steps: usize) -> VoxCpmTakeConfig {
    let mut flow = VoxCpmTakeConfig::CARAMEL_FLOW;
    flow.steps = steps;
    VoxCpmTakeConfig::new().with_flow(flow)
}

/// The take's prompt, checked against the reference's ids, started over its
/// voice with `noise`.
fn start(
    toy: &VoxCpmToy,
    model: &VoxCpmModel,
    take: &Take,
    noise: Tensor<4>,
) -> VoxCpmTake {
    let prompt = VoxCpmPromptConfig::caramel()
        .ids(&tokenizer(), take.text, caramel_tone(take.tone))
        .expect("the take's prompt");
    assert_eq!(
        prompt,
        ids(toy, &format!("{}.ids", take.name)),
        "{}",
        take.name
    );
    VoxCpmTake::try_start(
        model,
        &take_config(take.steps),
        &prompt,
        &toy.voice(take.voice),
        noise,
    )
    .expect("start the take")
}

/// The largest gap of each kind, over every case.
#[derive(Default)]
struct Gaps(Vec<(String, f32)>);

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
        match self.0.iter_mut().find(|(k, _)| k == kind) {
            Some((_, max)) => *max = max.max(gap),
            None => self.0.push((kind.into(), gap)),
        }
    }

    /// Prints each kind's largest gap.
    fn report(&self) {
        for (kind, gap) in &self.0 {
            eprintln!("largest {kind} gap: {gap:.2e}");
        }
    }
}

/// `CaramelTokenizer.encode` and the audio start, for the 8 prompt cases:
/// plain text, whitespace runs, a release tone, a free-text tone, the pause
/// tags, a tag alone, a tone with a tag, and an undeclared tag.
#[test]
#[serial]
fn test_toy_prompts() {
    let (device, _memory) = guarded_performance_device();
    let toy = VoxCpmToy::load(testdata!("voxcpm"), &device);
    let tokenizer = tokenizer();
    let prompt = VoxCpmPromptConfig::caramel();
    for (case, text, tone) in PROMPTS {
        let instruction = tone.map(|tone| caramel_tone(tone).unwrap_or(tone));
        assert_eq!(
            prompt.ids(&tokenizer, text, instruction).unwrap(),
            ids(&toy, &format!("prompt.{case}.ids")),
            "{case}"
        );
    }
}

/// Both takes free-running from their noise: every patch, the stop head's
/// choice at each, the quantizer's levels (every level rounding as the
/// reference's), the take's length and its ending.
#[test]
#[serial]
fn test_toy_takes_free_run() {
    let (device, _memory) = guarded_performance_device();
    let toy = VoxCpmToy::load(testdata!("voxcpm"), &device);
    let model = toy.model();
    let io = &toy.io;
    let mut gaps = Gaps::default();
    for take in &TAKES {
        let name = take.name;
        let key = |k: &str| format!("{name}.{k}");
        let expected = io.io::<3>(&key("steps.patches"));
        let levels = io.io::<2>(&key("steps.levels"));
        let stops = io.usizes(&key("steps.stop"));
        let mut run = start(&toy, &model, take, io.io(&key("noise")));
        // The level nearest a rounding boundary (its distance, its step and
        // channel, the gap there), and the largest level gap.
        let mut closest = (f32::INFINITY, 0, 0, 0f32);
        let mut level_gap = 0f32;
        while !run.is_done() {
            let step = run.step(&model);
            let i = step.index;
            let what = |k: &str| format!("{name} free run patch {i} {k}");
            let argmax = step.stop_logits.clone().argmax(1).into_scalar::<i64>() as usize;
            assert_eq!(argmax, stops[i], "{}", what("stop"));
            gaps.check(
                "free patch",
                what("patch"),
                step.patch.clone(),
                expected.clone().narrow(0, i, 1),
            );
            let ours =
                tensor_to_vec_as::<f32, _>(&model.backbone.fsq.levels(step.backbone.base_hidden));
            let theirs = tensor_to_vec_as::<f32, _>(&levels.clone().narrow(0, i, 1));
            for (c, (a, e)) in ours.iter().zip(&theirs).enumerate() {
                assert_eq!(
                    a.round_ties_even(),
                    e.round_ties_even(),
                    "{}",
                    what("level")
                );
                let distance = (e - e.floor() - 0.5).abs();
                if distance < closest.0 {
                    closest = (distance, i, c, (a - e).abs());
                }
                level_gap = level_gap.max((a - e).abs());
            }
        }
        let rows = run.finish();
        let [VoxCpmTakeRow { patches, stopped }] = &rows[..] else {
            panic!("{name}: one row");
        };
        assert_eq!(patches.dims()[0], expected.dims()[0], "{name}: patches");
        assert_eq!(*stopped, name == "take_a", "{name}: ended by its stop");
        let (distance, i, c, gap) = closest;
        eprintln!(
            "{name}: the closest level to a rounding boundary is {distance:.2e} from it \
             (patch {i}, channel {c}; off by {gap:.2e} there); the largest level gap \
             {level_gap:.2e}"
        );
    }
    gaps.report();
}

/// Both takes teacher-forced: each patch solved from the reference's state
/// (each step fed the reference's previous patch), and the stop logits and
/// the stop rule at each.
#[test]
#[serial]
fn test_toy_takes_teacher_forced() {
    let (device, _memory) = guarded_performance_device();
    let toy = VoxCpmToy::load(testdata!("voxcpm"), &device);
    let model = toy.model();
    let io = &toy.io;
    let mut gaps = Gaps::default();
    for take in &TAKES {
        let name = take.name;
        let key = |k: &str| format!("{name}.{k}");
        let expected = io.io::<3>(&key("steps.patches"));
        let logits = io.io::<2>(&key("steps.stop_logits"));
        let stops = io.usizes(&key("steps.stop"));
        let mut run = start(&toy, &model, take, io.io(&key("noise")));
        for (i, &stop) in stops.iter().enumerate() {
            let what = |k: &str| format!("{name} step {i} {k}");
            let theirs = expected.clone().narrow(0, i, 1);
            gaps.check("patch", what("patch"), run.patch(&model), theirs.clone());
            let step = run.advance(&model, theirs);
            gaps.check(
                "stop_logits",
                what("stop_logits"),
                step.stop_logits.clone(),
                logits.clone().narrow(0, i, 1),
            );
            let argmax = step.stop_logits.argmax(1).into_scalar::<i64>() as usize;
            assert_eq!(argmax, stop, "{}", what("stop"));
            assert_eq!(step.kept, [true], "{}", what("kept"));
            assert_eq!(
                step.ended,
                [stop == 1 && i > 2],
                "{}",
                what("the stop rule")
            );
        }
        assert!(run.is_done(), "{name}: done after its patches");
        assert_eq!(run.lengths(), [stops.len()], "{name}");
    }
    // Take B's stop at patch 0 is under the minimum.
    assert_eq!(io.usizes("take_b.steps.stop")[0], 1);
    gaps.report();
}

/// Both takes free-running under their prebuilt rotary tables
/// ([`VoxCpmTake::dit_rotary`], [`VoxCpmTake::encoder_rotary`]) are the
/// takes that build them at every call, bit for bit: at each step, the patch
/// is the solve of a field that builds its own, and the local encoder's row
/// of it is the row that builds its own.
#[test]
#[serial]
fn test_toy_takes_prebuilt_rotary() {
    let (device, _memory) = guarded_performance_device();
    let toy = VoxCpmToy::load(testdata!("voxcpm"), &device);
    let model = toy.model();
    let io = &toy.io;
    for take in &TAKES {
        let mut run = start(&toy, &model, take, io.io(&format!("{}.noise", take.name)));
        while !run.is_done() {
            let i = run.index();
            let what = format!("{} patch {i}", take.name);
            let mut field = model.local_dit.field(
                model.backbone.mu(&run.state),
                run.cond.clone(),
                run.time_table.clone(),
            );
            let x0 = run.noise.clone().narrow(0, i, 1).squeeze_dim::<3>(0);
            let general = run.plan.solve(x0, &mut field);
            let patch = run.patch(&model);
            assert_eq!(
                patch.to_data(),
                general.into_data(),
                "{what}: the patch, bit for bit"
            );
            let patches = patch.clone().unsqueeze_dim::<4>(1);
            model
                .local_encoder
                .forward_with(patches.clone(), &run.encoder_rotary)
                .into_data()
                .assert_eq(&model.local_encoder.forward(patches).into_data(), true);
            run.advance(&model, patch);
        }
    }
}

/// Take A's request at best of 2, one batch of two rows of noise: row 0 is
/// take A, row 1 the reference's row 1, cut where the reference's runaway
/// cap cut it (13 patches, unstopped), and each row is its own one-row take
/// over the patches the batch kept. Without the runaway cap, row 1 runs on to
/// the take's cap.
#[test]
#[serial]
fn test_toy_two_rows() {
    let (device, _memory) = guarded_performance_device();
    let toy = VoxCpmToy::load(testdata!("voxcpm"), &device);
    let model = toy.model();
    let io = &toy.io;
    let take = &TAKES[0];
    let noise = io.io::<4>("batch2.noise");
    assert_eq!(
        tensor_to_vec_as::<f32, _>(&noise.clone().narrow(1, 0, 1)),
        tensor_to_vec_as::<f32, _>(&io.io::<4>("take_a.noise")),
        "row 0's noise is take A's"
    );
    let rows = start(&toy, &model, take, noise.clone()).run(&model);
    assert_eq!(rows.len(), 2);
    let mut gaps = Gaps::default();

    let take_a = io.io::<3>("take_a.steps.patches");
    assert!(rows[0].stopped);
    gaps.check(
        "reference",
        "row 0 vs take A".into(),
        rows[0].patches.clone(),
        take_a,
    );
    let row1 = io.io::<3>("batch2.patches.1");
    let kept = row1.dims()[0];
    assert_eq!(kept, 13);
    assert_eq!(io.usizes("batch2.done"), [1, 0]);
    assert_eq!(rows[1].patches.dims()[0], kept, "the runaway cap");
    assert!(!rows[1].stopped);
    gaps.check(
        "reference",
        format!("row 1's {kept} patches"),
        rows[1].patches.clone(),
        row1,
    );

    for (r, row) in rows.iter().enumerate() {
        let alone = start(&toy, &model, take, noise.clone().narrow(1, r, 1)).run(&model);
        assert_eq!(alone[0].stopped, row.stopped, "row {r}: its ending");
        let n = row.patches.dims()[0];
        gaps.check(
            "one-row take",
            format!("row {r} vs its one-row take"),
            row.patches.clone(),
            alone[0].patches.clone().narrow(0, 0, n),
        );
    }

    let prompt = ids(&toy, &format!("{}.ids", take.name));
    let config = take_config(take.steps).with_runaway(None);
    let rows = VoxCpmTake::try_start(&model, &config, &prompt, &toy.voice(take.voice), noise)
        .unwrap()
        .run(&model);
    assert_eq!(
        rows[1].patches.dims()[0],
        21,
        "no runaway cap: the take's cap"
    );
    gaps.report();
}

/// A take refuses noise of another count of patches than its cap.
#[test]
#[serial]
fn test_toy_noise_is_the_cap() {
    let (device, _memory) = guarded_performance_device();
    let toy = VoxCpmToy::load(testdata!("voxcpm"), &device);
    let model = toy.model();
    let prompt: Vec<i64> = ids(&toy, "take_b.ids");
    let noise = toy.io.io::<4>("take_b.noise").narrow(0, 0, 33);
    let err = VoxCpmTake::try_start(
        &model,
        &VoxCpmTakeConfig::new(),
        &prompt,
        &toy.voice("caramel-2-male"),
        noise,
    )
    .unwrap_err();
    assert!(err.to_string().contains("cap, 34"), "{err}");
}
