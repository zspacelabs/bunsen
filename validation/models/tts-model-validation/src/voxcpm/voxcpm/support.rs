pub(crate) use std::sync::Arc;

pub(crate) use bunsen::{
    data::formats::LoadPolicy,
    kits::{
        speech::tts::voxcpm::{
            VoxCpmConstruct,
            VoxCpmTake,
            VoxCpmTakeConfig,
            caramel_tone,
        },
        support::tokens::BunsenTokenizer,
    },
    ops::flow::{
        EulerFlowPlan,
        FlowVelocityField,
    },
    support::testing::tensor_to_vec_as,
};
pub(crate) use burn::{
    prelude::*,
    tensor::{
        DType,
        FloatDType,
    },
};

pub(crate) use super::fixtures::{
    FixtureFile,
    STEPS,
    TakeFacts,
};

/// The `test => "row"` pairs of [`ROWS`]: `voxcpm_rows!(check)` writes a
/// test of each row ([`validation_support::row_tests!`]).
#[macro_export]
macro_rules! voxcpm_rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            caramel_2 => "cloudy/caramel/caramel-2",
            caramel_2_hindi_marathi => "pratos/caramel/caramel-2-hindi-marathi",
            caramel_2_tr => "ekremcet/caramel/caramel-2-tr",
        );
    };
}
voxcpm_rows!(
    /// The family's rows, by bunsen's row name: Caramel-2 and its community
    /// fine-tunes, each with its own fixtures.
    pub const ROWS
);

/// bunsen's row for Caramel-2: the row the checks of what the fine-tunes
/// share with it byte for byte (the tokenizer's prompts, the vocoder), and
/// the torch cross-check, run on.
pub const MODEL: &str = "cloudy/caramel/caramel-2";

/// The stock voices of `row`, one of [`ROWS`], as its release names them:
/// Caramel-2's two, which its Hindi + Marathi fine-tune keeps; Caramel-2
/// TR's four, its default first.
///
/// # Panics
/// For a row not of [`ROWS`].
pub fn row_voices(row: &str) -> &'static [&'static str] {
    match row {
        "cloudy/caramel/caramel-2" | "pratos/caramel/caramel-2-hindi-marathi" => {
            &["caramel-2-female", "caramel-2-male"]
        }
        "ekremcet/caramel/caramel-2-tr" => &[
            "caramel-2-tr-female-2",
            "caramel-2-tr-male",
            "caramel-2-tr-narrator",
            "caramel-2-tr-assistant-m",
        ],
        other => panic!("{other} is not a row of {ROWS:?}"),
    }
}

#[cfg(feature = "checkpoints")]
pub use validation_support::weights_cache;

/// The row `row`, in f32 at least: what the f32 checks hold to the
/// reference's f32.
#[cfg(feature = "checkpoints")]
pub fn load_construct(
    row: &str,
    device: &Device,
) -> Arc<VoxCpmConstruct> {
    load_construct_with(row, device, LoadPolicy::min_precision(FloatDType::F32))
}

/// The row `row` under `policy`.
#[cfg(feature = "checkpoints")]
pub fn load_construct_with(
    row: &str,
    device: &Device,
    policy: LoadPolicy,
) -> Arc<VoxCpmConstruct> {
    bunsen::kits::speech::tts::voxcpm::pretrained::default_caramel_factory()
        .load_construct(row, &weights_cache(), device, policy)
        .unwrap_or_else(|e| panic!("load {row}: {e}"))
}

/// The dtype the acoustic model computes in.
pub fn model_dtype(construct: &VoxCpmConstruct) -> DType {
    construct.model.local_dit.in_proj.weight.val().dtype()
}

/// The tensor `key` of `file`, on `device`, in `dtype`.
pub fn fixture_tensor<const D: usize>(
    file: &FixtureFile,
    key: &str,
    device: &Device,
    dtype: DType,
) -> Tensor<D> {
    let shape: [usize; D] = file
        .shape(key)
        .try_into()
        .unwrap_or_else(|s| panic!("{key}: shape {s:?} is not of rank {D}"));
    Tensor::<D>::from_data(TensorData::new(file.floats(key), shape), device).cast(dtype)
}

/// A tensor's values, as `f32`.
pub fn host<const D: usize>(x: &Tensor<D>) -> Vec<f32> {
    tensor_to_vec_as::<f32, _>(&x.clone().cast(FloatDType::F32))
}

/// The largest distance of `actual` from `expected`, relative to
/// `expected`'s largest magnitude; infinite for a NaN.
///
/// # Panics
/// When the two differ in length.
pub fn relative_gap(
    actual: &[f32],
    expected: &[f32],
) -> f64 {
    assert_eq!(actual.len(), expected.len(), "the values compared");
    let scale = expected
        .iter()
        .fold(0f64, |m, &e| m.max(f64::from(e).abs()));
    let gap = absolute_gap(actual, expected);
    if scale > 0.0 { gap / scale } else { gap }
}

/// The largest distance of `actual` from `expected`; infinite for a NaN.
///
/// # Panics
/// When the two differ in length.
pub fn absolute_gap(
    actual: &[f32],
    expected: &[f32],
) -> f64 {
    assert_eq!(actual.len(), expected.len(), "the values compared");
    actual.iter().zip(expected).fold(0f64, |m, (&a, &e)| {
        let d = (f64::from(a) - f64::from(e)).abs();
        if d.is_nan() { f64::INFINITY } else { m.max(d) }
    })
}

/// How far `actual` is from the summary `name` of `file` (its `.shape`,
/// `.stride`, `.sample` and `.sums`): the sample's [`relative_gap`], and the
/// sums' largest distance relative to the reference's (the sum and absolute
/// sum against the absolute sum, the sum of squares against its own).
///
/// # Panics
/// When `shape` is not the summary's.
pub fn summary_gaps(
    actual: &[f32],
    shape: &[usize],
    file: &FixtureFile,
    name: &str,
) -> [f64; 2] {
    let at = |k: &str| format!("{name}.{k}");
    let want: Vec<usize> = file
        .ints(&at("shape"))
        .iter()
        .map(|&d| d as usize)
        .collect();
    assert_eq!(shape, want, "{name}: the shape");
    let stride = file.ints(&at("stride"))[0] as usize;
    let sample: Vec<f32> = actual.iter().step_by(stride).copied().collect();
    let sample_gap = relative_gap(&sample, &file.floats(&at("sample")));
    let sums = file.doubles(&at("sums"));
    let wide = actual.iter().map(|&x| f64::from(x));
    let got = [
        wide.clone().sum::<f64>(),
        wide.clone().map(f64::abs).sum(),
        wide.map(|x| x * x).sum(),
    ];
    let sums_gap = [
        (got[0] - sums[0]).abs() / sums[1],
        (got[1] - sums[1]).abs() / sums[1],
        (got[2] - sums[2]).abs() / sums[2],
    ]
    .into_iter()
    .fold(
        0f64,
        |m, d| if d.is_nan() { f64::INFINITY } else { m.max(d) },
    );
    [sample_gap, sums_gap]
}

/// The release's take settings at `steps` flow steps.
pub fn take_config(
    construct: &VoxCpmConstruct,
    steps: usize,
) -> VoxCpmTakeConfig {
    let mut flow = construct.take.flow;
    flow.steps = steps;
    construct.take.clone().with_flow(flow)
}

/// The take `name` of `reference`, started: its prompt laid out by bunsen and
/// held to the reference's ids, the cap held to the reference's, and the
/// reference's noise (its first [`STEPS`] rows, zeros past them, which no
/// check reaches).
pub fn start_take(
    construct: &VoxCpmConstruct,
    reference: &FixtureFile,
    name: &str,
    device: &Device,
) -> (VoxCpmTake, TakeFacts) {
    let facts = reference.take(name);
    let tokenizer =
        BunsenTokenizer::from_file(&construct.tokenizer).expect("read the row's tokenizer");
    let ids = construct
        .prompt
        .ids(&tokenizer, &facts.text, caramel_tone(&facts.tone))
        .expect("the take's prompt");
    assert_eq!(
        ids,
        reference.ints(&format!("{name}.ids")),
        "{name}: the ids"
    );
    let voice = construct
        .voices
        .get(&facts.voice)
        .unwrap_or_else(|| panic!("{name}: no voice {}", facts.voice));
    let config = take_config(construct, facts.steps);
    let shape = config
        .try_shape(ids.len(), voice.len(), construct.model.max_length)
        .expect("the take's shape");
    assert_eq!(shape.cap, facts.cap, "{name}: the cap");
    assert_eq!(shape.prefix, facts.prefix_len, "{name}: the prefix");
    let noise: Tensor<4> = fixture_tensor(reference, &format!("{name}.noise"), device, DType::F32);
    let [_, b, p, f] = noise.dims();
    let noise = Tensor::cat(
        vec![noise, Tensor::zeros([facts.cap - STEPS, b, p, f], device)],
        0,
    );
    let take = VoxCpmTake::try_start(&construct.model, &config, &ids, voice, noise)
        .expect("start the take");
    (take, facts)
}

/// How far bunsen's prefill is from the reference's, over one take.
#[derive(Clone, Debug, Default)]
pub struct PrefillReport {
    /// The largest of the hidden states' samples' and of `lm_h`'s and
    /// `res_h`'s [`relative_gap`].
    pub hidden: f64,

    /// The hidden states' sums' largest relative distance.
    pub sums: f64,
}

/// bunsen's prefill over the take `name` of `reference`: the base and residual
/// models' hidden states over the text positions, `lm_h` and `res_h`.
pub fn prefill_report(
    construct: &VoxCpmConstruct,
    reference: &FixtureFile,
    name: &str,
    device: &Device,
) -> PrefillReport {
    let facts = reference.take(name);
    let ids = reference.ints(&format!("{name}.ids"));
    let n = ids.len();
    let voice = &construct.voices[&facts.voice];
    let ids = Tensor::<2, Int>::from_data(TensorData::new(ids, [1, n]), device);
    let out = construct.model.backbone.prefill(
        ids,
        &voice.base,
        &voice.residual,
        facts.prefix_len + 1,
        construct.take.storage,
    );
    let mut report = PrefillReport::default();
    for (hidden, x) in [
        ("base_hidden", &out.base_hidden),
        ("residual_hidden", &out.residual_hidden),
    ] {
        let [sample, sums] = summary_gaps(
            &host(x),
            &x.dims(),
            reference,
            &format!("{name}.prefill.{hidden}"),
        );
        report.hidden = report.hidden.max(sample);
        report.sums = report.sums.max(sums);
    }
    let h = 2048;
    for (key, x) in [
        ("lm_h", &out.state.lm_hidden),
        ("res_h", &out.state.residual_hidden),
    ] {
        let want = reference.floats(&format!("{name}.steps.{key}"));
        report.hidden = report.hidden.max(relative_gap(&host(x), &want[..h]));
    }
    report
}

/// The distance of a level from its nearest rounding boundary (a half).
fn to_boundary(level: f32) -> f32 {
    (level - level.floor() - 0.5).abs()
}

/// How bunsen's quantizer levels round against the reference's, at one step.
#[derive(Clone, Debug, Default)]
pub struct LevelRounding {
    /// The levels within the masking distance of a rounding boundary.
    pub masked: usize,

    /// The masked levels that round otherwise than the reference's: flips.
    pub flips: usize,

    /// The levels past the masking distance that round otherwise: real
    /// disagreements.
    pub unmasked_flips: usize,
}

impl LevelRounding {
    /// `ours` against `theirs`, a level masked within `mask` of a boundary
    /// (of the reference's level).
    pub fn of(
        ours: &[f32],
        theirs: &[f32],
        mask: f64,
    ) -> Self {
        let mut r = Self::default();
        for (&a, &e) in ours.iter().zip(theirs) {
            let masked = f64::from(to_boundary(e)) <= mask;
            let flipped = a.round_ties_even() != e.round_ties_even();
            r.masked += usize::from(masked);
            r.flips += usize::from(masked && flipped);
            r.unmasked_flips += usize::from(!masked && flipped);
        }
        r
    }
}

/// How far bunsen's teacher-forced take is from the reference's, over one
/// take: each step fed the reference's patch.
///
/// What a flipped level reaches (the state after the step: `lm_h`, `res_h`,
/// and from them the next step's stop logits and `mu`) is measured twice: up
/// to the first flip (`stop_logits`, `hidden`), and over every step
/// (`stop_logits_all`, `hidden_all`). The levels themselves (the base
/// model's, fed the reference's patches) and the patch solved from the
/// reference's own `mu` are measured at every step.
#[derive(Clone, Debug, Default)]
pub struct TeacherForcedReport {
    /// The stop logits' largest [`relative_gap`], up to the first flip.
    pub stop_logits: f64,

    /// The largest relative gap of `lm_h`, `res_h` and `mu`, up to the
    /// first flip.
    pub hidden: f64,

    /// The stop logits' largest relative gap, every step.
    pub stop_logits_all: f64,

    /// The largest relative gap of `lm_h`, `res_h` and `mu`, every step.
    pub hidden_all: f64,

    /// The levels' largest absolute gap, every step.
    pub levels: f64,

    /// The patches' (from the reference's `mu`, the previous patch and the
    /// noise) largest relative gap, every step.
    pub patch: f64,

    /// The levels compared, every step.
    pub levels_compared: usize,

    /// The levels masked, every step.
    pub masked: usize,

    /// The masked levels that flipped, every step.
    pub flips: usize,

    /// The unmasked levels that flipped, every step.
    pub unmasked_flips: usize,

    /// The step of the first flip, if any.
    pub first_flip: Option<usize>,

    /// The steps whose stop disagrees with the reference's where the
    /// reference's margin is past twice the step's stop logits' gap.
    pub stop_disagreements: usize,
}

impl TeacherForcedReport {
    /// The share of the levels compared that flipped.
    pub fn flip_share(&self) -> f64 {
        (self.flips + self.unmasked_flips) as f64 / self.levels_compared as f64
    }

    /// Keeps a hidden state's `gap`, up to the first flip or past it.
    fn hidden_gap(
        &mut self,
        gap: f64,
    ) {
        self.hidden_all = self.hidden_all.max(gap);
        if self.first_flip.is_none() {
            self.hidden = self.hidden.max(gap);
        }
    }
}

/// bunsen's take `name` of `reference`, teacher-forced through its
/// [`STEPS`] steps, the levels masked within `mask` of a rounding boundary.
pub fn teacher_forced_report(
    construct: &VoxCpmConstruct,
    reference: &FixtureFile,
    name: &str,
    mask: f64,
    device: &Device,
) -> TeacherForcedReport {
    let model = &construct.model;
    let dtype = model_dtype(construct);
    let (mut take, _) = start_take(construct, reference, name, device);
    let key = |k: &str| format!("{name}.steps.{k}");
    let patches: Tensor<3> = fixture_tensor(reference, &key("patches"), device, dtype);
    let mu_ref: Tensor<3> = fixture_tensor(reference, &key("mu"), device, dtype);
    let noise: Tensor<4> = fixture_tensor(reference, &format!("{name}.noise"), device, dtype);
    let row = |k: &str, i: usize, width: usize| {
        reference.floats(&key(k))[i * width..(i + 1) * width].to_vec()
    };
    let stops = reference.ints(&key("stop"));
    let mut report = TeacherForcedReport::default();
    for (i, &stop) in stops.iter().enumerate() {
        let logits = host(&model.backbone.stop_logits(take.state.lm_hidden.clone()));
        let want = row("stop_logits", i, 2);
        let gap = relative_gap(&logits, &want);
        report.stop_logits_all = report.stop_logits_all.max(gap);
        if report.first_flip.is_none() {
            report.stop_logits = report.stop_logits.max(gap);
        }
        let ours = i64::from(logits[1] > logits[0]);
        let margin = f64::from((want[1] - want[0]).abs());
        let scale = want.iter().fold(0f64, |m, &e| m.max(f64::from(e).abs()));
        if ours != stop && margin > 2.0 * gap * scale {
            report.stop_disagreements += 1;
        }
        report.hidden_gap(relative_gap(
            &host(&model.backbone.mu(&take.state)),
            &row("mu", i, 2048),
        ));

        let mut field = model.local_dit.field(
            mu_ref.clone().narrow(0, i, 1),
            take.cond.clone(),
            take.time_table.clone(),
        );
        let x0 = noise.clone().narrow(0, i, 1).squeeze_dim::<3>(0);
        let patch = take.plan.solve(x0, &mut field);
        let theirs = patches.clone().narrow(0, i, 1);
        report.patch = report
            .patch
            .max(relative_gap(&host(&patch), &host(&theirs)));

        let step = take.advance(model, theirs);
        let levels = host(&model.backbone.fsq.levels(step.backbone.base_hidden));
        let want = row("levels", i, 512);
        report.levels = report.levels.max(absolute_gap(&levels, &want));
        let rounding = LevelRounding::of(&levels, &want, mask);
        report.levels_compared += levels.len();
        report.masked += rounding.masked;
        report.flips += rounding.flips;
        report.unmasked_flips += rounding.unmasked_flips;
        if rounding.flips + rounding.unmasked_flips > 0 && report.first_flip.is_none() {
            report.first_flip = Some(i);
        }
        report.hidden_gap(relative_gap(
            &host(&take.state.lm_hidden),
            &row("lm_h", i + 1, 2048),
        ));
        report.hidden_gap(relative_gap(
            &host(&take.state.residual_hidden),
            &row("res_h", i + 1, 2048),
        ));
    }
    report
}

/// How far bunsen's free-running take is from the reference's, over one
/// take: its own patches fed back, from the reference's noise.
///
/// Compared up to the first step whose levels round otherwise than the
/// reference's (a flip): its patch and levels are compared, the patches past
/// it are the take's own and reported only.
#[derive(Clone, Debug, Default)]
pub struct FreeRunReport {
    /// The patches' largest [`relative_gap`], up to the first flip.
    pub patch: f64,

    /// The levels' largest absolute gap, up to the first flip.
    pub levels: f64,

    /// The levels masked, up to the first flip.
    pub masked: usize,

    /// The unmasked levels that flipped, up to the first flip.
    pub unmasked_flips: usize,

    /// The step of the first flip, if any.
    pub first_flip: Option<usize>,

    /// The steps compared.
    pub compared: usize,

    /// Each step's stop, bunsen's.
    pub stops: Vec<i64>,

    /// Each step's stop, the reference's.
    pub reference_stops: Vec<i64>,
}

/// bunsen's take `name` of `reference`, free-running through its [`STEPS`]
/// steps, the levels masked within `mask` of a rounding boundary.
pub fn free_run_report(
    construct: &VoxCpmConstruct,
    reference: &FixtureFile,
    name: &str,
    mask: f64,
    device: &Device,
) -> FreeRunReport {
    let model = &construct.model;
    let (mut take, _) = start_take(construct, reference, name, device);
    let key = |k: &str| format!("{name}.steps.{k}");
    let patches = reference.floats(&key("patches"));
    let levels_ref = reference.floats(&key("levels"));
    let width = patches.len() / STEPS;
    let mut report = FreeRunReport {
        reference_stops: reference.ints(&key("stop")),
        ..Default::default()
    };
    for i in 0..STEPS {
        let step = take.step(model);
        let logits = host(&step.stop_logits);
        report.stops.push(i64::from(logits[1] > logits[0]));
        if report.first_flip.is_some() {
            continue;
        }
        report.compared += 1;
        report.patch = report.patch.max(relative_gap(
            &host(&step.patch),
            &patches[i * width..(i + 1) * width],
        ));
        let levels = host(&model.backbone.fsq.levels(step.backbone.base_hidden));
        let want = &levels_ref[i * 512..(i + 1) * 512];
        report.levels = report.levels.max(absolute_gap(&levels, want));
        let rounding = LevelRounding::of(&levels, want, mask);
        report.masked += rounding.masked;
        report.unmasked_flips += rounding.unmasked_flips;
        if rounding.flips + rounding.unmasked_flips > 0 {
            report.first_flip = Some(i);
        }
    }
    report
}

/// The local encoder on the reference's fixed patches: the output's
/// [`relative_gap`].
pub fn local_encoder_gap(
    construct: &VoxCpmConstruct,
    reference: &FixtureFile,
    device: &Device,
) -> f64 {
    let input: Tensor<4> = fixture_tensor(
        reference,
        "local_encoder.input",
        device,
        model_dtype(construct),
    );
    let out = construct.model.local_encoder.forward(input);
    relative_gap(&host(&out), &reference.floats("local_encoder.output"))
}

/// The release's flow plan at `steps`.
pub fn release_plan(
    construct: &VoxCpmConstruct,
    steps: usize,
) -> EulerFlowPlan {
    take_config(construct, steps).flow.plan()
}

/// The reference's flow case (take A's patch 1): `mu`, the condition and the
/// noise, in the model's dtype.
fn flow_case(
    construct: &VoxCpmConstruct,
    reference: &FixtureFile,
    device: &Device,
) -> [Tensor<3>; 3] {
    let dtype = model_dtype(construct);
    ["flow.mu", "flow.cond", "flow.noise"].map(|k| fixture_tensor(reference, k, device, dtype))
}

/// The local diffusion transformer's velocity at the reference's evaluated
/// steps of 16, from the solve's state there: the largest [`relative_gap`]
/// of the conditional and unconditional rows.
pub fn velocity_gap(
    construct: &VoxCpmConstruct,
    reference: &FixtureFile,
    device: &Device,
) -> f64 {
    let dit = &construct.model.local_dit;
    let dtype = model_dtype(construct);
    let plan = release_plan(construct, 16);
    let [mu, cond, _] = flow_case(construct, reference, device);
    let mut field = dit.field(mu, cond, dit.time_table(&plan));
    let xs: Tensor<4> = fixture_tensor(reference, "velocity.x", device, dtype);
    let outs = reference.floats("velocity.out");
    let width = outs.len() / 3;
    let mut gap = 0f64;
    for (k, j) in reference.ints("velocity.j").into_iter().enumerate() {
        let step = plan
            .steps()
            .find(|s| s.index == j as usize)
            .expect("an evaluated step");
        let v = field.velocity(xs.clone().narrow(0, k, 1).squeeze_dim(0), &step);
        let both = Tensor::cat(vec![v.conditional, v.unconditional.unwrap()], 0);
        gap = gap.max(relative_gap(
            &host(&both),
            &outs[k * width..(k + 1) * width],
        ));
    }
    gap
}

/// The time tables at 16 and 7 steps: the largest [`relative_gap`].
pub fn time_table_gap(
    construct: &VoxCpmConstruct,
    reference: &FixtureFile,
) -> f64 {
    let dit = &construct.model.local_dit;
    [16, 7]
        .into_iter()
        .map(|steps| {
            let table = dit.time_table(&release_plan(construct, steps));
            relative_gap(
                &host(&table),
                &reference.floats(&format!("time_table.{steps}")),
            )
        })
        .fold(0f64, f64::max)
}

/// One patch's solve from the reference's noise, `mu` and condition at
/// `steps` (16 or 7): the largest [`relative_gap`] of the state after each
/// evaluated step.
pub fn flow_patch_gap(
    construct: &VoxCpmConstruct,
    reference: &FixtureFile,
    steps: usize,
    device: &Device,
) -> f64 {
    let plan = release_plan(construct, steps);
    trajectory_gap(
        construct,
        reference,
        &plan,
        &format!("flow{steps}.trajectory"),
        device,
    )
}

/// One patch's solve under `plan` from `file`'s flow case (`flow.noise`,
/// `flow.mu`, `flow.cond`): the largest [`relative_gap`] of the state after
/// each evaluated step against `file`'s `trajectory` (one row a step).
pub fn trajectory_gap(
    construct: &VoxCpmConstruct,
    file: &FixtureFile,
    plan: &EulerFlowPlan,
    trajectory: &str,
    device: &Device,
) -> f64 {
    let dit = &construct.model.local_dit;
    let [mu, cond, noise] = flow_case(construct, file, device);
    let mut field = dit.field(mu, cond, dit.time_table(plan));
    let expected = file.floats(trajectory);
    let count = plan.step_count() - plan.first_step();
    assert_eq!(expected.len() % count, 0, "{trajectory}: the rows");
    let width = expected.len() / count;
    let mut x = noise;
    let mut gap = 0f64;
    for (k, step) in plan.steps().enumerate() {
        let v = field.velocity(x.clone(), &step);
        x = plan.advance(x, v, &step);
        gap = gap.max(relative_gap(
            &host(&x),
            &expected[k * width..(k + 1) * width],
        ));
    }
    gap
}
