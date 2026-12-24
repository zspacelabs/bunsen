//! [`VoxCpmTake`]: a prompt's patches, generated one at a time.

use alloc::{
    vec,
    vec::Vec,
};

use burn::{
    Tensor,
    config::Config,
    module::Module,
    prelude::{
        Int,
        TensorData,
    },
    tensor::DType,
};

use super::{
    VoxCpmVoice,
    blocks::{
        VoxCpmBackbone,
        VoxCpmBackboneState,
        VoxCpmBackboneStep,
        VoxCpmModel,
        VoxCpmModelMeta,
    },
};
use crate::{
    blocks::transformers::embedding::RotarySet,
    burner::tensor::Widening,
    errors::{
        BunsenResult,
        ConstraintError,
    },
    ops::{
        flow::{
            EulerFlowConfig,
            EulerFlowPlan,
            FlowGuidance,
            FlowTimeSchedule,
            GuidanceWeightSchedule,
        },
        transformers::attention::KVCacheStorage,
    },
};

/// A take's policy: each patch's flow solve, the stop rule, the patch cap,
/// the runaway cap over several rows, the caches' storage, and the rows a
/// take is chosen from. The defaults are Caramel-2's release (caramel.py's
/// `generate`).
#[derive(Config, Debug)]
pub struct VoxCpmTakeConfig {
    /// Each patch's flow solve, from its noise to the patch.
    #[config(default = "VoxCpmTakeConfig::CARAMEL_FLOW")]
    pub flow: EulerFlowConfig,

    /// The stop rule's minimum: a row's stop counts at patch `i` only for
    /// `i > min_len` (0-based), so a row is at least `min_len + 2` patches.
    #[config(default = 2)]
    pub min_len: usize,

    /// The most patches a take has, whatever its text.
    #[config(default = 4096)]
    pub max_patches: usize,

    /// The patches a take's text allows per id, past the first:
    /// `patches_per_id · (ids - 1) + extra_patches`.
    #[config(default = 6)]
    pub patches_per_id: usize,

    /// The patches a take's text allows beyond
    /// [`patches_per_id`](Self::patches_per_id)'s.
    #[config(default = 10)]
    pub extra_patches: usize,

    /// The cap a take of several rows takes once half of them have stopped
    /// ([`VoxCpmRunawayCap`]); `None`, none (every row runs to its stop or
    /// the take's cap). A take of one row ends at its stop either way.
    #[config(default = "Some(VoxCpmRunawayCap::RELEASE)")]
    pub runaway: Option<VoxCpmRunawayCap>,

    /// The language models' caches' storage.
    #[config(default = "KVCacheStorage::Auto")]
    pub storage: KVCacheStorage,

    /// The candidates a take is chosen from, 1 to
    /// [`MAX_BEST_OF`](Self::MAX_BEST_OF): that many rows of noise in one
    /// batch (row `k` drawn from the take's seed plus `k`), each rendered and
    /// scored, the best kept. 1 is the raw first candidate, unscored. The
    /// release's is 4.
    ///
    /// Read by the engine
    /// ([`VoxCpmEngine`](crate::kits::speech::tts::voxcpm::driver::VoxCpmEngine)),
    /// which draws the rows and chooses among them
    /// ([`CaramelBestOfScorer`](crate::kits::speech::tts::voxcpm::driver::CaramelBestOfScorer));
    /// a [`VoxCpmTake`] runs the rows it is given.
    #[config(default = 4)]
    pub best_of: usize,
}

/// caramel.py's runaway cap over a take of several rows (`_patches_batch`):
/// once at least half of the rows (rounded up) have stopped, the take ends
/// at `⌊median · factor⌋ + extra` patches, the median over the stopped rows'
/// lengths, recomputed as more rows stop; never past the take's own cap. A
/// row it cuts keeps every patch so far, its stop not counted.
///
/// A take of one row never meets it: the row's stop ends the take.
#[derive(Config, Copy, Debug, PartialEq)]
pub struct VoxCpmRunawayCap {
    /// The median length's factor.
    #[config(default = 1.35)]
    pub factor: f64,

    /// The patches past the factor's.
    #[config(default = 4)]
    pub extra: usize,
}

impl VoxCpmRunawayCap {
    /// The release's: `int(median · 1.35) + 4`.
    pub const RELEASE: Self = Self {
        factor: 1.35,
        extra: 4,
    };

    /// The cap of a take of `rows` rows whose stopped rows have `stopped`
    /// patches each; `None` while fewer than half of the rows (rounded up)
    /// have stopped.
    ///
    /// The median is numpy's: the middle length, or the mean of the middle
    /// two.
    pub fn cap(
        &self,
        rows: usize,
        stopped: &[usize],
    ) -> Option<usize> {
        if stopped.is_empty() || stopped.len() < rows.div_ceil(2) {
            return None;
        }
        let mut lengths = stopped.to_vec();
        lengths.sort_unstable();
        let n = lengths.len();
        let median = if n % 2 == 1 {
            lengths[n / 2] as f64
        } else {
            (lengths[n / 2 - 1] + lengths[n / 2]) as f64 / 2.0
        };
        Some((median * self.factor) as usize + self.extra)
    }
}

/// A take's size: the positions before the first patch, the cap on its
/// patches, and the positions its caches hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VoxCpmTakeShape {
    /// The positions before the first patch: the voice's prefix and the
    /// prompt.
    pub prefix: usize,

    /// The most patches the take has: the rows of its noise.
    pub cap: usize,

    /// The positions its caches hold, `prefix + cap`.
    pub positions: usize,
}

impl VoxCpmTakeConfig {
    /// Caramel-2's flow: 16 steps, sway 1, CFG-Zero* (one zero-init step),
    /// the `cosine125_180` weights, combined in f32.
    pub const CARAMEL_FLOW: EulerFlowConfig = EulerFlowConfig {
        steps: 16,
        schedule: FlowTimeSchedule::Sway { coef: 1.0 },
        guidance: FlowGuidance::CFG_ZERO_STAR,
        weights: GuidanceWeightSchedule::COSINE125_180,
        combine_widening: Widening::F32,
    };
    /// The most candidates a take is chosen from
    /// ([`best_of`](Self::best_of)): the release's batch bound.
    pub const MAX_BEST_OF: usize = 4;

    /// [`best_of`](Self::best_of), checked.
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for 0, or
    /// more than [`MAX_BEST_OF`](Self::MAX_BEST_OF).
    pub fn try_best_of(&self) -> BunsenResult<usize> {
        Self::try_rows(self.best_of, "best_of")
    }

    /// `rows` candidates, checked: 1 to [`MAX_BEST_OF`](Self::MAX_BEST_OF).
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), naming
    /// `what`, otherwise.
    pub fn try_rows(
        rows: usize,
        what: &'static str,
    ) -> BunsenResult<usize> {
        if (1..=Self::MAX_BEST_OF).contains(&rows) {
            Ok(rows)
        } else {
            Err(ConstraintError::out_of_range(
                "VoxCpmTakeConfig",
                what,
                rows,
                format_args!("1..={}", Self::MAX_BEST_OF),
            )
            .into())
        }
    }

    /// The size of a take of `ids` prompt ids over a voice prefix of
    /// `voice` positions, in caches of at most `max_length` positions.
    ///
    /// The cap is `min(max_patches, patches_per_id · (ids - 1) +
    /// extra_patches)`, then at most `max_length - prefix - 1` (at least 1).
    /// That is caramel.py's rule: its caches round `prefix + cap + 4` up to a
    /// power of two from 512, at most `max_length`, and bound the cap by
    /// `cache - prefix - 1`, a bound that binds only where the cache is
    /// `max_length`. The caches here hold the take's positions exactly.
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for no
    /// ids, or a prefix that leaves no position for a patch.
    pub fn try_shape(
        &self,
        ids: usize,
        voice: usize,
        max_length: usize,
    ) -> BunsenResult<VoxCpmTakeShape> {
        const OWNER: &str = "VoxCpmTakeConfig::try_shape";
        if ids == 0 {
            return Err(ConstraintError::zero_or_empty(OWNER, "ids").into());
        }
        let prefix = voice + ids;
        if prefix >= max_length {
            return Err(ConstraintError::out_of_range(
                OWNER,
                "voice + ids",
                prefix,
                format_args!("< max_length ({max_length})"),
            )
            .into());
        }
        let by_text = self.patches_per_id * (ids - 1) + self.extra_patches;
        let cap = self
            .max_patches
            .min(by_text)
            .min((max_length - prefix - 1).max(1));
        Ok(VoxCpmTakeShape {
            prefix,
            cap,
            positions: prefix + cap,
        })
    }
}

/// What a [`VoxCpmTake`] step made, beside the state it advanced.
#[derive(Module, Debug)]
pub struct VoxCpmTakeStep {
    /// The patch's index in the take.
    pub index: usize,

    /// `[B, P, F]`: each row's patch.
    pub patch: Tensor<3>,

    /// `[B, 2]`: the stop logits that went with the patch (from the state
    /// that conditioned it); logit 1 is the stop.
    pub stop_logits: Tensor<2>,

    /// The language models' step over the patch.
    pub backbone: VoxCpmBackboneStep,

    /// Whether the patch is each row's: the row had not ended before it.
    #[module(skip)]
    pub kept: Vec<bool>,

    /// Whether each row ended at the patch: its stop counted.
    #[module(skip)]
    pub ended: Vec<bool>,
}

/// One row of a finished take.
#[derive(Module, Debug)]
pub struct VoxCpmTakeRow {
    /// `[N, P, F]`: the row's patches.
    pub patches: Tensor<3>,

    /// Whether its stop ended it; otherwise the take's cap or its runaway
    /// cap did, or the take was finished early.
    #[module(skip)]
    pub stopped: bool,
}

/// A take in progress over a [`VoxCpmModel`]: the language models' state,
/// the previous patch, the noise, and each row's patches so far.
///
/// A take starts from the prompt's ids over a voice's key/value prefixes
/// ([`VoxCpmBackbone::prefill`](super::blocks::VoxCpmBackbone::prefill)),
/// each row reading the same prompt. Each step then:
///
/// 1. reads the stop logits from the language models' state (the one that
///    conditions the patch);
/// 2. solves the patch from the step's noise, conditioned on the state (`mu`)
///    and the previous patch (zeros before the first), through the local
///    diffusion transformer
///    ([`VoxCpmLocalDit::field`](super::blocks::VoxCpmLocalDit::field)) and
///    [`ops::flow`](crate::ops::flow), under the [config](VoxCpmTakeConfig)'s
///    flow;
/// 3. feeds the patch back: its local encoder row through one step of the
///    language models
///    ([`VoxCpmBackbone::step`](super::blocks::VoxCpmBackbone::step)).
///
/// A row ends after the first patch past the
/// [minimum](VoxCpmTakeConfig::min_len) whose stop logits choose the stop; a
/// take ends when every row has, at its cap, or at the
/// [runaway cap](VoxCpmRunawayCap) once half of its rows have ended. Rows
/// that ended keep running with the rest, their patches no longer theirs.
///
/// The noise is the caller's, every patch's drawn up front (`[cap, B, P,
/// F]`, [`VoxCpmTakeShape::cap`]), so a take is reproducible from it.
///
/// The local stacks' rotary tables are built once, at the start, for the
/// lengths every patch's stacks read
/// ([`dit_rotary`](Self::dit_rotary), [`encoder_rotary`](Self::encoder_rotary)).
///
/// Started by [`try_start`](Self::try_start); stepped by
/// [`step`](Self::step), or, to feed back a patch other than the one it
/// solves (teacher forcing), by [`patch`](Self::patch) and
/// [`advance`](Self::advance); run to its end by [`run`](Self::run).
///
/// A `Module` over its tensors: moved with `to_device`, never recorded.
#[derive(Module, Debug)]
pub struct VoxCpmTake {
    /// The language models' caches and last hidden states.
    pub state: VoxCpmBackboneState,

    /// `[B, P, F]`: the previous patch, zeros before the first.
    pub cond: Tensor<3>,

    /// `[cap, B, P, F]`: each patch's noise.
    pub noise: Tensor<4>,

    /// `[S, H_dit]`: the flow's time conditions, by step.
    pub time_table: Tensor<2>,

    /// The local diffusion transformer's rotary tables over a velocity's
    /// sequence: `mu`, the time row, the condition patch and the state
    /// ([`VoxCpmLocalDit::rotary`](super::blocks::VoxCpmLocalDit::rotary)).
    pub dit_rotary: RotarySet,

    /// The local encoder's rotary tables over a patch and its token
    /// ([`VoxCpmLocalEncoder::rotary`](super::blocks::VoxCpmLocalEncoder::rotary)).
    pub encoder_rotary: RotarySet,

    /// `[B, P, F]` each: the patches so far.
    pub patches: Vec<Tensor<3>>,

    /// The flow solve of each patch.
    #[module(skip)]
    pub plan: EulerFlowPlan,

    /// The stop rule's minimum.
    #[module(skip)]
    pub min_len: usize,

    /// The runaway cap over the rows.
    #[module(skip)]
    pub runaway: Option<VoxCpmRunawayCap>,

    /// Each row's patch count, once its stop counted.
    #[module(skip)]
    pub lengths: Vec<Option<usize>>,
}

impl VoxCpmTake {
    /// A take of the prompt `ids` over a voice's prefixes, one row per row of
    /// `noise`: the prefill, in caches of the take's positions
    /// ([`VoxCpmTakeConfig::try_shape`]).
    ///
    /// # Arguments
    /// - `model` - the model.
    /// - `config` - the take's policy.
    /// - `ids` - the prompt's ids ([`VoxCpmPromptConfig::ids`]).
    /// - `voice` - the voice: its language models' prefixes, of one row or `B`,
    ///   of one length (its reference latent unread).
    /// - `noise` - `[cap, B, P, F]`: each patch's noise, `cap` the take's; cast
    ///   to the model's dtype.
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) as
    /// [`try_shape`](VoxCpmTakeConfig::try_shape), or for noise of another
    /// count of patches than the cap; as the flow's plan.
    ///
    /// # Panics
    /// If the noise's patches are not the model's `[P, F]`, or a prefix does
    /// not fit its model.
    ///
    /// [`VoxCpmPromptConfig::ids`]: super::VoxCpmPromptConfig::ids
    pub fn try_start(
        model: &VoxCpmModel,
        config: &VoxCpmTakeConfig,
        ids: &[i64],
        voice: &VoxCpmVoice,
        noise: Tensor<4>,
    ) -> BunsenResult<Self> {
        let shape = config.try_shape(ids.len(), voice.len(), model.max_length())?;
        let [cap, b] = crate::contracts::unpack_shape_contract!(
            ["cap", "B", "P", "F"],
            &noise.dims(),
            &["cap", "B"],
            &[("P", model.patch_size()), ("F", model.feat_dim())]
        );
        if cap != shape.cap {
            return Err(ConstraintError::out_of_range(
                "VoxCpmTake::try_start",
                "noise",
                format_args!("{cap} patches"),
                format_args!("the take's cap, {}", shape.cap),
            )
            .into());
        }
        let plan = config.flow.try_plan()?;
        let device = noise.device();
        let dtype: DType = model.local_dit.in_proj.weight.val().dtype();
        let rows: Vec<i64> = (0..b).flat_map(|_| ids.iter().copied()).collect();
        let ids = Tensor::<2, Int>::from_data(TensorData::new(rows, [b, ids.len()]), &device);
        let state = model
            .backbone
            .prefill(
                ids,
                &voice.base,
                &voice.residual,
                shape.positions,
                config.storage,
            )
            .state;
        let noise = noise.cast(dtype);
        let cond = noise
            .clone()
            .narrow(0, 0, 1)
            .squeeze_dim::<3>(0)
            .zeros_like();
        let p = model.patch_size();
        Ok(Self {
            state,
            cond,
            noise,
            time_table: model.local_dit.time_table(&plan),
            dit_rotary: model
                .local_dit
                .rotary(VoxCpmBackbone::MU_ROWS, p, p, &device),
            encoder_rotary: model.local_encoder.rotary(p, &device),
            patches: Vec::new(),
            plan,
            min_len: config.min_len,
            runaway: config.runaway,
            lengths: vec![None; b],
        })
    }

    /// The rows, `B`.
    pub fn rows(&self) -> usize {
        self.lengths.len()
    }

    /// The cap: the most patches the take has.
    pub fn cap(&self) -> usize {
        self.noise.dims()[0]
    }

    /// The index of the next patch: the patches so far.
    pub fn index(&self) -> usize {
        self.patches.len()
    }

    /// The runaway cap the rows' stops have set so far
    /// ([`VoxCpmTakeConfig::runaway`]), at most the take's cap; `None` before
    /// half of the rows have stopped, or without one.
    pub fn runaway_cap(&self) -> Option<usize> {
        let stopped: Vec<usize> = self.lengths.iter().flatten().copied().collect();
        self.runaway?
            .cap(self.rows(), &stopped)
            .map(|cap| cap.min(self.cap()))
    }

    /// Whether the take has ended: every row's stop counted, the cap is
    /// reached, or the runaway cap is.
    pub fn is_done(&self) -> bool {
        self.index() >= self.cap()
            || self.lengths.iter().all(Option::is_some)
            || self.runaway_cap().is_some_and(|cap| self.index() >= cap)
    }

    /// Each row's patches so far: its count once its stop counted, else every
    /// patch.
    pub fn lengths(&self) -> Vec<usize> {
        self.lengths
            .iter()
            .map(|n| n.unwrap_or(self.index()))
            .collect()
    }

    /// The next patch, solved from its noise, conditioned on the state and
    /// the previous patch; the take is not advanced.
    ///
    /// # Returns
    /// `[B, P, F]`.
    ///
    /// # Panics
    /// If the take is at its cap.
    pub fn patch(
        &self,
        model: &VoxCpmModel,
    ) -> Tensor<3> {
        let i = self.index();
        assert!(i < self.cap(), "VoxCpmTake::patch: the take is at its cap");
        let mut field = model
            .local_dit
            .field(
                model.backbone.mu(&self.state),
                self.cond.clone(),
                self.time_table.clone(),
            )
            .with_rotary(&self.dit_rotary);
        let x0 = self.noise.clone().narrow(0, i, 1).squeeze_dim::<3>(0);
        self.plan.solve(x0, &mut field)
    }

    /// Takes `patch` as the next patch: the stop logits from the state that
    /// conditioned it, each row's stop rule, and the patch fed back through
    /// the local encoder and one step of the language models.
    ///
    /// # Arguments
    /// - `model` - the model.
    /// - `patch` - `[B, P, F]`: the patch ([`patch`](Self::patch)'s, or
    ///   another).
    ///
    /// # Panics
    /// If the take is at its cap, or the patch is not `[B, P, F]`.
    pub fn advance(
        &mut self,
        model: &VoxCpmModel,
        patch: Tensor<3>,
    ) -> VoxCpmTakeStep {
        let index = self.index();
        assert!(
            index < self.cap(),
            "VoxCpmTake::advance: the take is at its cap"
        );
        crate::contracts::assert_shape_contract!(
            ["B", "P", "F"],
            &patch.dims(),
            &[
                ("B", self.rows()),
                ("P", model.patch_size()),
                ("F", model.feat_dim())
            ]
        );
        let stop_logits = model.backbone.stop_logits(self.state.lm_hidden.clone());
        let stops: Vec<bool> = stop_logits
            .clone()
            .argmax(1)
            .into_data()
            .iter::<i64>()
            .map(|choice| choice == 1)
            .collect();
        let kept: Vec<bool> = self.lengths.iter().map(Option::is_none).collect();
        let ended: Vec<bool> = kept
            .iter()
            .zip(&stops)
            .map(|(&kept, &stop)| kept && stop && index > self.min_len)
            .collect();
        for (length, &ended) in self.lengths.iter_mut().zip(&ended) {
            if ended {
                *length = Some(index + 1);
            }
        }

        let row = model
            .local_encoder
            .forward_with(patch.clone().unsqueeze_dim::<4>(1), &self.encoder_rotary)
            .squeeze_dim::<2>(1);
        let backbone = model.backbone.step(&mut self.state, row);
        self.cond = patch.clone();
        self.patches.push(patch.clone());
        VoxCpmTakeStep {
            index,
            patch,
            stop_logits,
            backbone,
            kept,
            ended,
        }
    }

    /// One patch: [`patch`](Self::patch), then [`advance`](Self::advance)
    /// with it.
    ///
    /// # Panics
    /// If the take is at its cap.
    pub fn step(
        &mut self,
        model: &VoxCpmModel,
    ) -> VoxCpmTakeStep {
        let patch = self.patch(model);
        self.advance(model, patch)
    }

    /// Steps until the take ends, then its rows.
    pub fn run(
        mut self,
        model: &VoxCpmModel,
    ) -> Vec<VoxCpmTakeRow> {
        while !self.is_done() {
            self.step(model);
        }
        self.finish()
    }

    /// Each row's patches so far, and whether its stop ended it.
    ///
    /// # Panics
    /// Before the first patch.
    pub fn finish(self) -> Vec<VoxCpmTakeRow> {
        assert!(!self.patches.is_empty(), "VoxCpmTake::finish: no patch yet");
        let lengths = self.lengths();
        let all = Tensor::stack::<4>(self.patches, 0);
        lengths
            .into_iter()
            .zip(&self.lengths)
            .enumerate()
            .map(|(row, (n, length))| VoxCpmTakeRow {
                patches: all
                    .clone()
                    .narrow(0, 0, n)
                    .narrow(1, row, 1)
                    .squeeze_dim::<3>(1),
                stopped: length.is_some(),
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errors::BunsenErrorCategory;

    /// The cap: the text's allowance, bounded by `max_patches` and by the
    /// caches, at least one patch; the caches hold exactly the take.
    #[test]
    fn test_shape() {
        let config = VoxCpmTakeConfig::new();
        // The toy's takes (caramel.py: cap 21 at prefix 26, cap 34 at
        // prefix 8, `max_length` 48).
        assert_eq!(
            config.try_shape(21, 5, 48).unwrap(),
            VoxCpmTakeShape {
                prefix: 26,
                cap: 21,
                positions: 47
            }
        );
        assert_eq!(config.try_shape(5, 3, 48).unwrap().cap, 34);
        // The release's: 6 · 29 + 10 = 184 (derived), well inside 8192.
        assert_eq!(config.try_shape(30, 120, 8192).unwrap().cap, 184);
        // A long text: 6 · 999 + 10 = 6004 (derived) is past 4096.
        assert_eq!(config.try_shape(1000, 100, 1 << 16).unwrap().cap, 4096);
        // One position left: one patch.
        assert_eq!(
            config.try_shape(40, 7, 48).unwrap(),
            VoxCpmTakeShape {
                prefix: 47,
                cap: 1,
                positions: 48
            }
        );
        let err = config.try_shape(41, 7, 48).unwrap_err();
        assert_eq!(err.category(), BunsenErrorCategory::Constraint);
        assert!(config.try_shape(0, 7, 48).is_err());
    }

    /// The release's runaway cap: none before half of the rows (rounded up)
    /// have stopped; then `int(median · 1.35) + 4` over the stopped
    /// lengths, numpy's median (the mean of the middle two of an even
    /// count).
    #[test]
    fn test_runaway_cap() {
        let cap = VoxCpmRunawayCap::RELEASE;
        assert_eq!(VoxCpmTakeConfig::new().runaway, Some(cap));
        // One row: its own stop.
        assert_eq!(cap.cap(1, &[]), None);
        assert_eq!(cap.cap(1, &[7]), Some(13));
        // Two rows: the toy's batch, row 0 at 7: 9.45 → 9, + 4 (derived).
        assert_eq!(cap.cap(2, &[7]), Some(13));
        // Four rows: two must stop; the median of 10 and 21 is 15.5, and
        // 15.5 · 1.35 = 20.925 → 20, + 4 = 24 (derived).
        assert_eq!(cap.cap(4, &[10]), None);
        assert_eq!(cap.cap(4, &[21, 10]), Some(24));
        // Three of four: the middle one, 12 · 1.35 = 16.2 → 16, + 4 = 20
        // (derived).
        assert_eq!(cap.cap(4, &[30, 12, 10]), Some(20));
        // Three rows: two must stop (3 / 2 rounded up).
        assert_eq!(cap.cap(3, &[10]), None);
        assert_eq!(cap.cap(3, &[10, 30]), Some(31));
    }

    /// `best_of` is checked to 1..=4, the release's 4 by default.
    #[test]
    fn test_best_of() {
        let config = VoxCpmTakeConfig::new();
        assert_eq!(config.try_best_of().unwrap(), 4);
        for n in 1..=4 {
            assert_eq!(config.clone().with_best_of(n).try_best_of().unwrap(), n);
        }
        for n in [0, 5, 64] {
            let err = config.clone().with_best_of(n).try_best_of().unwrap_err();
            assert_eq!(err.category(), BunsenErrorCategory::Constraint);
            assert!(err.to_string().contains("best_of"), "{err}");
        }
    }

    /// The caramel.py rule the shape stands for: caches of a power of two
    /// from 512 at least `prefix + cap + 4`, at most `max_length`, the cap
    /// then at most `cache - prefix - 1`; over a grid, the same caps.
    #[test]
    fn test_shape_is_the_release_rule() {
        let config = VoxCpmTakeConfig::new();
        let release = |ids: usize, voice: usize, max_length: usize| {
            let prefix = voice + ids;
            let cap = 4096.min(6 * (ids - 1) + 10);
            let mut cache = 512;
            while cache < prefix + cap + 4 {
                cache *= 2;
            }
            let cache = cache.min(max_length);
            cap.min((cache as isize - prefix as isize - 1).max(1) as usize)
        };
        for max_length in [48, 600, 1024, 8192] {
            for voice in [0, 3, 100, 500] {
                for ids in [1, 2, 5, 30, 90, 700] {
                    if voice + ids >= max_length {
                        continue;
                    }
                    assert_eq!(
                        config.try_shape(ids, voice, max_length).unwrap().cap,
                        release(ids, voice, max_length),
                        "ids {ids}, voice {voice}, max_length {max_length}"
                    );
                }
            }
        }
    }
}
