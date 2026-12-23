//! [`VoxCpmConstruct`] as a [`TimedDecode`].

use alloc::vec::Vec;

use burn::{
    Tensor,
    tensor::Device,
};

use super::{
    CARAMEL_VOICES,
    VoxCpmConstruct,
    VoxCpmTake,
    VoxCpmVoice,
    blocks::{
        VoxCpmBackboneMeta,
        VoxCpmModelMeta,
    },
    driver::CARAMEL_DEFAULT_SEED,
};
use crate::{
    kits::support::timing::{
        TimedDecode,
        synthetic_ids,
    },
    ops::{
        noise::SeededNormalNoise,
        transformers::attention::KVCacheStorage,
    },
};

/// What a timed `VoxCPM` take carries: each patch's noise, what the take is
/// sized by, and the take once prefilled.
#[derive(Debug)]
pub struct VoxCpmTimedState {
    /// `[positions, B, P, F]`: a patch's noise per position the state holds,
    /// drawn from the release's seed before the prefill; the take reads the
    /// first of them, as many as its cap.
    noise: Tensor<4>,

    /// The positions the state is sized for, past the voice's prefix.
    positions: usize,

    /// The language models' caches' storage.
    storage: KVCacheStorage,

    /// The take, once prefilled.
    take: Option<VoxCpmTake>,
}

/// A take's phases, as the engine runs them ([`VoxCpmTake`]), over the
/// construct's default voice (the first of [`CARAMEL_VOICES`] it has, else
/// its first) and under its take's policy:
///
/// - the prefill: the voice's key/value prefixes written into the language
///   models' caches, then `len` synthetic prompt ids through both models, and
///   the flow's time table;
/// - a step: one patch, every row's: the patch solved from its noise by the
///   local diffusion transformer under the take's flow (Caramel-2's: 16 Euler
///   steps under CFG-Zero*), the stop logits read back to the host for the stop
///   rule, the patch's local encoder row through one step of both language
///   models.
///
/// Every call returns the stop logits after it (the ones the next patch's
/// stop rule reads), computed once more for the harness's read, so a window
/// closes on the whole step. The take is capped at the state's positions
/// past the prompt, not at its text's allowance, so a run steps as far as
/// it asks; a row's stop ends nothing (rows that stopped run on, as in a
/// take of several rows). The vocoder is not a phase: a take's patches are
/// decoded apart from its steps.
impl TimedDecode for VoxCpmConstruct {
    type State = VoxCpmTimedState;

    fn step_unit(&self) -> &'static str {
        "patch"
    }

    fn timed_state(
        &self,
        rows: usize,
        positions: usize,
        storage: KVCacheStorage,
        device: &Device,
    ) -> VoxCpmTimedState {
        let model = &self.model;
        VoxCpmTimedState {
            noise: SeededNormalNoise::tensor(
                CARAMEL_DEFAULT_SEED,
                [positions, rows, model.patch_size(), model.feat_dim()],
                device,
            ),
            positions,
            storage,
            take: None,
        }
    }

    /// # Panics
    /// For a construct without voices, or a prompt that leaves no position
    /// for a patch.
    fn timed_prefill(
        &self,
        state: &mut VoxCpmTimedState,
        _rows: usize,
        len: usize,
        device: &Device,
    ) -> Tensor<2> {
        let model = &self.model;
        let n_vocab = model.backbone.n_vocab() as i64;
        let ids: Vec<i64> = synthetic_ids(1, 0, len, device)
            .remainder_scalar(n_vocab)
            .into_data()
            .convert::<i64>()
            .try_to_vec::<i64>()
            .expect("the synthetic ids read back");
        let voice = self.timed_voice();
        let patches = state.positions.saturating_sub(len).max(1);
        let mut config = self.take.clone();
        config.max_patches = patches;
        config.extra_patches = patches;
        config.storage = state.storage;
        let shape = config
            .try_shape(len, voice.len(), model.max_length())
            .expect("a timed prompt fits the model");
        let noise = state.noise.clone().narrow(0, 0, shape.cap);
        let take =
            VoxCpmTake::try_start(model, &config, &ids, voice, noise).expect("a timed take starts");
        let logits = model.backbone.stop_logits(take.state.lm_hidden.clone());
        state.take = Some(take);
        logits
    }

    /// # Panics
    /// Before the prefill, or past the take's cap.
    fn timed_step(
        &self,
        state: &mut VoxCpmTimedState,
        _rows: usize,
        _device: &Device,
    ) -> Tensor<2> {
        let model = &self.model;
        let take = state
            .take
            .as_mut()
            .expect("a timed VoxCPM take is prefilled before it steps");
        take.step(model);
        model.backbone.stop_logits(take.state.lm_hidden.clone())
    }
}

impl VoxCpmConstruct {
    /// The voice a timed take reads: the first of [`CARAMEL_VOICES`] the
    /// construct has, else its first.
    ///
    /// # Panics
    /// For a construct without voices.
    fn timed_voice(&self) -> &VoxCpmVoice {
        CARAMEL_VOICES
            .iter()
            .find_map(|(name, _)| self.voices.get(*name))
            .or_else(|| self.voices.values().next())
            .expect("a timed VoxCPM take reads a stored voice")
    }
}

#[cfg(all(test, feature = "store"))]
mod tests {
    use alloc::vec;

    use serial_test::serial;

    use super::*;
    use crate::{
        kits::speech::tts::voxcpm::{
            VoxCpmPromptConfig,
            VoxCpmTakeConfig,
            testing::VoxCpmToy,
        },
        support::testing::{
            ROUNDING,
            assert_tensors_close,
            cpu_device,
            testdata,
        },
    };

    /// The toy Caramel-2 as a construct, under the release's take.
    fn toy_construct(device: &Device) -> VoxCpmConstruct {
        let dir = testdata!("voxcpm");
        let toy = VoxCpmToy::load(&dir, device);
        VoxCpmConstruct {
            model: toy.model(),
            model_config: toy.model_config(),
            vocoder: toy.vocoder(),
            vocoder_config: toy.vocoder_config(),
            prompt: VoxCpmPromptConfig::caramel(),
            take: VoxCpmTakeConfig::new(),
            sample_rate: toy.config.sample_rate,
            voices: toy.voices.clone(),
            tokenizer: dir.join("toy.tokenizer.json"),
        }
    }

    /// A timed take is the take: over the default voice, the synthetic
    /// prompt and the seeded noise, its patches are a [`VoxCpmTake`]'s, and
    /// each call's stop logits are the ones the take's next step reads.
    #[test]
    #[serial]
    fn test_timed_voxcpm_is_its_take() {
        let device = cpu_device();
        let construct = toy_construct(&device);
        let model = &construct.model;
        let (rows, len, steps) = (2, 3, 3);
        assert_eq!(TimedDecode::step_unit(&construct), "patch");

        let mut state = construct.timed_state(rows, len + steps + 1, KVCacheStorage::Auto, &device);
        assert!(construct.timed_encode(&mut state, rows, &device).is_none());
        let mut timed = vec![construct.timed_prefill(&mut state, rows, len, &device)];
        for _ in 0..steps {
            timed.push(construct.timed_step(&mut state, rows, &device));
        }
        let timed_take = state.take.expect("prefilled");
        assert_eq!(timed_take.cap(), steps + 1, "capped at the positions");

        let ids: Vec<i64> = synthetic_ids(1, 0, len, &device)
            .remainder_scalar(model.backbone.n_vocab() as i64)
            .into_data()
            .convert::<i64>()
            .try_to_vec::<i64>()
            .unwrap();
        let voice = &construct.voices[CARAMEL_VOICES[0].0];
        let config = VoxCpmTakeConfig::new()
            .with_max_patches(steps + 1)
            .with_extra_patches(steps + 1);
        let noise = SeededNormalNoise::tensor(
            CARAMEL_DEFAULT_SEED,
            [steps + 1, rows, model.patch_size(), model.feat_dim()],
            &device,
        );
        let mut take = VoxCpmTake::try_start(model, &config, &ids, voice, noise).unwrap();
        for (i, logits) in timed.iter().take(steps).enumerate() {
            let step = take.step(model);
            assert_tensors_close(logits, &step.stop_logits, ROUNDING);
            assert_tensors_close(&timed_take.patches[i], &step.patch, ROUNDING);
        }
        assert_tensors_close(
            &timed[steps],
            &model.backbone.stop_logits(take.state.lm_hidden.clone()),
            ROUNDING,
        );
    }
}
