//! Cached decoding of an Mllama: a prompt with images, then a token at a
//! time.
use alloc::vec::Vec;

use burn::{
    Tensor,
    prelude::{
        Bool,
        Int,
    },
    tensor::Device,
};

use super::{
    blocks::{
        Mllama,
        MllamaVisionMeta,
    },
    processor::{
        MllamaImageInputs,
        mllama_cross_attention_mask,
    },
};
use crate::{
    blocks::transformers::{
        attention::cross_attention::CrossSides,
        decoders::stack::DecoderStackCache,
        models::language_decoder::LmDecoderOps,
    },
    kits::{
        language::generation::driver::{
            CachedHistory,
            CachedLm,
        },
        support::decoding::CachedStep,
    },
    ops::transformers::attention::KVCacheStorage,
};

/// What a cached Mllama decode carries between calls: the decoder's cache
/// (its self-attention history, its cross-attention slots holding the image
/// tokens' keys and values, its rotary tables), the ids it holds, and the
/// images they attend to.
///
/// Made by the model's [`CachedLm::decode_state`], given images by
/// [`Mllama::set_images`], filled by [`CachedLm::prefill_ids`], then stepped
/// through its [`CachedStep`]. Each token sees the image tokens the
/// processor's cross-attention mask gives it
/// ([`mllama_cross_attention_mask`]): the tiles of the latest run of image
/// tokens before it; a token after the prompt sees what the prompt's last
/// token sees, as `transformers`' `generate` steps it.
#[derive(Debug)]
pub struct MllamaDecodeState {
    /// The decoder's cache.
    pub cache: DecoderStackCache,

    /// The ids the cache holds (one row's), where they are known: what
    /// places the image tokens. A stepped token is never one.
    ids: Vec<i64>,

    /// The images whose tokens the cross-attention slots hold, or take at
    /// the next prefill: each one's key (the caller's, to tell a new set of
    /// images from the one held) and tile count.
    images: Vec<(u64, usize)>,

    /// The image tokens the next prefill sets: `[1, S, d_model]`.
    pending: Option<Tensor<3>>,

    /// `[1, 1, S]`: the image tokens a token past the prefilled ids sees;
    /// `None` without images.
    next_row: Option<Tensor<3, Bool>>,

    /// Whether the caller's [`CachedHistory`] still describes a cache that
    /// [`Mllama::set_images`] has since emptied.
    stale_history: bool,
}

impl MllamaDecodeState {
    /// The position the next prefill or step writes at.
    pub fn pos(&self) -> usize {
        self.cache.pos()
    }

    /// The keys of the images the state attends to, in order.
    pub fn image_keys(&self) -> Vec<u64> {
        self.images.iter().map(|&(key, _)| key).collect()
    }
}

impl Mllama {
    /// Gives `state` the images its decode attends to, and empties it: every
    /// position's cross attention may change with them (a token before the
    /// first image attends to every image token), so what it holds is run
    /// again. The images' tokens (the vision encoder's, projected) go into
    /// the cross-attention slots at the next prefill. `None` drops the
    /// images.
    ///
    /// A caller that rewinds through a [`CachedHistory`]
    /// ([`CachedLm::rewind`]) needs do nothing more: the next rewind empties
    /// it too.
    ///
    /// # Arguments
    /// - `images`: each image's key (the caller's, kept to tell this set from
    ///   another: [`MllamaDecodeState::image_keys`]), and the processor's
    ///   inputs of one prompt holding them all, in order.
    ///
    /// # Panics
    /// When the inputs are not one prompt's, or their images are not as
    /// many as the keys.
    pub fn set_images(
        &self,
        state: &mut MllamaDecodeState,
        images: Option<(Vec<u64>, MllamaImageInputs)>,
    ) {
        state.cache.cache.reset();
        state.cache.cache.clear_cross_kv();
        state.ids.clear();
        state.next_row = None;
        state.stale_history = true;
        let Some((keys, inputs)) = images else {
            state.images.clear();
            state.pending = None;
            return;
        };
        let [tiles] = <[Vec<usize>; 1]>::try_from(inputs.num_tiles)
            .unwrap_or_else(|t| panic!("the images of one prompt, not {}", t.len()));
        assert_eq!(keys.len(), tiles.len(), "a key per image");
        let dtype = self.language_model.float_dtype();
        state.pending = Some(self.image_states(
            inputs.pixel_values.cast(dtype),
            inputs.aspect_ratio_ids,
            inputs.aspect_ratio_mask,
        ));
        state.images = keys.into_iter().zip(tiles).collect();
    }

    /// The cross-attention inputs of the ids `state` holds from `start` on,
    /// for `rows` rows: the image tokens if still to be set, and the rows of
    /// the processor's mask; and the row of a token past them, for the steps
    /// after.
    fn cross_rows(
        &self,
        state: &mut MllamaDecodeState,
        start: usize,
        rows: usize,
        device: &Device,
    ) -> CrossSides {
        if state.images.is_empty() {
            state.next_row = None;
            return CrossSides::default();
        }
        let tiles: Vec<usize> = state.images.iter().map(|&(_, n)| n).collect();
        let image_token = self.image_token as i64;
        let mut ids = state.ids.clone();
        ids.push(i64::from(self.image_token == 0));
        let mask = mllama_cross_attention_mask(
            &[ids.as_slice()],
            image_token,
            &[tiles],
            self.vision_model.max_tiles(),
            device,
        );
        let visible = self.cross_visible(mask);
        let [_, past, sources] = visible.dims();
        let end = past - 1;
        state.next_row = Some(visible.clone().slice_dim(1, end..past));
        CrossSides {
            states: state.pending.take(),
            visible: Some(
                visible
                    .slice_dim(1, start..end)
                    .expand([rows, end - start, sources]),
            ),
        }
    }

    /// The logits that follow the last position of `hidden`, `[rows, seq,
    /// d_model]`: `[rows, n_logits]`.
    fn last_logits(
        &self,
        hidden: Tensor<3>,
    ) -> Tensor<2> {
        let [rows, seq, _] = hidden.dims();
        let logits = self.logits(hidden.slice_dim(1, seq - 1..seq));
        let vocab = logits.dims()[2];
        logits.reshape([rows, vocab])
    }
}

impl CachedStep for Mllama {
    type State = MllamaDecodeState;

    /// One token per row: its cross attention onto what the prompt's last
    /// token sees.
    fn step(
        &self,
        ids: Tensor<2, Int>,
        state: &mut MllamaDecodeState,
    ) -> Tensor<2> {
        let [rows, seq] = ids.dims();
        let cross = CrossSides {
            states: state.pending.take(),
            visible: state.next_row.clone().map(|row| {
                let sources = row.dims()[2];
                row.expand([rows, seq, sources])
            }),
        };
        let hidden = self.forward_hidden(
            ids,
            &state.cache.rotary,
            Some(&mut state.cache.cache),
            cross,
        );
        self.last_logits(hidden)
    }

    fn reorder(
        &self,
        state: &mut MllamaDecodeState,
        sources: &[usize],
    ) {
        state.cache.reorder(sources);
    }
}

/// An Mllama decode by ids: its own state, which [`Mllama::set_images`]
/// empties, and so the history with it at the next rewind.
impl CachedLm for Mllama {
    /// A decode state on `device` for `rows` rows of at most `positions`
    /// positions each, under `storage`, without images.
    fn decode_state(
        &self,
        rows: usize,
        positions: usize,
        storage: KVCacheStorage,
        device: &Device,
    ) -> MllamaDecodeState {
        MllamaDecodeState {
            cache: self
                .language_model
                .decoder
                .stack
                .decode_cache(rows, positions, storage, device),
            ids: Vec::new(),
            images: Vec::new(),
            pending: None,
            next_row: None,
            stale_history: false,
        }
    }

    /// Runs `ids`, `[rows, seq]` (the rows one prompt's), through the model
    /// into `state`, after whatever it holds: the image tokens set by
    /// [`Mllama::set_images`], if not yet, then each token's cross attention
    /// onto the image tokens it sees.
    ///
    /// # Returns
    /// `[rows, n_logits]`, the logits that follow the last position.
    fn prefill_ids(
        &self,
        ids: Tensor<2, Int>,
        state: &mut MllamaDecodeState,
    ) -> Tensor<2> {
        let [rows, _] = ids.dims();
        let start = state.pos();
        // Stepped tokens are not image tokens: any other id holds their
        // places.
        let other = i64::from(self.image_token == 0);
        state.ids.resize(start, other);
        state
            .ids
            .extend(ids.clone().slice_dim(0, 0..1).into_data().iter::<i64>());
        let cross = self.cross_rows(state, start, rows, &ids.device());
        let hidden = self.forward_hidden(
            ids,
            &state.cache.rotary,
            Some(&mut state.cache.cache),
            cross,
        );
        self.last_logits(hidden)
    }

    fn rewind<'a>(
        &self,
        history: &mut CachedHistory,
        state: &mut MllamaDecodeState,
        next: &'a [i64],
        _device: &Device,
    ) -> &'a [i64] {
        if state.stale_history {
            *history = CachedHistory::new();
            state.stale_history = false;
        }
        let todo = history.rewind(&mut state.cache, next);
        let shared = next.len() - todo.len();
        state.ids.clear();
        state.ids.extend_from_slice(&next[..shared]);
        todo
    }
}

#[cfg(test)]
mod tests {
    use alloc::sync::Arc;

    use burn::tensor::{
        Distribution,
        TensorData,
        Tolerance,
    };

    use super::*;
    use crate::{
        blocks::transformers::models::language_decoder::LmDecoderMeta,
        burner::module::ModuleInit,
        kits::{
            language::generation::{
                attention_lm::AttentionLmContractConfig,
                driver::DynCachedLm,
                mllama::blocks::{
                    MllamaConfig,
                    MllamaVisionConfig,
                },
            },
            support::{
                construct::LmConstruct,
                decoding::CachedStep,
            },
        },
        support::testing::{
            assert_tensors_close,
            cpu_device,
            seeded_tensor,
        },
    };

    const IMAGE: i64 = 64;

    /// A toy Mllama whose cross-attention layers' gates are open (`0.5`, not
    /// the initial `0`, at which a cross layer is the identity), so its
    /// images reach the logits.
    fn model(device: &Device) -> Mllama {
        let config = MllamaConfig::new(
            MllamaVisionConfig::new(16, 2, 32, 4, 2, 28, 14, vec![1, 3]),
            AttentionLmContractConfig::new(64, 24, 5, 4, 2, 6, 48),
            vec![1, 3],
            IMAGE as usize,
        );
        let mut text = config.try_text_structure().unwrap();
        for &i in &config.cross_layers {
            text.decoder.stack.layers[i].tanh_gate = Some(0.5);
        }
        let mut model: Mllama = config.init(device);
        model.language_model = text.init(device);
        model
    }

    /// One image of `tiles` tiles (of 4), its pixels by `seed`.
    fn image(
        seed: u64,
        tiles: usize,
        device: &Device,
    ) -> MllamaImageInputs {
        let mask: Vec<i64> = (0..4).map(|t| i64::from(t < tiles)).collect();
        MllamaImageInputs {
            pixel_values: seeded_tensor(seed, [1, 1, 4, 3, 28, 28], Distribution::Default, device),
            aspect_ratio_ids: Tensor::from_data(TensorData::new(vec![1i64], [1, 1]), device),
            aspect_ratio_mask: Tensor::from_data(TensorData::new(mask, [1, 1, 4]), device),
            num_tiles: vec![vec![tiles]],
        }
    }

    fn row(
        ids: &[i64],
        device: &Device,
    ) -> Tensor<2, Int> {
        Tensor::from_data(TensorData::new(ids.to_vec(), [1, ids.len()]), device)
    }

    /// The uncached forward over `ids`, with `inputs`' image if any: each
    /// position's logits, `[len, n_logits]`.
    fn whole(
        model: &Mllama,
        ids: &[i64],
        inputs: Option<MllamaImageInputs>,
        device: &Device,
    ) -> Tensor<2> {
        let cross = match inputs {
            Some(inputs) => {
                let mask = mllama_cross_attention_mask(&[ids], IMAGE, &inputs.num_tiles, 4, device);
                CrossSides {
                    states: Some(model.image_states(
                        inputs.pixel_values,
                        inputs.aspect_ratio_ids,
                        inputs.aspect_ratio_mask,
                    )),
                    visible: Some(model.cross_visible(mask)),
                }
            }
            None => CrossSides::default(),
        };
        let r_emb = model.language_model.rotary(ids.len(), device);
        let hidden = model.forward_hidden(row(ids, device), &r_emb, None, cross);
        model.logits(hidden).squeeze_dim::<2>(0)
    }

    /// A decode through [`CachedLm`] (a rewind, a prefill, then steps) with
    /// an image: each position's logits are the uncached forward's over the
    /// whole sequence, a token before the image attending to every image
    /// token, the stepped ones what the prompt's last token sees.
    #[test]
    fn test_cached_decode_is_the_whole_forward() {
        let device = cpu_device();
        let model = model(&device);
        let ids = [1, 2, IMAGE, 5, 6, 7, 8, 9];
        let prompt = 5;
        let expected = whole(&model, &ids, Some(image(1, 2, &device)), &device);

        let mut state = model.decode_state(1, 16, KVCacheStorage::Auto, &device);
        model.set_images(&mut state, Some((vec![7], image(1, 2, &device))));
        assert_eq!(state.image_keys(), [7]);
        let mut history = CachedHistory::new();
        let todo = CachedLm::rewind(&model, &mut history, &mut state, &ids[..prompt], &device);
        assert_eq!(todo.len(), prompt);
        let mut got = vec![model.prefill_ids(row(todo, &device), &mut state)];
        history.extend(todo);
        for &id in &ids[prompt..ids.len() - 1] {
            got.push(model.step(row(&[id], &device), &mut state));
        }
        let got = Tensor::cat(got, 0);
        let expected = expected.slice_dim(0, prompt - 1..ids.len() - 1);
        assert_tensors_close(&got, &expected, Tolerance::rel_abs(1e-4, 1e-5));
    }

    /// Without images the cross-attention layers are skipped, as in the
    /// uncached forward; a later turn's prefill after steps takes the
    /// stepped positions as text.
    #[test]
    fn test_text_only_and_a_second_prefill() {
        let device = cpu_device();
        let model = model(&device);
        let ids = [1, 2, 3, 4, 5, 6];
        let expected = whole(&model, &ids, None, &device);

        let mut state = model.decode_state(1, 16, KVCacheStorage::Auto, &device);
        let _ = model.prefill_ids(row(&ids[..3], &device), &mut state);
        let _ = model.step(row(&ids[3..4], &device), &mut state);
        let got = model.prefill_ids(row(&ids[4..], &device), &mut state);
        assert_tensors_close(
            &got,
            &expected.slice_dim(0, 5..6),
            Tolerance::rel_abs(1e-4, 1e-5),
        );
    }

    /// New images empty the state, and the next rewind the history with it:
    /// the whole conversation is prefilled again, onto the new image tokens.
    #[test]
    fn test_new_images_prefill_again() {
        let device = cpu_device();
        let model = model(&device);
        let ids = [1, IMAGE, 4, 5, 6];
        let mut state = model.decode_state(1, 16, KVCacheStorage::Auto, &device);
        let mut history = CachedHistory::new();
        for (key, seed) in [(1, 10), (2, 20)] {
            model.set_images(&mut state, Some((vec![key], image(seed, 1, &device))));
            let todo = CachedLm::rewind(&model, &mut history, &mut state, &ids, &device);
            assert_eq!(todo.len(), ids.len(), "image {key}: everything again");
            let got = model.prefill_ids(row(todo, &device), &mut state);
            history.extend(todo);
            let expected = whole(&model, &ids, Some(image(seed, 1, &device)), &device);
            assert_tensors_close(
                &got,
                &expected.slice_dim(0, ids.len() - 1..ids.len()),
                Tolerance::rel_abs(1e-4, 1e-5),
            );
            assert_eq!(state.image_keys(), [key]);
        }
        // Dropping them: a text-only decode, nothing cached across.
        model.set_images(&mut state, None);
        let todo = CachedLm::rewind(&model, &mut history, &mut state, &ids, &device);
        let got = model.prefill_ids(row(todo, &device), &mut state);
        let expected = whole(&model, &ids, None, &device);
        assert_tensors_close(
            &got,
            &expected.slice_dim(0, ids.len() - 1..ids.len()),
            Tolerance::rel_abs(1e-4, 1e-5),
        );
    }

    /// The greedy token after `logits`, `[1, n_logits]`.
    fn greedy(logits: &Tensor<2>) -> i64 {
        logits.clone().argmax(1).into_scalar::<i64>()
    }

    /// What a greedy decode of `turns` yields: each turn rewinds onto the
    /// conversation so far and the turn's ids, prefills what is left, then
    /// steps `steps` greedy tokens. Every logits row, and every token
    /// chosen.
    struct Decoded {
        logits: Vec<TensorData>,
        tokens: Vec<i64>,
        prefilled: Vec<usize>,
    }

    /// The steps of a turn.
    const STEPS: usize = 3;

    /// The positions a decode holds.
    const POSITIONS: usize = 32;

    /// [`Decoded`] through the model's own [`CachedLm`], `images` given to
    /// its state.
    fn decode_typed(
        model: &Mllama,
        images: Option<(Vec<u64>, MllamaImageInputs)>,
        turns: &[&[i64]],
        device: &Device,
    ) -> Decoded {
        let mut state = model.decode_state(1, POSITIONS, KVCacheStorage::Auto, device);
        if images.is_some() {
            model.set_images(&mut state, images);
        }
        let mut history = CachedHistory::new();
        let mut out = Decoded {
            logits: Vec::new(),
            tokens: Vec::new(),
            prefilled: Vec::new(),
        };
        let mut pending: Vec<i64> = Vec::new();
        for turn in turns {
            let next = [history.tokens(), &pending, turn].concat();
            let todo = CachedLm::rewind(model, &mut history, &mut state, &next, device);
            out.prefilled.push(todo.len());
            let mut logits = model.prefill_ids(row(todo, device), &mut state);
            history.extend(todo);
            for _ in 0..STEPS {
                let token = greedy(&logits);
                out.logits.push(logits.into_data());
                out.tokens.push(token);
                logits = model.step(row(&[token], device), &mut state);
                history.extend(&[token]);
            }
            let token = greedy(&logits);
            out.logits.push(logits.into_data());
            out.tokens.push(token);
            pending = vec![token];
        }
        out
    }

    /// [`Decoded`] through `lm` as a [`DynCachedLm`], `images` given to its
    /// boxed state ([`DynLmState::state_mut`](crate::kits::language::generation::driver::DynLmState::state_mut))
    /// by `model`, the Mllama inside it.
    fn decode_dyn(
        lm: &dyn DynCachedLm,
        model: &Mllama,
        images: Option<(Vec<u64>, MllamaImageInputs)>,
        turns: &[&[i64]],
        device: &Device,
    ) -> Decoded {
        let mut state = DynCachedLm::decode_state(lm, 1, POSITIONS, KVCacheStorage::Auto, device);
        if images.is_some() {
            model.set_images(state.state_mut(), images);
        }
        let mut history = CachedHistory::new();
        let mut out = Decoded {
            logits: Vec::new(),
            tokens: Vec::new(),
            prefilled: Vec::new(),
        };
        let mut pending: Vec<i64> = Vec::new();
        for turn in turns {
            let next = [history.tokens(), &pending, turn].concat();
            let todo = DynCachedLm::rewind(lm, &mut history, &mut state, &next, device);
            out.prefilled.push(todo.len());
            let mut logits = DynCachedLm::prefill_ids(lm, row(todo, device), &mut state);
            history.extend(todo);
            for _ in 0..STEPS {
                let token = greedy(&logits);
                out.logits.push(logits.into_data());
                out.tokens.push(token);
                logits = DynCachedLm::step(lm, row(&[token], device), &mut state);
                history.extend(&[token]);
            }
            let token = greedy(&logits);
            out.logits.push(logits.into_data());
            out.tokens.push(token);
            pending = vec![token];
        }
        out
    }

    /// An [`Mllama`] held as an `Arc<dyn DynCachedLm>` (an
    /// [`LmConstruct`] of it, as the kit table loads one) decodes as its own
    /// [`CachedLm`] does, bit for bit: two turns text-only, and two turns
    /// with an image set on the boxed state; the second turn prefills only
    /// what follows the first. Its meta is the text decoder's.
    #[test]
    fn test_as_a_dyn_cached_lm() {
        let device = cpu_device();
        let construct = Arc::new(LmConstruct::new(model(&device)));
        let lm: Arc<dyn DynCachedLm> = construct.clone();
        let model = &construct.model;
        assert_eq!((lm.n_logits(), model.n_vocab()), (64, 72));
        assert_eq!(lm.float_dtype(), model.language_model.float_dtype());

        let cases: [(&[&[i64]], Option<u64>); 2] = [
            (&[&[1, 2, 3, 4, 5], &[6, 7]], None),
            (&[&[1, 2, IMAGE, 5, 6], &[8, 9]], Some(3)),
        ];
        for (turns, seed) in cases {
            let images = || seed.map(|seed| (vec![seed], image(seed, 2, &device)));
            let typed = decode_typed(model, images(), turns, &device);
            let erased = decode_dyn(lm.as_ref(), model, images(), turns, &device);
            if seed.is_some() {
                // The image reaches the logits.
                let blind = decode_dyn(lm.as_ref(), model, None, turns, &device);
                assert_ne!(blind.logits[0], erased.logits[0]);
            }
            assert_eq!(erased.tokens, typed.tokens, "{seed:?}");
            assert_eq!(erased.prefilled, typed.prefilled, "{seed:?}");
            assert_eq!(
                typed.prefilled,
                [turns[0].len(), 1 + turns[1].len()],
                "{seed:?}"
            );
            assert_eq!(erased.logits.len(), typed.logits.len());
            for (got, want) in erased.logits.iter().zip(&typed.logits) {
                assert_eq!(got, want, "{seed:?}");
            }
        }
    }
}
