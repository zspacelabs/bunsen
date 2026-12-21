//! bunsen's decodes of a reference's prompt, fed its tokens.

use bunsen::{
    blocks::transformers::{
        decoders::stack::DecoderStackCache,
        models::language_decoder::{
            LmDecoderModel,
            LmKvForwardHidden,
        },
    },
    burner::module::ModuleInit,
    kits::language::generation::{
        driver::CachedLm,
        nanochat::NanoChatDecodeState,
    },
    ops::transformers::attention::{
        KVCache,
        KVCacheModel,
        KVCacheStorage,
    },
};
use burn::{
    Tensor,
    prelude::{
        Int,
        TensorData,
    },
    tensor::Device,
};

/// A decode state as [`decode_through_state`] reads it: the tokens it holds.
pub trait LmDecodeState {
    /// The position the next step writes at: the tokens held.
    fn decode_position(&self) -> usize;
}

/// A stacked model's state holds its KV cache's tokens.
impl LmDecodeState for DecoderStackCache {
    fn decode_position(&self) -> usize {
        self.pos()
    }
}

/// nanochat's state holds its KV cache's tokens.
impl LmDecodeState for NanoChatDecodeState {
    fn decode_position(&self) -> usize {
        self.cache.pos()
    }
}

/// `[1, ids.len()]` token ids on `device`.
fn token_ids(
    ids: &[i64],
    device: &Device,
) -> Tensor<2, Int> {
    Tensor::<2, Int>::from_data(TensorData::new(ids.to_vec(), [1, ids.len()]), device)
}

/// A bunsen cached decode through `model`'s decode state: a prefill of
/// `prompt` ([`CachedLm::prefill_ids`]), then one step per token of `fed`
/// ([`CachedStep::step`](bunsen::kits::support::decoding::CachedStep::step)), in a state sized for them (a stack's
/// full-attention layers' KV cache under `storage`, and its linear layers'
/// states).
///
/// # Returns
/// The `[1, vocab]` logits after the prefill and after each step, one more
/// row than `fed` has tokens.
///
/// # Panics
/// When the state does not hold every token after the decode.
pub fn decode_through_state<M: CachedLm>(
    model: &M,
    prompt: &[i64],
    fed: &[i64],
    storage: KVCacheStorage,
    device: &Device,
) -> Vec<Tensor<2>>
where
    M::State: LmDecodeState,
{
    let total = prompt.len() + fed.len();
    let mut state = model.decode_state(1, total, storage, device);
    let mut out = vec![model.prefill_ids(token_ids(prompt, device), &mut state)];
    for &id in fed {
        out.push(model.step(token_ids(&[id], device), &mut state));
    }
    assert_eq!(state.decode_position(), total);
    out
}

/// A bunsen cached decode through a flat KV cache: a prefill of `prompt`,
/// then one step per token of `fed`, through `model`'s cache under
/// `storage` (a sliding layer keeping only its window), which starts at
/// `chunk` positions and grows by as many.
///
/// # Returns
/// The `[1, vocab]` logits after the prefill and after each step, one more
/// row than `fed` has tokens; and the cache.
///
/// # Panics
/// When the cache does not hold every token after the decode.
pub fn decode_through_kv_cache(
    model: &LmDecoderModel,
    prompt: &[i64],
    fed: &[i64],
    storage: KVCacheStorage,
    chunk: usize,
    device: &Device,
) -> (Vec<Tensor<2>>, KVCache) {
    let total = prompt.len() + fed.len();
    let r_emb = model.rotary(total, device);
    let mut cache = model
        .kv_cache_config()
        .with_seq_len(chunk)
        .with_chunk_size(chunk)
        .with_storage(storage)
        .init(device);
    let last = |ids: &[i64], cache: &mut _| {
        let hidden = model.forward_hidden(model.embed(token_ids(ids, device)), &r_emb, Some(cache));
        let n = hidden.dims()[1];
        model
            .logits(hidden.slice_dim(1, n - 1..n))
            .squeeze_dim::<2>(1)
    };
    let mut out = vec![last(prompt, &mut cache)];
    for &id in fed {
        out.push(last(&[id], &mut cache));
    }
    assert_eq!(cache.pos(), total);
    (out, cache)
}

#[cfg(test)]
mod tests {
    use bunsen::{
        kits::language::generation::{
            attention_lm::AttentionLmContractConfig,
            nanochat::{
                NanoChatGpt,
                NanoChatGptContractConfig,
            },
        },
        support::testing::cpu_device,
    };
    use burn::tensor::Tolerance;
    use serial_test::serial;

    use super::*;

    const PROMPT: [i64; 3] = [1, 5, 7];
    const FED: [i64; 4] = [2, 9, 3, 11];

    /// A stacked model's decode through its state and through a flat KV cache
    /// growing by 2 are the uncached forward's last logits at each position.
    #[test]
    #[serial]
    fn test_the_two_decodes_are_the_forward() {
        let device = cpu_device();
        let model: LmDecoderModel =
            AttentionLmContractConfig::new(40, 12, 2, 3, 1, 6, 20).init(&device);
        let ids: Vec<i64> = PROMPT.iter().chain(&FED).copied().collect();
        let r_emb = model.rotary(ids.len(), &device);
        let hidden = model.forward_hidden(model.embed(token_ids(&ids, &device)), &r_emb, None);
        let whole = model.logits(hidden);
        let through_state =
            decode_through_state(&model, &PROMPT, &FED, KVCacheStorage::Auto, &device);
        let (through_cache, cache) =
            decode_through_kv_cache(&model, &PROMPT, &FED, KVCacheStorage::Auto, 2, &device);
        assert_eq!(cache.pos(), ids.len());
        for decode in [through_state, through_cache] {
            assert_eq!(decode.len(), FED.len() + 1);
            for (k, logits) in decode.into_iter().enumerate() {
                let at = PROMPT.len() - 1 + k;
                let expected = whole.clone().slice_dim(1, at..at + 1).squeeze_dim::<2>(1);
                logits
                    .to_data()
                    .assert_approx_eq::<f32>(&expected.to_data(), Tolerance::rel_abs(1e-4, 1e-5));
            }
        }
    }

    /// nanochat's decode, its prefill by ids, runs through its own state.
    #[test]
    #[serial]
    fn test_a_nanochat_decode_through_its_state() {
        let device = cpu_device();
        let model: NanoChatGpt = NanoChatGptContractConfig::new()
            .with_vocab_size(40)
            .with_n_layers(2)
            .with_n_heads(2)
            .with_n_kv_heads(1)
            .with_d_model(32)
            .with_init_seq_len(8)
            .init(&device);
        let decode = decode_through_state(&model, &PROMPT, &FED, KVCacheStorage::Auto, &device);
        assert_eq!(decode.len(), FED.len() + 1);
        assert!(decode.iter().all(|logits| logits.dims() == [1, 40]));
    }
}
