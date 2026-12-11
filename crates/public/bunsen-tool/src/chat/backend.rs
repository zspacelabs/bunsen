//! The model a chat holds, whichever kit it is.
use std::{
    fmt::Debug,
    sync::Arc,
};

use bunsen::{
    blocks::transformers::models::language_decoder::{
        LmDecoderMeta,
        LmDecoderModel,
        LmDecoderOps,
    },
    errors::{
        BunsenError,
        BunsenResult,
    },
    kits::{
        language::generation::driver::{
            CachedHistory,
            CachedLm,
            DynCachedLm,
            DynLmState,
        },
        support::{
            construct::LmConstruct,
            decoding::{
                LogitFilter,
                SuppressTokens,
            },
            model_config::GenerationPolicy,
            tokens::{
                BunsenTokenizer,
                Detokenizer,
                Tokenizer,
            },
        },
    },
    ops::transformers::attention::KVCacheStorage,
};
use burn::{
    Tensor,
    prelude::{
        Int,
        TensorData,
    },
    tensor::{
        DType,
        Device,
    },
};

use crate::chat::{
    ChatMessage,
    ChatTemplate,
};

/// `ids` as a `[1, len]` tensor on `device`.
pub fn row(
    ids: &[i64],
    device: &Device,
) -> Tensor<2, Int> {
    Tensor::from_data(TensorData::new(ids.to_vec(), [1, ids.len()]), device)
}

/// How a chat turns a conversation into the ids its model reads, through
/// its tokenizer: a chat template ([`ChatTemplate`]), or a model's own
/// layout (nanochat's).
pub trait ChatRenderer: Debug + Send + Sync {
    /// The prompt for the assistant's next turn of `messages`.
    /// `enable_thinking` is a thinking switch, for a renderer that has one.
    ///
    /// # Errors
    /// As the renderer and the tokenizer.
    fn render_prompt(
        &self,
        tokenizer: &dyn Tokenizer,
        messages: &[ChatMessage],
        enable_thinking: Option<bool>,
    ) -> BunsenResult<Vec<i64>>;

    /// The length, in ids, of `messages` rendered without the assistant's
    /// turn opening, where [`render_prompt`](Self::render_prompt)'s prompt is
    /// that and more; `None` (the default) where the prompt does not split
    /// there.
    ///
    /// # Errors
    /// As the renderer and the tokenizer.
    fn closed_len(
        &self,
        _tokenizer: &dyn Tokenizer,
        _messages: &[ChatMessage],
        _enable_thinking: Option<bool>,
    ) -> BunsenResult<Option<usize>> {
        Ok(None)
    }
}

impl ChatRenderer for ChatTemplate {
    fn render_prompt(
        &self,
        tokenizer: &dyn Tokenizer,
        messages: &[ChatMessage],
        enable_thinking: Option<bool>,
    ) -> BunsenResult<Vec<i64>> {
        tokenizer.encode(&self.render(messages, true, enable_thinking)?)
    }

    fn closed_len(
        &self,
        tokenizer: &dyn Tokenizer,
        messages: &[ChatMessage],
        enable_thinking: Option<bool>,
    ) -> BunsenResult<Option<usize>> {
        let open = self.render(messages, true, enable_thinking)?;
        let closed = self.render(messages, false, enable_thinking)?;
        if !open.starts_with(&closed) || open.len() == closed.len() {
            return Ok(None);
        }
        let (open, closed) = (tokenizer.encode(&open)?, tokenizer.encode(&closed)?);
        Ok(open.starts_with(&closed).then_some(closed.len()))
    }
}

/// What a chat reads a conversation and its replies through: the
/// tokenizer, the renderer, and the generation policy (its stop tokens
/// among it).
#[derive(Debug)]
pub struct ChatParts {
    /// The tokenizer.
    pub tokenizer: Arc<dyn Tokenizer>,

    /// The renderer.
    pub renderer: Arc<dyn ChatRenderer>,

    /// The generation policy.
    pub generation: GenerationPolicy,
}

/// A language model a chat drives: a [`CachedLm`], with its meta and its
/// forward-free API, and the [`ChatParts`] its checkpoint's files give.
pub trait ChatLm:
    CachedLm + LmDecoderMeta + LmDecoderOps + Debug + Send + Sync + Sized + 'static
{
    /// The tokenizer, renderer and generation policy a chat over `bundle`
    /// reads through.
    ///
    /// # Errors
    /// The kit's: a checkpoint without the files they are read from.
    fn chat_parts(bundle: &LmConstruct<Self>) -> BunsenResult<ChatParts>;
}

/// The [`ChatParts`] of a `transformers` checkpoint: its `tokenizer.json`
/// and `tokenizer_config.json` ([`BunsenTokenizer`]), and the chat template
/// and stop tokens its presets resolved to: its own template where it has
/// one, else its family's.
///
/// # Errors
/// [`InvalidResource`](bunsen::errors::BunsenErrorKind::InvalidResource)
/// when the checkpoint lacks `tokenizer.json` or `tokenizer_config.json`, or
/// its policy names no chat template; as each file's reader.
pub fn template_chat_parts<M>(bundle: &LmConstruct<M>) -> BunsenResult<ChatParts> {
    let tokenizer = BunsenTokenizer::from_files(
        bundle
            .tokenizer()
            .ok_or_else(|| missing("tokenizer.json"))?,
        Some(
            bundle
                .tokenizer_config()
                .ok_or_else(|| missing("tokenizer_config.json"))?,
        ),
    )?;
    Ok(ChatParts {
        tokenizer: Arc::new(tokenizer),
        renderer: Arc::new(template_of(bundle)?),
        generation: bundle.policy.generation.clone(),
    })
}

/// Qwen3, Gemma and Qwen3.5 all run on the one language decoder, and read
/// their chat parts from the checkpoint's template.
impl ChatLm for LmDecoderModel {
    fn chat_parts(bundle: &LmConstruct<Self>) -> BunsenResult<ChatParts> {
        template_chat_parts(bundle)
    }
}

/// A loaded language model with what a conversation needs around it: its
/// tokenizer, its renderer and its generation policy ([`ChatParts`]), the
/// model type-erased ([`DynCachedLm`]): one chat over any kit's model.
///
/// A model's head may be wider than its tokenizer (Qwen3's 151936 rows over
/// 151669 tokens; Gemma 3 4B's 262208 over 262144); a reply never chooses an
/// id the tokenizer cannot spell.
#[derive(Debug)]
pub struct LmChat {
    model: Arc<dyn DynCachedLm>,
    tokenizer: Arc<dyn Tokenizer>,
    renderer: Arc<dyn ChatRenderer>,
    generation: GenerationPolicy,
    unspelled: Arc<dyn LogitFilter>,
}

/// The filter that keeps a reply off the ids of a head `n_vocab` wide that
/// `tokenizer` cannot spell: a head may be wider than its tokenizer.
pub fn unspelled(
    n_vocab: usize,
    tokenizer: &dyn Tokenizer,
) -> Arc<dyn LogitFilter> {
    Arc::new(SuppressTokens::new(
        (0..n_vocab as i64).filter(|&id| !tokenizer.contains(id)),
    ))
}

/// An `InvalidResource` for a checkpoint without `what`.
pub(crate) fn missing(what: &str) -> BunsenError {
    BunsenError::invalid_resource(format!("a checkpoint without {what}"))
}

/// The refusal of a checkpoint, `name`, none of whose presets names a chat
/// template.
pub fn no_chat_template(name: &str) -> BunsenError {
    BunsenError::invalid_resource(format!(
        "{name} has no chat template: none of its presets names one (it is a pretrained model, \
         say); give one with `NAME{{generation: {{chat_template: ...}}}}`"
    ))
}

/// The chat template `bundle`'s policy names
/// ([`GenerationPolicy::chat_template`]), its special tokens its
/// `tokenizer_config.json`'s.
fn template_of<M>(bundle: &LmConstruct<M>) -> BunsenResult<ChatTemplate> {
    let config = bundle
        .tokenizer_config()
        .ok_or_else(|| missing("tokenizer_config.json"))?;
    let source = bundle
        .policy
        .generation
        .chat_template
        .as_ref()
        .ok_or_else(|| no_chat_template("the checkpoint"))?;
    Ok(
        ChatTemplate::from_source(source, |key| bundle.file(key), config)?
            .with_message_content(bundle.policy.generation.message_content),
    )
}

impl LmChat {
    /// A chat over `bundle`, through `parts`.
    ///
    /// # Errors
    /// [`InvalidResource`](bunsen::errors::BunsenErrorKind::InvalidResource)
    /// when the generation policy names no stop token.
    pub fn new<M: ChatLm>(
        bundle: Arc<LmConstruct<M>>,
        parts: ChatParts,
    ) -> BunsenResult<Self>
    where
        M::State: Send + 'static,
    {
        let ChatParts {
            tokenizer,
            renderer,
            generation,
        } = parts;
        if generation.stop_ids.is_empty() {
            return Err(missing("a stop token (no generation_config.json)"));
        }
        Ok(Self {
            unspelled: unspelled(bundle.model.n_logits(), tokenizer.as_ref()),
            model: bundle,
            tokenizer,
            renderer,
            generation,
        })
    }

    /// A chat over a loaded model, through the parts its files give
    /// ([`ChatLm::chat_parts`]).
    ///
    /// # Errors
    /// As [`ChatLm::chat_parts`] and [`new`](Self::new).
    pub fn from_construct<M: ChatLm>(bundle: Arc<LmConstruct<M>>) -> BunsenResult<Self>
    where
        M::State: Send + 'static,
    {
        let parts = M::chat_parts(&bundle)?;
        Self::new(bundle, parts)
    }

    /// The tokenizer.
    pub fn tokenizer(&self) -> &Arc<dyn Tokenizer> {
        &self.tokenizer
    }

    /// The renderer.
    pub fn renderer(&self) -> &Arc<dyn ChatRenderer> {
        &self.renderer
    }

    /// The model, stepped one token at a time.
    pub fn model(&self) -> &dyn DynCachedLm {
        self.model.as_ref()
    }

    /// The prompt for the assistant's next turn of `messages`: the ids the
    /// model reads. `enable_thinking` is a thinking switch, for a checkpoint
    /// that has one.
    ///
    /// # Errors
    /// As the checkpoint's renderer.
    pub fn render(
        &self,
        messages: &[ChatMessage],
        enable_thinking: Option<bool>,
    ) -> BunsenResult<Vec<i64>> {
        self.renderer
            .render_prompt(self.tokenizer.as_ref(), messages, enable_thinking)
    }

    /// Where, in the prompt [`render`](Self::render) gives for `messages`,
    /// the decode state should be [snapshot](Self::snapshot): for a model
    /// whose state cannot rewind to any position (one with linear-attention
    /// layers), the length of the conversation rendered without the
    /// assistant's turn opening, where the prompt is that and more. `None`
    /// for a model whose state rewinds anywhere, or a prompt that does not
    /// split there.
    ///
    /// # Errors
    /// As the checkpoint's renderer.
    pub fn snapshot_point(
        &self,
        messages: &[ChatMessage],
        enable_thinking: Option<bool>,
    ) -> BunsenResult<Option<usize>> {
        if self.model.rewinds_anywhere() {
            return Ok(None);
        }
        self.renderer
            .closed_len(self.tokenizer.as_ref(), messages, enable_thinking)
    }

    /// Keeps `state` as it is now, for a later [`rewind`](Self::rewind) to
    /// go back to.
    pub fn snapshot(
        &self,
        state: &mut DynLmState,
    ) {
        self.model.snapshot(state);
    }

    /// What turns the reply's ids into text.
    pub fn detokenizer(&self) -> Arc<dyn Detokenizer> {
        self.tokenizer.clone()
    }

    /// The checkpoint's generation policy: the stop tokens, and the
    /// sampling and template kwargs a reply uses unless told otherwise.
    pub fn generation(&self) -> &GenerationPolicy {
        &self.generation
    }

    /// Filters every reply's logits pass before the search chooses: ids the
    /// tokenizer cannot spell.
    pub fn filters(&self) -> Vec<Arc<dyn LogitFilter>> {
        vec![self.unspelled.clone()]
    }

    /// The positions the checkpoint was trained on, when it says.
    pub fn trained_context(&self) -> Option<usize> {
        self.model.trained_context()
    }

    /// The float dtype the model's weights are held, and computed, in.
    pub fn float_dtype(&self) -> DType {
        self.model.float_dtype()
    }

    /// A decode state for one row of at most `positions` positions.
    pub fn decode_state(
        &self,
        positions: usize,
        storage: KVCacheStorage,
        device: &Device,
    ) -> DynLmState {
        self.model.decode_state(1, positions, storage, device)
    }

    /// Rewinds `state`, whose cache holds `history`, to the prefix it shares
    /// with `next` ([`CachedHistory::rewind`]), and returns the rest of
    /// `next`: what is left to prefill.
    pub fn rewind<'a>(
        &self,
        history: &mut CachedHistory,
        state: &mut DynLmState,
        next: &'a [i64],
        device: &Device,
    ) -> &'a [i64] {
        self.model.rewind(history, state, next, device)
    }

    /// Runs `ids` through the model into `state`, after what it holds.
    ///
    /// # Returns
    /// `[1, vocab]`, the logits that follow.
    pub fn prefill(
        &self,
        ids: &[i64],
        state: &mut DynLmState,
        device: &Device,
    ) -> Tensor<2> {
        self.model.prefill_ids(row(ids, device), state)
    }
}
