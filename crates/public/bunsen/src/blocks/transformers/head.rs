//! The language-model head.

use alloc::string::ToString;

use burn::{
    Tensor,
    config::Config,
    module::{
        Module,
        Param,
    },
    nn::Initializer,
    tensor::{
        DType,
        Device,
        FloatDType,
    },
};

use crate::{
    blocks::transformers::embedding::{
        TokenTable,
        TokenTableConfig,
    },
    burner::module::ModuleInit,
    errors::{
        BunsenResult,
        ConstraintError,
        Rule,
    },
};

/// Common meta for [`LmHead`] and [`LmHeadConfig`].
pub trait LmHeadMeta {
    /// The logits' width: the vocabulary, after any slice.
    fn n_vocab(&self) -> usize;

    /// Whether the head is the token embedding's table, transposed.
    fn is_tied(&self) -> bool;
}

/// Config for [`LmHead`].
///
/// ## Discussion
///
/// - nanochat's own projection may carry a [`bias`](Self::bias).
/// - [`softcap`](Self::softcap): nanochat's is 15, Gemma 2's 30.
#[derive(Config, Debug)]
pub struct LmHeadConfig {
    /// The hidden width.
    pub d_model: usize,

    /// The projection's rows: the vocabulary, as padded in the table.
    pub n_rows: usize,

    /// Whether the head is the token embedding's table (no weights of its
    /// own), or a projection of its own.
    #[config(default = true)]
    pub tied: bool,

    /// Whether a projection of its own carries a bias.
    #[config(default = false)]
    pub bias: bool,

    /// A final soft-cap, `c · tanh(logits / c)`; `None`, none.
    #[config(default = "None")]
    pub softcap: Option<f64>,

    /// The logits kept: the first `vocab` of the `n_rows` (a vocabulary
    /// padded for the table's sake); `None`, all of them.
    #[config(default = "None")]
    pub vocab: Option<usize>,

    /// The dtype the logits leave in; `None`, the hidden state's.
    #[config(default = "None")]
    pub logits_dtype: Option<FloatDType>,

    /// The rows per chunk of a projection of its own
    /// ([`TokenTableConfig::chunk_rows`]); `None`, whole unless the device
    /// cannot hold it in one buffer.
    #[config(default = "None")]
    pub chunk_rows: Option<usize>,

    /// The initializer of a projection of its own, its weight and bias:
    /// [`LM_HEAD_PROJECTION_INIT`] by default.
    #[config(default = "LM_HEAD_PROJECTION_INIT")]
    pub initializer: Initializer,
}

impl LmHeadMeta for LmHeadConfig {
    fn n_vocab(&self) -> usize {
        self.vocab.unwrap_or(self.n_rows)
    }

    fn is_tied(&self) -> bool {
        self.tied
    }
}

/// The default initializer of a head's own projection
/// ([`LmHeadConfig::initializer`]): burn's `Linear`'s, Kaiming uniform with a
/// gain of `1 / √3`.
pub const LM_HEAD_PROJECTION_INIT: Initializer = Initializer::KaimingUniform {
    gain: 0.577_350_269_189_625_8,
    fan_out_only: false,
};

impl LmHeadConfig {
    /// A projection of its own, its weight and bias drawn from
    /// [`initializer`](Self::initializer).
    fn projection(
        &self,
        device: &Device,
    ) -> BunsenResult<LmProjection> {
        Ok(LmProjection {
            weight: TokenTableConfig::new(self.n_rows, self.d_model)
                .with_chunk_rows(self.chunk_rows)
                .with_initializer(self.initializer.clone())
                .try_init(device)?,
            bias: self.bias.then(|| {
                self.initializer.init_with(
                    [self.n_rows],
                    Some(self.d_model),
                    Some(self.n_rows),
                    device,
                )
            }),
        })
    }
}

impl ModuleInit<LmHead> for LmHeadConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<LmHead> {
        if let Some(vocab) = self.vocab
            && vocab > self.n_rows
        {
            return Err(ConstraintError::new(
                "LmHeadConfig",
                "",
                Rule::Relation {
                    lhs: ("vocab".into(), vocab.to_string()),
                    op: "<=",
                    rhs: ("n_rows".into(), self.n_rows.to_string()),
                },
            )
            .into());
        }
        Ok(LmHead {
            proj: (!self.tied).then(|| self.projection(device)).transpose()?,
            n_rows: self.n_rows,
            softcap: self.softcap,
            vocab: self.vocab,
            logits_dtype: self.logits_dtype,
        })
    }
}

/// A language model's head: the hidden state to logits over the vocabulary.
///
/// - The projection is its own ([`proj`](Self::proj), an [`LmProjection`]), or
///   tied: the token embedding's table, transposed, which
///   [`forward`](Self::forward) is handed.
/// - The logits are then sliced to the vocabulary (a table padded past it),
///   soft-capped (`c · tanh(logits / c)`), and cast to the logits' dtype, each
///   as configured.
///
/// Built by [`LmHeadConfig`].
#[derive(Module, Debug)]
pub struct LmHead {
    /// The projection of its own; `None`, tied.
    pub proj: Option<LmProjection>,

    /// The projection's rows.
    #[module(skip)]
    pub n_rows: usize,

    /// The final soft-cap.
    #[module(skip)]
    pub softcap: Option<f64>,

    /// The logits kept, of the rows.
    #[module(skip)]
    pub vocab: Option<usize>,

    /// The logits' dtype.
    #[module(skip)]
    pub logits_dtype: Option<FloatDType>,
}

/// A head's projection of its own: `hidden · weightᵀ`, plus a bias if it
/// has one, onto `[n_rows, d_model]` rows.
///
/// The weight is a [`TokenTable`], `[n_rows, d_model]` as a checkpoint
/// stores an output projection, and chunked when one buffer of the device
/// cannot hold it. Its paths are a `Linear`'s (`weight`, `bias`); it is not
/// one, so a load does not transpose it.
///
/// ## Discussion
///
/// The layout is `transformers`' `lm_head`'s, an `nn.Linear`, whose weight is
/// `[n_rows, d_model]`.
#[derive(Module, Debug)]
pub struct LmProjection {
    /// `[n_rows, d_model]`.
    pub weight: TokenTable,

    /// `[n_rows]`, if it has one.
    pub bias: Option<Param<Tensor<1>>>,
}

impl LmProjection {
    /// The logits.
    ///
    /// # Arguments
    /// * `hidden` - `[batch, seq, d_model]`.
    ///
    /// # Returns
    /// `[batch, seq, n_rows]`.
    pub fn forward(
        &self,
        hidden: Tensor<3>,
    ) -> Tensor<3> {
        let y = self.weight.unembed(hidden);
        match &self.bias {
            Some(bias) => y + bias.val().unsqueeze::<3>(),
            None => y,
        }
    }
}

impl LmHeadMeta for LmHead {
    fn n_vocab(&self) -> usize {
        self.vocab.unwrap_or(self.n_rows)
    }

    fn is_tied(&self) -> bool {
        self.proj.is_none()
    }
}

impl LmHead {
    /// The logits.
    ///
    /// # Arguments
    /// * `hidden` - `[batch, seq, d_model]`.
    /// * `table` - the `[n_rows, d_model]` token table a tied head projects
    ///   onto; a head of its own ignores it, and may be handed none.
    ///
    /// # Returns
    /// `[batch, seq, n_vocab]`.
    ///
    /// # Panics
    /// If the head is tied and handed no table.
    pub fn forward(
        &self,
        hidden: Tensor<3>,
        table: Option<&TokenTable>,
    ) -> Tensor<3> {
        let [batch, seq] = crate::contracts::unpack_shape_contract!(
            ["batch", "seq", "d_model"],
            &hidden.dims(),
            &["batch", "seq"],
        );
        #[cfg(not(any(debug_assertions, test)))]
        let _ = (batch, seq);
        let y = match &self.proj {
            Some(proj) => proj.forward(hidden),
            None => table
                .expect("a tied head is handed its token table")
                .unembed(hidden),
        };
        let y = match self.vocab {
            Some(vocab) if vocab < y.dims()[2] => y.slice_dim(2, 0..vocab),
            _ => y,
        };
        let y = match self.softcap {
            Some(cap) => y.div_scalar(cap).tanh().mul_scalar(cap),
            None => y,
        };
        let y = match self.logits_dtype {
            Some(dtype) => y.cast(DType::from(dtype)),
            None => y,
        };
        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            ["batch", "seq", "n_vocab"],
            &y.dims(),
            &[("batch", batch), ("seq", seq), ("n_vocab", self.n_vocab())]
        );
        y
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::{
        Distribution,
        Tolerance,
    };
    use serial_test::serial;

    use super::*;
    use crate::{
        errors::testing::ErrorMatcher,
        ops::embedding::unembed,
        support::testing::{
            ROUNDING,
            assert_tensors_close,
            cpu_device,
            seeded_tensor,
        },
    };

    fn table_tensor(device: &Device) -> Tensor<2> {
        seeded_tensor::<2>(1, [12, 4], Distribution::Default, device)
    }

    fn table(device: &Device) -> TokenTable {
        table_tensor(device).into()
    }

    fn hidden(device: &Device) -> Tensor<3> {
        seeded_tensor::<3>(2, [2, 3, 4], Distribution::Default, device)
    }

    /// A tied head projects onto the table: `hidden · tableᵀ`.
    #[test]
    #[serial]
    fn test_tied() {
        let device = cpu_device();
        let head: LmHead = LmHeadConfig::new(4, 12).init(&device);
        assert!(head.is_tied() && head.proj.is_none());
        assert_eq!(head.n_vocab(), 12);
        let (table, hidden) = (table(&device), hidden(&device));
        assert_tensors_close(
            &head.forward(hidden.clone(), Some(&table)),
            &unembed(table_tensor(&device), hidden),
            Tolerance::default(),
        );
    }

    /// A head of its own is its projection, bias and all; the table is not
    /// read.
    #[test]
    #[serial]
    fn test_own() {
        let device = cpu_device();
        let head: LmHead = LmHeadConfig::new(4, 12)
            .with_tied(false)
            .with_bias(true)
            .init(&device);
        let proj = head.proj.as_ref().expect("its own projection");
        assert!(proj.bias.is_some());
        let hidden = hidden(&device);
        assert_tensors_close(
            &head.forward(hidden.clone(), Some(&table(&device))),
            &proj.forward(hidden),
            Tolerance::default(),
        );
    }

    /// A projection in chunks, bias and all, is the whole projection.
    #[test]
    #[serial]
    fn test_own_chunked() {
        let device = cpu_device();
        let head: LmHead = LmHeadConfig::new(4, 12)
            .with_tied(false)
            .with_bias(true)
            .with_chunk_rows(Some(5))
            .init(&device);
        let proj = head.proj.as_ref().expect("its own projection");
        assert_eq!(proj.weight.chunk_rows(), [5, 5, 2]);
        let rows: Vec<Tensor<2>> = proj.weight.params().iter().map(|p| p.val()).collect();
        let whole = LmProjection {
            weight: Tensor::cat(rows, 0).into(),
            bias: proj.bias.clone(),
        };
        let hidden = hidden(&device);
        assert_tensors_close(
            &head.forward(hidden.clone(), None),
            &whole.forward(hidden),
            ROUNDING,
        );
    }

    /// The slice keeps the first `vocab` logits, then the soft-cap bounds
    /// them by `c`, then they leave in the logits' dtype.
    #[test]
    #[serial]
    fn test_slice_softcap_and_dtype() {
        let device = cpu_device();
        let (table, hidden) = (table(&device), hidden(&device));
        let cap = 0.5;
        let head: LmHead = LmHeadConfig::new(4, 12)
            .with_vocab(Some(10))
            .with_softcap(Some(cap))
            .with_logits_dtype(Some(FloatDType::F32))
            .init(&device);
        assert_eq!(head.n_vocab(), 10);
        let logits = head.forward(hidden.clone(), Some(&table));
        assert_eq!(logits.dims(), [2, 3, 10]);
        assert_eq!(logits.dtype(), DType::F32);
        let raw = unembed(table_tensor(&device), hidden).slice_dim(2, 0..10);
        assert!(
            raw.clone().abs().max().into_scalar::<f32>() > cap as f32,
            "the cap binds"
        );
        assert_tensors_close(
            &logits,
            &raw.div_scalar(cap).tanh().mul_scalar(cap),
            Tolerance::default(),
        );
    }

    /// A slice wider than the rows is refused.
    #[test]
    #[serial]
    fn test_vocab_within_rows() {
        ErrorMatcher::constraint()
            .message_contains("vocab")
            .assert_err(
                &LmHeadConfig::new(4, 12)
                    .with_vocab(Some(13))
                    .try_init(&cpu_device()),
            );
    }
}
