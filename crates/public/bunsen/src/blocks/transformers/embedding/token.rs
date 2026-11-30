//! The token embedding.

use burn::{
    Tensor,
    config::Config,
    module::Module,
    nn::Initializer,
    prelude::Int,
    tensor::Device,
};

use crate::{
    blocks::{
        norm::{
            BunsenNormalization,
            BunsenNormalizationConfig,
        },
        transformers::embedding::{
            TokenTable,
            TokenTableConfig,
            TokenTableMeta,
        },
    },
    burner::{
        module::ModuleInit,
        tensor::round_scalar_to_dtype,
    },
    errors::{
        BunsenResult,
        ConstraintError,
        Rule,
    },
    ops::norm::RmsNormOptions,
};

/// Common meta for [`TokenEmbedding`] and [`TokenEmbeddingConfig`].
pub trait TokenEmbeddingMeta {
    /// The vocabulary: the table's rows.
    fn n_vocab(&self) -> usize;

    /// The embedding's width: the table's columns.
    fn d_model(&self) -> usize;
}

/// Config for [`TokenEmbedding`].
///
/// ## Discussion
///
/// - nanochat's `norm(wte(idx))` is a parameter-free RMS norm on each row
///   ([`TokenEmbeddingConfig::norm_eps`]).
/// - `ModernBERT` normalizes each row with a `LayerNorm` without a bias
///   ([`TokenEmbeddingConfig::norm`]).
/// - Gemma scales each row by `√d_model` ([`TokenEmbeddingConfig::scale`]).
#[derive(Config, Debug)]
pub struct TokenEmbeddingConfig {
    /// The vocabulary: the table's rows.
    pub n_vocab: usize,

    /// The embedding's width.
    pub d_model: usize,

    /// The epsilon of a parameter-free RMS norm on each looked-up row;
    /// `None`, no norm.
    #[config(default = "None")]
    pub norm_eps: Option<f64>,

    /// A norm with parameters on each looked-up row, sized to `d_model` at
    /// init (a `LayerNorm` without a bias, say); `None`, none. A
    /// config sets at most one of it and [`norm_eps`](Self::norm_eps).
    #[config(default = "None")]
    pub norm: Option<BunsenNormalizationConfig>,

    /// A scale on each looked-up row, after any norm (`√d_model`, say);
    /// `None`, no scale.
    #[config(default = "None")]
    pub scale: Option<f64>,

    /// The table's initializer.
    #[config(default = "Initializer::Normal { mean: 0.0, std: 1.0 }")]
    pub initializer: Initializer,

    /// The table's rows per chunk ([`TokenTableConfig::chunk_rows`]); `None`,
    /// whole unless the device cannot hold it in one buffer.
    #[config(default = "None")]
    pub chunk_rows: Option<usize>,
}

impl TokenEmbeddingConfig {
    /// The table's config.
    pub fn table(&self) -> TokenTableConfig {
        TokenTableConfig::new(self.n_vocab, self.d_model)
            .with_chunk_rows(self.chunk_rows)
            .with_initializer(self.initializer.clone())
    }
}

impl TokenEmbeddingMeta for TokenEmbeddingConfig {
    fn n_vocab(&self) -> usize {
        self.n_vocab
    }

    fn d_model(&self) -> usize {
        self.d_model
    }
}

impl ModuleInit<TokenEmbedding> for TokenEmbeddingConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<TokenEmbedding> {
        if let (Some(eps), Some(norm)) = (self.norm_eps, &self.norm) {
            return Err(ConstraintError::new(
                "TokenEmbeddingConfig",
                "norm",
                Rule::Custom(format!(
                    "at most one of norm_eps ({eps}) and norm ({norm:?})"
                )),
            )
            .into());
        }
        Ok(TokenEmbedding {
            weight: self.table().try_init(device)?,
            norm_eps: self.norm_eps,
            norm: self
                .norm
                .clone()
                .map(|norm| norm.with_num_features(self.d_model).try_init(device))
                .transpose()?,
            scale: self.scale,
        })
    }
}

/// A token embedding: a table's rows looked up by id, then, as configured,
/// normalized (a parameter-free RMS norm, or a norm with parameters) and
/// scaled.
///
/// The table is `weight`, as in burn's `Embedding`, so a checkpoint's
/// `embed_tokens.weight` loads as it would there; a table one buffer of the
/// device cannot hold is chunked ([`TokenTable`]), and loads from the same
/// tensor. The scale is rounded to the
/// table's dtype before it is applied, as `transformers` casts it: in
/// bf16, `√1152` is `34.0`.
///
/// Built by [`TokenEmbeddingConfig`].
///
/// ## Discussion
///
/// The scale's rounding follows `transformers`' Gemma, whose `√d_model`
/// scale it casts to the table's dtype.
#[derive(Module, Debug)]
pub struct TokenEmbedding {
    /// `[n_vocab, d_model]`: the table.
    pub weight: TokenTable,

    /// The epsilon of the norm on each row, if there is one.
    #[module(skip)]
    pub norm_eps: Option<f64>,

    /// The norm with parameters on each row, if there is one.
    pub norm: Option<BunsenNormalization>,

    /// The scale on each row, if there is one.
    #[module(skip)]
    pub scale: Option<f64>,
}

impl TokenEmbeddingMeta for TokenEmbedding {
    fn n_vocab(&self) -> usize {
        self.weight.n_rows()
    }

    fn d_model(&self) -> usize {
        self.weight.d_model()
    }
}

impl TokenEmbedding {
    /// The scale as applied: rounded to the table's dtype.
    pub fn applied_scale(&self) -> Option<f64> {
        let dtype = self.weight.dtype();
        self.scale.map(|scale| round_scalar_to_dtype(scale, dtype))
    }

    /// Embeds tokens.
    ///
    /// # Arguments
    /// * `ids` - `[batch, seq]`.
    ///
    /// # Returns
    /// `[batch, seq, d_model]`, in the table's dtype.
    pub fn forward(
        &self,
        ids: Tensor<2, Int>,
    ) -> Tensor<3> {
        #[cfg(any(debug_assertions, test))]
        let [batch, seq] = crate::contracts::unpack_shape_contract!(["batch", "seq"], &ids.dims());
        let x = self.weight.lookup(ids);
        let x = match self.norm_eps {
            Some(eps) => RmsNormOptions::default().with_eps(eps as f32).norm(x),
            None => x,
        };
        let x = match &self.norm {
            Some(norm) => norm.forward(x),
            None => x,
        };
        let x = match self.applied_scale() {
            Some(scale) => x.mul_scalar(scale),
            None => x,
        };
        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            ["batch", "seq", "d_model"],
            &x.dims(),
            &[("batch", batch), ("seq", seq), ("d_model", self.d_model())]
        );
        x
    }
}

#[cfg(test)]
mod tests {
    use burn::{
        module::Param,
        tensor::{
            TensorData,
            Tolerance,
        },
    };
    use serial_test::serial;

    use super::*;
    use crate::support::testing::{
        cpu_device,
        expect_variant,
    };

    fn table(device: &Device) -> TokenEmbedding {
        let mut embedding: TokenEmbedding = TokenEmbeddingConfig::new(3, 2).init(device);
        embedding.weight =
            Tensor::<2>::from_floats([[1.0, 2.0], [3.0, -4.0], [0.5, 0.5]], device).into();
        embedding
    }

    /// Without a norm or a scale, a row is the table's.
    #[test]
    #[serial]
    fn test_lookup() {
        let device = cpu_device();
        let embedding = table(&device);
        assert_eq!((embedding.n_vocab(), embedding.d_model()), (3, 2));
        let ids = Tensor::<2, Int>::from_ints([[1, 0, 1]], &device);
        embedding.forward(ids).into_data().assert_eq(
            &TensorData::from([[[3.0f32, -4.0], [1.0, 2.0], [3.0, -4.0]]]),
            false,
        );
    }

    /// The norm makes each row's mean square one, and the scale follows it.
    #[test]
    #[serial]
    fn test_norm_then_scale() {
        let device = cpu_device();
        let mut embedding = table(&device);
        embedding.norm_eps = Some(0.0);
        embedding.scale = Some(2.0);
        let ids = Tensor::<2, Int>::from_ints([[1, 2]], &device);
        // [3, -4]: rms 3.5355; [0.5, 0.5]: rms 0.5.
        let r = (12.5f32).sqrt();
        embedding.forward(ids).into_data().assert_approx_eq::<f32>(
            &TensorData::from([[[6.0 / r, -8.0 / r], [2.0, 2.0]]]),
            Tolerance::default(),
        );
    }

    /// The scale is rounded to the table's dtype
    /// ([`round_scalar_to_dtype`]), as `transformers` rounds it.
    #[test]
    #[serial]
    fn test_scale_rounds_to_the_table_dtype() {
        let s = 1152f64.sqrt();
        let device = cpu_device();
        let mut embedding = table(&device);
        embedding.scale = Some(s);
        assert_eq!(embedding.applied_scale(), Some(s as f32 as f64));
    }

    /// A norm with parameters is the seam's on each row, sized to the
    /// width, its gain under `norm` (a store that skips enum variants loads
    /// a checkpoint's `norm.weight` there); a config may not ask for both
    /// norms.
    #[test]
    #[serial]
    fn test_norm_with_parameters() {
        use crate::blocks::norm::BunsenLayerNormConfig;

        let device = cpu_device();
        let config = TokenEmbeddingConfig::new(3, 2).with_norm(Some(
            BunsenNormalizationConfig::Layer(BunsenLayerNormConfig::new(0).with_bias(false)),
        ));
        let mut embedding: TokenEmbedding = config.init(&device);
        embedding.weight = table(&device).weight;
        expect_variant!(
            let Some(BunsenNormalization::Layer(norm)) = &mut embedding.norm,
            "a layer norm",
        );
        assert!(norm.beta.is_none(), "no bias");
        norm.gamma = Param::from_tensor(Tensor::from_floats([2.0, 0.5], &device));
        #[cfg(feature = "store")]
        {
            use burn::store::ModuleSnapshot;

            let names = |skip_enum_variants: bool| -> Vec<String> {
                embedding
                    .collect(None, None, skip_enum_variants)
                    .into_iter()
                    .map(|t| t.name)
                    .collect()
            };
            assert_eq!(names(false), ["weight.Whole", "norm.Layer.gamma"]);
            assert_eq!(names(true), ["weight", "norm.gamma"]);
        }

        // [3, -4]: mean -0.5, variance 12.25, so (±3.5 / 3.5) · gain.
        let ids = Tensor::<2, Int>::from_ints([[1]], &device);
        embedding.forward(ids).into_data().assert_approx_eq::<f32>(
            &TensorData::from([[[2.0f32, -0.5]]]),
            Tolerance::rel_abs(1e-4, 1e-4),
        );

        let both = TokenEmbeddingConfig::new(3, 2)
            .with_norm_eps(Some(1e-6))
            .with_norm(Some(BunsenNormalizationConfig::Identity));
        assert!(
            ModuleInit::<TokenEmbedding>::try_init(&both, &device)
                .unwrap_err()
                .to_string()
                .contains("at most one of norm_eps")
        );
    }
}
