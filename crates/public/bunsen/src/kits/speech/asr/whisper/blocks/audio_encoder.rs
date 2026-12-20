use burn::{
    Tensor,
    config::Config,
    module::{
        Module,
        Param,
    },
    nn::{
        PaddingConfig1d,
        conv::Conv1dConfig,
    },
    prelude::s,
    tensor::{
        Device,
        Distribution,
        FloatDType,
    },
};

use super::WHISPER_DEFAULT_D_HEAD;
use crate::{
    blocks::{
        activation::BunsenActivationConfig,
        conv::ConvBlock1dConfig,
        maps::{
            MapSeq1d,
            MapSeq1dConfig,
            MapSeq1dMeta,
        },
        mlp::BunsenMlpConfig,
        norm::{
            BunsenLayerNormConfig,
            BunsenNormalizationConfig,
        },
        transformers::{
            attention::csa::{
                AttentionMask,
                CausalSelfAttentionConfig,
                CausalSelfAttentionMeta,
            },
            decoders::{
                causal::CausalDecoderBlockConfig,
                stack::{
                    DecoderStack,
                    DecoderStackMeta,
                    UniformStackConfig,
                },
            },
            embedding::RotaryEmbeddingConfig,
        },
    },
    burner::module::{
        CanonicalKeys,
        CoercesInput,
        InputDTypes,
        ModuleInit,
        Rekey,
        ResultDType,
    },
    errors::BunsenResult,
};

/// The conv head's stride: it halves the mel sequence, so one encoder
/// position covers this many mel frames. It is also what makes one
/// timestamp token one encoder position: the token step is this many hops.
pub const WHISPER_ENCODER_STRIDE: usize = 2;

/// Common meta for [`WhisperAudioEncoder`] and [`WhisperAudioEncoderConfig`].
pub trait WhisperAudioEncoderMeta {
    /// Returns the Mel-scale frequency resolution.
    fn n_mels(&self) -> usize;

    /// Returns the max audio context size.
    ///
    /// Due to the stride reduction of the conv layers, the max context is
    /// twice the internal positional embedding.
    fn max_context(&self) -> usize;

    /// The embedding size of the model.
    fn d_model(&self) -> usize;

    /// Returns the number of heads.
    fn n_heads(&self) -> usize;

    /// Returns the number of layers.
    fn n_layers(&self) -> usize;
}

/// Config for [`WhisperAudioEncoder`].
#[derive(Config, Debug)]
pub struct WhisperAudioEncoderConfig {
    /// The Mel-scale frequency resolution.
    pub n_mels: usize,

    /// The embedding size of the model.
    pub d_model: usize,

    /// Max audio context size.
    ///
    /// Due to the stride reduction of the conv layers, the max context is
    /// twice the internal positional embedding.
    pub max_context: usize,

    /// Number of Audio Layers.
    pub n_layers: usize,

    /// Head Dimensionality.
    #[config(default = "WHISPER_DEFAULT_D_HEAD")]
    pub d_head: usize,

    /// Head Activation.
    #[config(default = "BunsenActivationConfig::Gelu")]
    pub head_activation: BunsenActivationConfig,
}

impl WhisperAudioEncoderMeta for WhisperAudioEncoderConfig {
    fn n_mels(&self) -> usize {
        self.n_mels
    }

    fn d_model(&self) -> usize {
        self.d_model
    }

    fn max_context(&self) -> usize {
        self.max_context
    }

    /// `d_model / d_head`; 0 for a zero `d_head`.
    fn n_heads(&self) -> usize {
        self.d_model.checked_div(self.d_head).unwrap_or(0)
    }

    fn n_layers(&self) -> usize {
        self.n_layers
    }
}

impl ModuleInit<WhisperAudioEncoder> for WhisperAudioEncoderConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<WhisperAudioEncoder> {
        let pos_ctx = self.max_context / WHISPER_ENCODER_STRIDE;

        Ok(WhisperAudioEncoder {
            head: MapSeq1dConfig::convs(vec![
                ConvBlock1dConfig::new(
                    Conv1dConfig::new(self.n_mels, self.d_model, 3)
                        .with_padding(PaddingConfig1d::Explicit(1, 1)),
                ),
                ConvBlock1dConfig::new(
                    Conv1dConfig::new(self.d_model, self.d_model, 3)
                        .with_padding(PaddingConfig1d::Explicit(1, 1))
                        .with_stride(WHISPER_ENCODER_STRIDE),
                ),
            ])
            .with_act(self.head_activation.clone())
            .try_init(device)?,

            positional_embedding: Param::from_tensor(Tensor::random(
                [pos_ctx, self.d_model],
                Distribution::Normal(0.0, 1.0),
                device,
            )),

            stack: self.stack().try_init(device)?,
        })
    }
}

impl WhisperAudioEncoderConfig {
    /// The encoder layers and the final norm: pre-norm layers whose
    /// attention sees every position and carries no rotary positions (the
    /// input carries absolute ones), its projections biased but the key
    /// (as Whisper's are), and a `4 d_model` `GELU` MLP.
    pub fn stack(&self) -> UniformStackConfig {
        let d = self.d_model;
        let heads = self.n_heads();
        let norm = BunsenNormalizationConfig::Layer(BunsenLayerNormConfig::new(0));
        UniformStackConfig::new(
            self.n_layers,
            CausalDecoderBlockConfig::new(
                CausalSelfAttentionConfig::new(heads, heads, d)
                    .with_head_dim(Some(self.d_head))
                    .with_norm(None)
                    .with_qkv_bias(true)
                    .with_key_bias(Some(false))
                    .with_output_bias(true)
                    .with_mask(AttentionMask::Bidirectional)
                    .into(),
                BunsenMlpConfig::expansion(d, 4)
                    .with_act(BunsenActivationConfig::Gelu)
                    .with_bias(true)
                    .into(),
            )
            .with_norm(norm.clone()),
            norm,
            RotaryEmbeddingConfig::unrotated(self.d_head),
        )
    }
}

/// Whisper Audio Encoder.
///
/// Encodes a log-Mel spectrogram into audio feature states.
///
/// Built by [`WhisperAudioEncoderConfig`].
#[derive(Module, Debug)]
pub struct WhisperAudioEncoder {
    /// The head conv stack; a stride-2 down-sampling sequence of
    /// [`ConvBlock1d`](crate::blocks::conv::ConvBlock1d) modules.
    pub head: MapSeq1d,

    /// The positional embedding.
    pub positional_embedding: Param<Tensor<2>>,

    /// The encoder layers and the final `LayerNorm` (canonically `blocks.*`
    /// and `ln_post.*`, Whisper's own names).
    pub stack: DecoderStack,
}

impl WhisperAudioEncoderMeta for WhisperAudioEncoder {
    fn n_mels(&self) -> usize {
        self.head.in_channels().unwrap_or_default()
    }

    fn d_model(&self) -> usize {
        self.stack.d_model()
    }

    fn max_context(&self) -> usize {
        let pos_ctx = self.positional_embedding.val().dims()[0];
        // Due to the stride reduction of the conv layers, the max context is
        // twice the internal positional embedding.
        pos_ctx * WHISPER_ENCODER_STRIDE
    }

    /// The first layer's attention's; 0 with no layers.
    fn n_heads(&self) -> usize {
        self.stack
            .layers
            .first()
            .map_or(0, |layer| layer.attn.branch.attention().n_heads())
    }

    fn n_layers(&self) -> usize {
        self.stack.n_layers()
    }
}

impl InputDTypes for WhisperAudioEncoder {
    /// The dtype its parameters were loaded in, and so the one it computes
    /// in.
    fn preferred_dtype(&self) -> FloatDType {
        FloatDType::from(self.positional_embedding.dtype())
    }
}

/// [`forward`](WhisperAudioEncoder::forward) casts its mel input
/// ([`forward_head`](WhisperAudioEncoder::forward_head)).
impl CoercesInput for WhisperAudioEncoder {}

impl ResultDType for WhisperAudioEncoder {
    /// Its own, whatever the input's: the features stay in the model's dtype
    /// ([`forward`](WhisperAudioEncoder::forward)).
    fn result_dtype(
        &self,
        _input: FloatDType,
    ) -> FloatDType {
        self.preferred_dtype()
    }
}

impl WhisperAudioEncoder {
    /// Forward pass through the audio encoder.
    ///
    /// # Arguments
    /// * `x`: The input audio spectrogram `[batch, n_mels, seq]`, in any float
    ///   dtype. The mel front end works in the backend's default float;
    ///   [`forward_head`](Self::forward_head) casts to
    ///   [`preferred_dtype`](InputDTypes::preferred_dtype).
    ///
    /// # Returns
    /// `[batch, seq, n_audio_states]`, in the encoder's
    /// [`preferred_dtype`](InputDTypes::preferred_dtype).
    ///
    /// These features are not an interface value: they are the decoder's
    /// input, and the source of its cross-attention cache. Widening them
    /// here would only have the decoder narrow them again, and would put
    /// the bulk of that cache at the wrong precision, so they stay in the
    /// model's.
    pub fn forward(
        &self,
        x: Tensor<3>,
    ) -> Tensor<3> {
        let x = self.forward_head(x);

        let x = self.embed(x);
        self.stack.encoder_forward(x, None)
    }

    /// Forward pass through the audio encoder head.
    ///
    /// The encoder's one tensor entry point: `x` is cast to
    /// [`preferred_dtype`](InputDTypes::preferred_dtype) here, and everything
    /// downstream of it is in the model's precision.
    ///
    /// # Arguments
    /// * `x`: The input audio spectrogram `[batch, n_mels, seq]`, in any float
    ///   dtype.
    ///
    /// # Returns
    /// `[batch, seq, d_model]`.
    pub fn forward_head(
        &self,
        x: Tensor<3>,
    ) -> Tensor<3> {
        let x = self.coerce_input(x);

        #[cfg(any(debug_assertions, test))]
        let [batch] = crate::contracts::unpack_shape_contract!(
            ["batch", "n_mels", "seq_len"],
            &x,
            &["batch"],
            &[("n_mels", self.n_mels())],
        );
        let seq_len = x.dims()[2];

        assert!(
            seq_len <= self.max_context(),
            "Audio length {} cannot exceed {}.",
            seq_len,
            self.max_context()
        );

        let x = self.head.forward(x);

        let x = x.swap_dims(1, 2);

        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            ["batch", "len", "d_model"],
            &x,
            &[
                ("batch", batch),
                ("len", self.head.try_output_length(seq_len).unwrap()),
                ("d_model", self.d_model()),
            ],
        );

        x
    }

    /// Add the positional embedding.
    ///
    /// # Arguments
    /// * `x`: The input audio spectrogram `[batch, n_mels, seq]`.
    ///
    /// # Returns
    /// `[batch, seq, d_model]`.
    pub fn embed(
        &self,
        x: Tensor<3>,
    ) -> Tensor<3> {
        let k = x.dims()[1];
        x + self
            .positional_embedding
            .val()
            .slice(s![0..k])
            .unsqueeze::<3>()
    }
}

impl CanonicalKeys for WhisperAudioEncoder {
    fn canonical_rekey(&self) -> Rekey {
        // Whisper's names for the layers and the final norm, onto the
        // stack's, each layer's by its canonical names.
        Rekey::keep_rest()
            .mount(
                "blocks.",
                "stack.layers.",
                self.stack.layers.canonical_rekey(),
            )
            .rename("ln_post.", "stack.norm.")
    }
}

#[cfg(test)]
mod tests {
    use serial_test::serial;

    use super::*;
    use crate::{
        contracts::assert_shape_contract,
        support::testing::{
            guarded_performance_device,
            seeded_tensor,
        },
    };

    /// A config of a zero head width counts no heads.
    #[test]
    fn test_zero_head_width_has_no_heads() {
        let config = WhisperAudioEncoderConfig::new(80, 128, 100, 2).with_d_head(0);
        assert_eq!(config.n_heads(), 0);
    }

    /// `WhisperAudioEncoderConfig` and `WhisperAudioEncoder` answer the
    /// geometry they were built with, and the encoder maps `[batch, n_mels, k]`
    /// mels to `[batch, k / 2, d_model]`.
    #[test]
    #[serial]
    fn test_audio_encoder_forward() {
        let (device, _memory) = guarded_performance_device();

        let d_model = 128;
        let n_mels = 256;
        let max_audio_ctx = 100;

        let n_audio_layers = 2;

        let config = WhisperAudioEncoderConfig::new(n_mels, d_model, max_audio_ctx, n_audio_layers);
        let n_audio_heads = config.n_heads();

        assert_eq!(config.n_mels(), n_mels);
        assert_eq!(config.d_model(), d_model);
        assert_eq!(config.max_context(), max_audio_ctx);
        assert_eq!(config.n_heads(), n_audio_heads);
        assert_eq!(config.n_layers(), n_audio_layers);

        let encoder: WhisperAudioEncoder = config.init(&device);

        assert_eq!(encoder.n_mels(), n_mels);
        assert_eq!(encoder.d_model(), d_model);
        assert_eq!(encoder.max_context(), max_audio_ctx);
        assert_eq!(encoder.n_heads(), n_audio_heads);
        assert_eq!(encoder.n_layers(), n_audio_layers);

        let batch = 2;
        let k = max_audio_ctx / 2;
        let x: Tensor<3> = seeded_tensor(101, [batch, n_mels, k], Default::default(), &device);

        let output = encoder.forward(x.clone());

        assert_shape_contract!(
            ["batch", "seq", "d_model"],
            &output,
            &[("batch", batch), ("seq", k / 2), ("d_model", d_model),],
        );
    }

    /// The encoder coerces its mel input: an f32 input to an f16 encoder
    /// gives what an f16 input does.
    #[test]
    #[serial]
    fn test_encoder_coerces_its_input() {
        use burn::{
            module::Module,
            tensor::{
                DType,
                Distribution,
            },
        };

        use crate::{
            burner::module::DTypeMapper,
            support::testing::{
                assert_coerces_input,
                cpu_device,
            },
        };

        let device = cpu_device();
        let encoder: WhisperAudioEncoder =
            WhisperAudioEncoderConfig::new(8, 64, 16, 1).init(&device);
        let encoder = encoder.map(&mut DTypeMapper::new(DType::F16));
        let mel: Tensor<3> = seeded_tensor(102, [1, 8, 16], Distribution::Default, &device);
        assert_coerces_input(&encoder, mel, |e, x| e.forward(x), 0.0);
    }

    /// A config built from its required fields takes the default head width,
    /// [`WHISPER_DEFAULT_D_HEAD`].
    #[test]
    fn test_d_head_defaults() {
        assert_eq!(
            WhisperAudioEncoderConfig::new(80, 384, 1500, 4).d_head,
            WHISPER_DEFAULT_D_HEAD
        );
    }
}
