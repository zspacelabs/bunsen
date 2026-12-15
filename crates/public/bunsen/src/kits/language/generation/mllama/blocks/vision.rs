//! Mllama's vision encoder: [`MllamaVisionModel`].

use alloc::{
    vec,
    vec::Vec,
};
use core::f64::consts::FRAC_PI_4;

use burn::{
    Tensor,
    config::Config,
    module::{
        Module,
        Param,
    },
    nn::{
        Embedding,
        EmbeddingConfig,
        Initializer,
    },
    prelude::{
        Bool,
        Int,
        s,
    },
    tensor::Device,
};

use crate::{
    blocks::{
        activation::BunsenActivationConfig,
        images::patching::patch_embed::{
            PatchEmbed,
            PatchEmbedConfig,
        },
        mlp::BunsenMlpConfig,
        norm::{
            BunsenLayerNormConfig,
            BunsenNormalization,
            BunsenNormalizationConfig,
        },
        transformers::{
            attention::csa::{
                AttentionMask,
                CausalSelfAttentionConfig,
            },
            decoders::{
                causal::CausalDecoderBlockConfig,
                stack::{
                    DecoderStack,
                    DecoderStackSides,
                    UniformStackConfig,
                },
            },
            embedding::RotaryEmbeddingConfig,
        },
    },
    burner::{
        module::{
            CanonicalKeys,
            ModuleInit,
            Rekey,
            ToStructureConfig,
        },
        tensor::Widening,
    },
    contracts::unpack_shape_contract,
    errors::{
        BunsenResult,
        ConstraintError,
        Rule,
    },
};

/// [`MllamaVisionModel`] Meta: its width, its tiles' tokens, and its
/// output width.
///
/// Implemented by [`MllamaVisionConfig`] and [`MllamaVisionModel`].
pub trait MllamaVisionMeta {
    /// The encoder's width.
    fn d_model(&self) -> usize;

    /// The tiles an image is cut into, at most.
    fn max_tiles(&self) -> usize;

    /// A tile's tokens: its patches and the class token.
    fn n_tokens(&self) -> usize;

    /// The local layers whose outputs are concatenated with the last global
    /// layer's, in order.
    fn intermediate_layers(&self) -> &[usize];

    /// A tile's tokens padded to a multiple of 8, as the encoder runs them.
    fn n_padded_tokens(&self) -> usize {
        self.n_tokens().next_multiple_of(8)
    }

    /// The output width: the last layer's and each intermediate layer's.
    fn d_output(&self) -> usize {
        self.d_model() * (1 + self.intermediate_layers().len())
    }
}

/// Config for [`MllamaVisionModel`].
///
/// Implements [`MllamaVisionMeta`].
#[derive(Config, Debug)]
pub struct MllamaVisionConfig {
    /// The encoder's width.
    pub d_model: usize,

    /// The attention heads.
    pub n_heads: usize,

    /// The feed-forward's hidden width.
    pub d_ff: usize,

    /// The local layers: over each tile's tokens and its neighbours', every
    /// tile at once.
    pub n_layers: usize,

    /// The global layers, after the local ones, gated.
    pub n_global_layers: usize,

    /// A tile's side, in pixels.
    pub image_size: usize,

    /// A patch's side, in pixels.
    pub patch_size: usize,

    /// The input channels.
    #[config(default = 3)]
    pub n_channels: usize,

    /// The tiles an image is cut into, at most.
    #[config(default = 4)]
    pub max_tiles: usize,

    /// The tile arrangements an image may take (`h x w <= max_tiles`): the
    /// aspect-ratio embeddings have a row for each, and a padding row 0.
    #[config(default = 8)]
    pub n_aspect_ratios: usize,

    /// The local layers whose outputs are concatenated with the last
    /// global layer's, in order.
    pub intermediate_layers: Vec<usize>,

    /// The layer norms' epsilon, inside the layers.
    #[config(default = 1e-5)]
    pub norm_eps: f64,
}

impl MllamaVisionMeta for MllamaVisionConfig {
    fn d_model(&self) -> usize {
        self.d_model
    }

    fn max_tiles(&self) -> usize {
        self.max_tiles
    }

    /// The patches of a tile's side squared, and the class token; the
    /// class token alone for a zero patch size.
    fn n_tokens(&self) -> usize {
        let side = self.image_size.checked_div(self.patch_size).unwrap_or(0);
        side * side + 1
    }

    fn intermediate_layers(&self) -> &[usize] {
        &self.intermediate_layers
    }
}

impl MllamaVisionConfig {
    /// A layer of the encoder: pre-norm, `LayerNorm`s, bidirectional
    /// multi-head attention without biases, a GELU MLP with biases; gated
    /// residuals (`tanh(g)`, `g` starting at pi/4) in a global layer.
    pub fn layer(
        &self,
        gated: bool,
    ) -> CausalDecoderBlockConfig {
        let norm = BunsenNormalizationConfig::Layer(
            BunsenLayerNormConfig::new(0).with_epsilon(self.norm_eps),
        );
        CausalDecoderBlockConfig::new(
            CausalSelfAttentionConfig::new(self.n_heads, self.n_heads, self.d_model)
                .with_norm(None)
                .with_mask(AttentionMask::Bidirectional)
                .with_softmax_widening(Widening::F32)
                .into(),
            BunsenMlpConfig::new(self.d_model, self.d_ff, self.d_model)
                .with_act(BunsenActivationConfig::Gelu)
                .with_bias(true)
                .into(),
        )
        .with_norm(norm)
        .with_tanh_gate(gated.then_some(FRAC_PI_4))
    }

    /// A stack of `n` [`layer`](Self::layer)s, unrotated, with no final
    /// norm.
    fn stack(
        &self,
        n: usize,
        gated: bool,
    ) -> UniformStackConfig {
        UniformStackConfig::new(
            n,
            self.layer(gated),
            BunsenNormalizationConfig::Identity,
            RotaryEmbeddingConfig::unrotated(self.d_model / self.n_heads),
        )
    }
}

impl ModuleInit<MllamaVisionModel> for MllamaVisionConfig {
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause, for an intermediate layer past the local
    /// layers or a tile its patches don't divide; as the stacks' and the
    /// norms' own `try_init`.
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<MllamaVisionModel> {
        if let Some(&i) = self
            .intermediate_layers
            .iter()
            .find(|&&i| i >= self.n_layers)
        {
            return Err(ConstraintError::new(
                "MllamaVisionConfig",
                "intermediate_layers",
                Rule::Relation {
                    lhs: ("intermediate_layers[_]".into(), i.to_string()),
                    op: "<",
                    rhs: ("n_layers".into(), self.n_layers.to_string()),
                },
            )
            .into());
        }
        if !self.image_size.is_multiple_of(self.patch_size) {
            return Err(ConstraintError::new(
                "MllamaVisionConfig",
                "image_size",
                Rule::Custom(format!(
                    "a {}-pixel tile in {}-pixel patches",
                    self.image_size, self.patch_size
                )),
            )
            .into());
        }
        let d = self.d_model;
        let scale = (d as f64).powf(-0.5);
        let tokens = self.n_tokens();
        let rows = self.n_aspect_ratios + 1;
        let layer_norm =
            || BunsenNormalizationConfig::Layer(BunsenLayerNormConfig::new(d)).try_init(device);
        Ok(MllamaVisionModel {
            patch_embedding: PatchEmbedConfig::new(
                [self.image_size; 2],
                self.patch_size,
                self.n_channels,
                d,
            )
            .with_bias(false)
            .try_init(device)?,
            class_embedding: Initializer::Normal {
                mean: 0.0,
                std: scale,
            }
            .init([d], device),
            gated_positional_embedding: MllamaPositionEmbedding {
                embedding: Initializer::Normal {
                    mean: 0.0,
                    std: scale,
                }
                .init([tokens, d], device),
                gate: Param::from_tensor(Tensor::zeros([1], device)),
                tile_embedding: EmbeddingConfig::new(rows, self.max_tiles * tokens * d)
                    .init(device),
                max_tiles: self.max_tiles,
            },
            pre_tile_positional_embedding: MllamaTileEmbedding::new(
                rows,
                self.max_tiles,
                d,
                device,
            ),
            post_tile_positional_embedding: MllamaTileEmbedding::new(
                rows,
                self.max_tiles,
                d,
                device,
            ),
            layernorm_pre: layer_norm()?,
            layernorm_post: layer_norm()?,
            transformer: self
                .stack(self.n_layers, false)
                .to_structure()
                .try_init(device)?,
            global_transformer: self
                .stack(self.n_global_layers, true)
                .to_structure()
                .try_init(device)?,
            intermediate_layers: self.intermediate_layers.clone(),
            n_tokens: tokens,
            n_padded_tokens: self.n_padded_tokens(),
        })
    }
}

/// An embedding per tile arrangement, for each of an image's tiles,
/// scaled by `tanh(gate)` and added to every token of its tile: Mllama's
/// `MllamaPrecomputedAspectRatioEmbedding`.
#[derive(Module, Debug)]
pub struct MllamaTileEmbedding {
    /// `[arrangements + 1, max_tiles * d]`: row 0 a padding image's.
    pub embedding: Embedding,

    /// The gate `g`, `[1]`.
    pub gate: Param<Tensor<1>>,

    /// The tiles an image is cut into, at most.
    pub max_tiles: usize,
}

impl MllamaTileEmbedding {
    /// A zero-gated embedding of `rows` arrangements' `max_tiles` rows of
    /// `d`.
    fn new(
        rows: usize,
        max_tiles: usize,
        d: usize,
        device: &Device,
    ) -> Self {
        Self {
            embedding: EmbeddingConfig::new(rows, max_tiles * d).init(device),
            gate: Param::from_tensor(Tensor::zeros([1], device)),
            max_tiles,
        }
    }

    /// `x`, `[n, max_tiles, tokens, d]`, plus each tile's embedding under its
    /// image's `aspect_ratio_ids`, `[n]`.
    pub fn forward(
        &self,
        x: Tensor<4>,
        aspect_ratio_ids: Tensor<1, Int>,
    ) -> Tensor<4> {
        let [n, d] = unpack_shape_contract!(
            ["n", "tiles", "tokens", "d"],
            &x.dims(),
            &["n", "d"],
            &[("tiles", self.max_tiles)]
        );
        let e = self
            .embedding
            .forward(aspect_ratio_ids.unsqueeze_dim(1))
            .reshape([n, self.max_tiles, 1, d]);
        x + e * self.gate.val().tanh().reshape([1, 1, 1, 1])
    }
}

/// A tile's position embedding, `(1 - tanh(g)) · embedding + tanh(g) ·
/// tile_embedding[aspect]`, added to its tokens: a shared table of each
/// token's, and one per tile arrangement for each tile's tokens. Mllama's
/// `MllamaPrecomputedPositionEmbedding`.
#[derive(Module, Debug)]
pub struct MllamaPositionEmbedding {
    /// `[tokens, d]`: each of a tile's tokens' (the class token first).
    pub embedding: Param<Tensor<2>>,

    /// The gate `g`, `[1]`, between the two tables.
    pub gate: Param<Tensor<1>>,

    /// `[arrangements + 1, max_tiles * tokens * d]`.
    pub tile_embedding: Embedding,

    /// The tiles an image is cut into, at most.
    pub max_tiles: usize,
}

impl MllamaPositionEmbedding {
    /// `x`, `[n, max_tiles, tokens, d]`, plus the position embedding of its
    /// images' `aspect_ratio_ids`, `[n]`.
    pub fn forward(
        &self,
        x: Tensor<4>,
        aspect_ratio_ids: Tensor<1, Int>,
    ) -> Tensor<4> {
        let [n, tokens, d] = unpack_shape_contract!(
            ["n", "tiles", "tokens", "d"],
            &x.dims(),
            &["n", "tokens", "d"],
            &[("tiles", self.max_tiles)]
        );
        let g = self.gate.val().tanh().reshape([1, 1, 1, 1]);
        let shared = self.embedding.val().reshape([1, 1, tokens, d]);
        let tiles = self
            .tile_embedding
            .forward(aspect_ratio_ids.unsqueeze_dim(1))
            .reshape([n, self.max_tiles, tokens, d]);
        x + shared * (g.clone().neg() + 1.0) + tiles * g
    }
}

/// Mllama's vision encoder (`MllamaVisionModel`): an image's tiles, each
/// cut into patches with a class token, through local layers over all of
/// an image's tiles' tokens, then gated global layers; the output is the
/// last layer's, each token's concatenated with the
/// [`intermediate_layers`](MllamaVisionMeta::intermediate_layers)'.
///
/// Built by [`MllamaVisionConfig`].
/// Implements [`MllamaVisionMeta`].
///
/// ## Discussion
///
/// Each tile's tokens are padded to a multiple of 8 before the layers, and
/// the padding (with every token of a padding tile) is hidden from the
/// padding alone: the real tokens attend to it. That is `transformers`'
/// mask (`_prepare_aspect_ratio_attention_mask`), kept as it is. An image
/// with no real tile (a padding image in a batch) is all padding: its tokens
/// see nothing, where `transformers`' see everything.
#[derive(Module, Debug)]
pub struct MllamaVisionModel {
    /// The patches' projection: `[d, channels, patch, patch]`, no bias.
    pub patch_embedding: PatchEmbed,

    /// The class token, `[d]`, before each tile's patches.
    pub class_embedding: Param<Tensor<1>>,

    /// The tokens' position embedding.
    pub gated_positional_embedding: MllamaPositionEmbedding,

    /// The tile embedding before the class token is added.
    pub pre_tile_positional_embedding: MllamaTileEmbedding,

    /// The tile embedding before the global layers.
    pub post_tile_positional_embedding: MllamaTileEmbedding,

    /// The norm before the local layers.
    pub layernorm_pre: BunsenNormalization,

    /// The norm after them.
    pub layernorm_post: BunsenNormalization,

    /// The local layers.
    pub transformer: DecoderStack,

    /// The global layers.
    pub global_transformer: DecoderStack,

    /// The local layers whose outputs are concatenated with the last.
    #[module(skip)]
    pub intermediate_layers: Vec<usize>,

    /// A tile's tokens: its patches and the class token.
    pub n_tokens: usize,

    /// A tile's tokens, padded.
    pub n_padded_tokens: usize,
}

impl MllamaVisionMeta for MllamaVisionModel {
    fn d_model(&self) -> usize {
        self.class_embedding.dims()[0]
    }

    fn max_tiles(&self) -> usize {
        self.pre_tile_positional_embedding.max_tiles
    }

    fn n_tokens(&self) -> usize {
        self.n_tokens
    }

    fn intermediate_layers(&self) -> &[usize] {
        &self.intermediate_layers
    }
}

impl MllamaVisionModel {
    /// Which keys each query sees: every pair but two padding tokens, a
    /// token padding when its tile is (`real_tiles` false) or it is past a
    /// tile's tokens.
    ///
    /// # Arguments
    /// - `real_tiles`: `[n, max_tiles]`, true at an image's real tiles.
    ///
    /// # Returns
    /// - `[n, T, T]`, `T` the image's padded tokens.
    fn visible(
        &self,
        real_tiles: Tensor<2, Bool>,
    ) -> Tensor<3, Bool> {
        let [n, tiles] = real_tiles.dims();
        let (tokens, padded) = (self.n_tokens, self.n_padded_tokens);
        let device = real_tiles.device();
        let real_token = Tensor::<1, Int>::arange(0..padded as i64, &device)
            .lower_elem(tokens as i64)
            .reshape([1, 1, padded])
            .expand([n, tiles, padded]);
        let t = tiles * padded;
        let real = real_tiles
            .unsqueeze_dim::<3>(2)
            .expand([n, tiles, padded])
            .bool_and(real_token)
            .reshape([n, t]);
        // Hidden: a padding query and a padding key.
        real.clone()
            .unsqueeze_dim::<3>(2)
            .expand([n, t, t])
            .bool_or(real.unsqueeze_dim::<3>(1).expand([n, t, t]))
    }

    /// Forward Pass.
    ///
    /// # Arguments
    /// - `pixel_values`: `[B, I, max_tiles, channels, size, size]`, each
    ///   prompt's images' tiles, normalized; a padding tile's anything.
    /// - `aspect_ratio_ids`: `[B, I]`, each image's tile arrangement's id (its
    ///   index among the arrangements, plus one; 0 a padding image).
    /// - `aspect_ratio_mask`: `[B, I, max_tiles]`, 1 at each image's real
    ///   tiles.
    ///
    /// # Returns
    /// - `[B, I, max_tiles, tokens, d_output]`: each tile's tokens' features.
    pub fn forward(
        &self,
        pixel_values: Tensor<6>,
        aspect_ratio_ids: Tensor<2, Int>,
        aspect_ratio_mask: Tensor<3, Int>,
    ) -> Tensor<5> {
        let tiles = self.max_tiles();
        let [b, i, c, h, w] = unpack_shape_contract!(
            ["B", "I", "tiles", "c", "h", "w"],
            &pixel_values.dims(),
            &["B", "I", "c", "h", "w"],
            &[("tiles", tiles)]
        );
        #[cfg(any(debug_assertions, test))]
        {
            crate::contracts::assert_shape_contract_periodically!(
                ["B", "I"],
                &aspect_ratio_ids.dims(),
                &[("B", b), ("I", i)]
            );
            crate::contracts::assert_shape_contract_periodically!(
                ["B", "I", "tiles"],
                &aspect_ratio_mask.dims(),
                &[("B", b), ("I", i), ("tiles", tiles)]
            );
        }
        let n = b * i;
        let d = self.d_model();
        let (tokens, padded) = (self.n_tokens, self.n_padded_tokens);
        let ids = aspect_ratio_ids.reshape([n]);

        let x = self
            .patch_embedding
            .forward(pixel_values.reshape([n * tiles, c, h, w]));
        let patches = tokens - 1;
        let x = self
            .pre_tile_positional_embedding
            .forward(x.reshape([n, tiles, patches, d]), ids.clone())
            .reshape([n * tiles, patches, d]);
        let class = self
            .class_embedding
            .val()
            .reshape([1, 1, d])
            .expand([n * tiles, 1, d]);
        let x = Tensor::cat(vec![class, x], 1).reshape([n, tiles, tokens, d]);
        let x = self.gated_positional_embedding.forward(x, ids.clone());
        let x = self.layernorm_pre.forward(x);
        let x = match padded - tokens {
            0 => x,
            pad => {
                let zeros = Tensor::<4>::zeros([n, tiles, pad, d], &x.device()).cast(x.dtype());
                Tensor::cat(vec![x, zeros], 2)
            }
        };

        let t = tiles * padded;
        let visible = self.visible(aspect_ratio_mask.reshape([n, tiles]).greater_elem(0));
        let r_emb = self.transformer.rotary(t, &x.device());
        let sides = || DecoderStackSides {
            visible: Some(visible.clone()),
            ..Default::default()
        };
        let (x, taps) = self
            .transformer
            .forward_layers_with(x.reshape([n, t, d]), &r_emb, sides());
        let x = self
            .layernorm_post
            .forward(x)
            .reshape([n, tiles, padded, d]);
        let x = self
            .post_tile_positional_embedding
            .forward(x, ids)
            .reshape([n, t, d]);
        let x = self
            .global_transformer
            .forward_with(x, &r_emb, None, sides())
            .reshape([n, tiles, padded, d])
            .slice(s![.., .., ..tokens]);

        let k = self.intermediate_layers.len();
        let picked: Vec<_> = self
            .intermediate_layers
            .iter()
            .map(|&l| taps[l].clone())
            .collect();
        // `transformers` stacks the taps on a last axis: each token's
        // features interleaved, its first feature of every tap first.
        let inter = Tensor::stack::<4>(picked, 3)
            .reshape([n, tiles, padded, d * k])
            .slice(s![.., .., ..tokens]);
        let y = Tensor::cat(vec![x, inter], 3).reshape([b, i, tiles, tokens, d * (1 + k)]);
        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            ["B", "I", "tiles", "tokens", "out"],
            &y.dims(),
            &[
                ("B", b),
                ("I", i),
                ("tiles", tiles),
                ("tokens", tokens),
                ("out", self.d_output())
            ]
        );
        y
    }
}

impl CanonicalKeys for MllamaVisionModel {
    fn canonical_rekey(&self) -> Rekey {
        Rekey::keep_rest()
            .mount_canonical("transformer.", &self.transformer)
            .mount_canonical("global_transformer.", &self.global_transformer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        errors::testing::ErrorMatcher,
        support::testing::{
            assert_meta,
            cpu_device,
        },
    };

    fn config() -> MllamaVisionConfig {
        MllamaVisionConfig::new(16, 2, 32, 4, 2, 28, 14, vec![1, 3])
    }

    /// A tile's tokens, padded, and the output width; the config and the
    /// model answer the meta alike.
    #[test]
    fn test_geometry() {
        let c = config();
        assert_eq!(
            (c.n_tokens(), c.n_padded_tokens(), c.d_output()),
            (5, 8, 48)
        );
        let model: MllamaVisionModel = c.init(&cpu_device());
        assert_meta!([c, model] => {
            d_model: 16,
            max_tiles: 4,
            n_tokens: 5,
            intermediate_layers: [1, 3],
            n_padded_tokens: 8,
            d_output: 48,
        });
        assert_eq!(
            MllamaVisionConfig {
                patch_size: 0,
                ..config()
            }
            .n_tokens(),
            1
        );
        let real = MllamaVisionConfig::new(1280, 16, 5120, 32, 8, 560, 14, vec![3, 7, 15, 23, 30]);
        assert_eq!(
            (real.n_tokens(), real.n_padded_tokens(), real.d_output()),
            (1601, 1608, 7680)
        );
    }

    /// The mask hides a padding token from a padding token alone.
    #[test]
    fn test_visible_hides_padding_pairs() {
        let device = cpu_device();
        let model: MllamaVisionModel = config().init(&device);
        // One image, its first of four tiles real: tokens 0..5 real.
        let real = Tensor::<2, Int>::from_ints([[1, 0, 0, 0]], &device).greater_elem(0);
        let visible = model.visible(real);
        assert_eq!(visible.dims(), [1, 32, 32]);
        let v: Vec<bool> = visible.into_data().iter::<bool>().collect();
        for q in 0..32 {
            for k in 0..32 {
                assert_eq!(v[q * 32 + k], q < 5 || k < 5, "{q}, {k}");
            }
        }
    }

    /// An intermediate layer past the local layers, or a tile not cut into
    /// whole patches, is refused.
    #[test]
    fn test_refusals() {
        let device = cpu_device();
        ErrorMatcher::constraint()
            .message_contains("intermediate_layers")
            .assert_err(&ModuleInit::<MllamaVisionModel>::try_init(
                &MllamaVisionConfig {
                    intermediate_layers: vec![4],
                    ..config()
                },
                &device,
            ));
        ErrorMatcher::constraint()
            .message_contains("image_size")
            .assert_err(&ModuleInit::<MllamaVisionModel>::try_init(
                &MllamaVisionConfig {
                    image_size: 30,
                    ..config()
                },
                &device,
            ));
    }
}
