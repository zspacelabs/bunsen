//! The class-attention tail.

use alloc::{
    string::ToString,
    vec::Vec,
};

use burn::{
    config::Config,
    module::{
        Module,
        Param,
    },
    prelude::Tensor,
    tensor::Device,
};

use crate::{
    blocks::{
        norm::{
            BunsenNormalization,
            BunsenNormalizationConfig,
        },
        transformers::{
            attention::class_attention::{
                ClassAttention,
                ClassAttentionConfig,
            },
            mlp::{
                TransformerFeedForward,
                TransformerFeedForwardConfig,
                TransformerFeedForwardMeta,
            },
        },
    },
    burner::module::ModuleInit,
    contracts::unpack_shape_contract,
    errors::{
        BunsenResult,
        ConstraintError,
        ResultContext,
        Rule,
    },
};

/// What a [`ClassAttentionBlock`] updates: the class token alone, or every
/// token.
///
/// ## Discussion
///
/// [`ClassOnly`](Self::ClassOnly) is `CaiT`'s `LayerScaleBlockClassAttn`;
/// [`AllTokens`](Self::AllTokens) is `XCiT`'s `ClassAttentionBlock`.
#[derive(Config, Debug, Copy, PartialEq, Eq)]
pub enum ClassAttentionUpdate {
    /// The class token alone; the patch tokens pass through:
    ///
    /// ```text
    /// c = c + γ1 ⊙ attn(norm1([c; p]))
    /// c = c + γ2 ⊙ mlp(norm2(c))
    /// ```
    ClassOnly,

    /// Every token: the patch tokens take
    /// their normalized selves as the attention's residual, then the second
    /// norm (on every token with `tokens_norm`, else the class token's alone)
    /// is the stream the class token's MLP adds to, its patches the
    /// residual's too:
    ///
    /// ```text
    /// n = norm1(x);  x = x + γ1 ⊙ [attn(n); n_p]
    /// x = tokens_norm ? norm2(x) : [norm2(x_c); x_p]
    /// x = x + [γ2 ⊙ mlp(x_c); x_p]
    /// ```
    AllTokens {
        /// Whether the second norm is every token's.
        tokens_norm: bool,
    },
}

/// [`ClassAttentionBlock`]'s config.
#[derive(Config, Debug)]
pub struct ClassAttentionBlockConfig {
    /// The class token's attention.
    pub attn: ClassAttentionConfig,

    /// The class token's feed-forward.
    pub mlp: TransformerFeedForwardConfig,

    /// The two norms, the attention's input's and the feed-forward's
    /// (their widths set to the attention's).
    pub norm: BunsenNormalizationConfig,

    /// What the block updates.
    #[config(default = "ClassAttentionUpdate::ClassOnly")]
    pub update: ClassAttentionUpdate,

    /// Whether each residual has a per-channel layer scale.
    #[config(default = true)]
    pub layer_scale: bool,
}

impl ModuleInit<ClassAttentionBlock> for ClassAttentionBlockConfig {
    /// Builds the block.
    ///
    /// # Errors
    ///
    /// As the attention's, the feed-forward's and the norm's `try_init`;
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for a
    /// feed-forward of another width than the attention's.
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<ClassAttentionBlock> {
        let d = self.attn.d_model;
        if self.mlp.d_model() != d {
            return Err(ConstraintError::new(
                "ClassAttentionBlockConfig",
                "mlp",
                Rule::Relation {
                    lhs: ("mlp.d_model".into(), self.mlp.d_model().to_string()),
                    op: "==",
                    rhs: ("attn.d_model".into(), d.to_string()),
                },
            )
            .into());
        }
        let norm = || self.norm.clone().with_num_features(d).try_init(device);
        let scale = || {
            self.layer_scale
                .then(|| Param::from_tensor(Tensor::ones([d], device)))
        };
        Ok(ClassAttentionBlock {
            attn_norm: norm()?,
            attn: self.attn.try_init(device)?,
            attn_layer_scale: scale(),
            mlp_norm: norm()?,
            mlp: self.mlp.try_init(device)?,
            mlp_layer_scale: scale(),
            update: self.update,
        })
    }
}

/// A class-attention block: the class token's attention over every token,
/// then its feed-forward, each residual and layer-scaled, updating the
/// tokens as its [`update`](Self::update) says. Built by
/// [`ClassAttentionBlockConfig`].
///
/// ## Discussion
///
/// timm names the fields `norm1` ([`attn_norm`](Self::attn_norm)), `gamma_1`
/// ([`attn_layer_scale`](Self::attn_layer_scale)), `norm2`
/// ([`mlp_norm`](Self::mlp_norm)) and `gamma_2`
/// ([`mlp_layer_scale`](Self::mlp_layer_scale)).
#[derive(Module, Debug)]
pub struct ClassAttentionBlock {
    /// The attention's input norm.
    pub attn_norm: BunsenNormalization,

    /// The class token's attention.
    pub attn: ClassAttention,

    /// The attention residual's layer scale, if any.
    pub attn_layer_scale: Option<Param<Tensor<1>>>,

    /// The feed-forward's norm.
    pub mlp_norm: BunsenNormalization,

    /// The class token's feed-forward.
    pub mlp: TransformerFeedForward,

    /// The feed-forward residual's layer scale, if any.
    pub mlp_layer_scale: Option<Param<Tensor<1>>>,

    /// What the block updates.
    #[module(skip)]
    pub update: ClassAttentionUpdate,
}

impl ClassAttentionBlock {
    /// `r` times `scale`, per channel, if there is one.
    fn scaled(
        scale: &Option<Param<Tensor<1>>>,
        r: Tensor<3>,
    ) -> Tensor<3> {
        match scale {
            Some(scale) => r * scale.val().unsqueeze::<3>(),
            None => r,
        }
    }

    /// The block over `tokens`.
    ///
    /// # Arguments
    ///
    /// - `tokens`: `[batch, 1 + patches, d_model]`, the class token first.
    ///
    /// # Returns
    ///
    /// `[batch, 1 + patches, d_model]`.
    pub fn forward(
        &self,
        tokens: Tensor<3>,
    ) -> Tensor<3> {
        let [b, n, d] = unpack_shape_contract!(
            ["batch", "tokens", "d_model"],
            &tokens.dims(),
            &["batch", "tokens", "d_model"]
        );
        let class = |t: Tensor<3>| t.narrow(1, 0, 1);
        let patches = |t: Tensor<3>| t.narrow(1, 1, n - 1);
        let y = match self.update {
            ClassAttentionUpdate::ClassOnly => {
                let c = class(tokens.clone());
                let c = c.clone()
                    + Self::scaled(
                        &self.attn_layer_scale,
                        self.attn.forward(self.attn_norm.forward(tokens.clone())),
                    );
                let c = c.clone()
                    + Self::scaled(
                        &self.mlp_layer_scale,
                        self.mlp.forward(self.mlp_norm.forward(c)),
                    );
                Tensor::cat(alloc::vec![c, patches(tokens)], 1)
            }
            ClassAttentionUpdate::AllTokens { tokens_norm } => {
                let normed = self.attn_norm.forward(tokens.clone());
                let r = Tensor::cat(
                    alloc::vec![self.attn.forward(normed.clone()), patches(normed)],
                    1,
                );
                let x = tokens + Self::scaled(&self.attn_layer_scale, r);
                let x = match tokens_norm {
                    true => self.mlp_norm.forward(x),
                    false => Tensor::cat(
                        alloc::vec![self.mlp_norm.forward(class(x.clone())), patches(x.clone())],
                        1,
                    ),
                };
                let c = Self::scaled(&self.mlp_layer_scale, self.mlp.forward(class(x.clone())));
                x.clone() + Tensor::cat(alloc::vec![c, patches(x)], 1)
            }
        };
        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            ["batch", "tokens", "d_model"],
            &y.dims(),
            &[("batch", b), ("tokens", n), ("d_model", d)]
        );
        #[cfg(not(any(debug_assertions, test)))]
        let _ = (b, d);
        y
    }
}

/// [`ClassAttentionTail`]'s config: its blocks and the final norm.
#[derive(Config, Debug)]
pub struct ClassAttentionTailConfig {
    /// The blocks, in order.
    pub layers: Vec<ClassAttentionBlockConfig>,

    /// The norm over every token after the last block.
    pub norm: BunsenNormalizationConfig,
}

impl ClassAttentionTailConfig {
    /// The token width: the blocks'.
    ///
    /// # Panics
    ///
    /// For a tail of no blocks.
    pub fn d_model(&self) -> usize {
        self.layers[0].attn.d_model
    }
}

impl ModuleInit<ClassAttentionTail> for ClassAttentionTailConfig {
    /// Builds the tail.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for no blocks,
    /// or blocks of different widths; as each block's and the norm's
    /// `try_init`.
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<ClassAttentionTail> {
        let Some(first) = self.layers.first() else {
            return Err(
                ConstraintError::zero_or_empty("ClassAttentionTailConfig", "layers").into(),
            );
        };
        let d = first.attn.d_model;
        if let Some(other) = self.layers.iter().find(|l| l.attn.d_model != d) {
            return Err(ConstraintError::new(
                "ClassAttentionTailConfig",
                "layers",
                Rule::Relation {
                    lhs: ("a block's d_model".into(), other.attn.d_model.to_string()),
                    op: "==",
                    rhs: ("the first's".into(), d.to_string()),
                },
            )
            .into());
        }
        Ok(ClassAttentionTail {
            cls_token: Param::from_tensor(Tensor::zeros([1, 1, d], device)),
            layers: self
                .layers
                .iter()
                .enumerate()
                .map(|(i, l)| {
                    l.try_init(device)
                        .with_context(|| alloc::format!("class-attention block {i}"))
                })
                .collect::<BunsenResult<_>>()?,
            norm: self.norm.clone().with_num_features(d).try_init(device)?,
        })
    }
}

/// The class-attention tail of a vision encoder: its class token, put
/// before the transformer's output tokens, through [`ClassAttentionBlock`]s,
/// then a norm over every token. Built by [`ClassAttentionTailConfig`].
///
/// ## Discussion
///
/// `CaiT` and `XCiT` put their class token in here, after the transformer,
/// not before it: `CaiT`'s blocks update the class token alone, `XCiT`'s
/// every token ([`ClassAttentionUpdate`]).
///
/// The tail is timm's `forward_cls` and `norm`; timm names the fields
/// `cls_token`, `blocks_token_only` (`CaiT`) or `cls_attn_blocks` (`XCiT`)
/// for [`layers`](Self::layers), and `norm`.
#[derive(Module, Debug)]
pub struct ClassAttentionTail {
    /// The class token, `[1, 1, d_model]`.
    pub cls_token: Param<Tensor<3>>,

    /// The blocks.
    pub layers: Vec<ClassAttentionBlock>,

    /// The norm over every token after the last block.
    pub norm: BunsenNormalization,
}

impl ClassAttentionTail {
    /// The class token before `patches`, through the blocks and the norm.
    ///
    /// # Arguments
    ///
    /// - `patches`: `[batch, patches, d_model]`, the transformer's output.
    ///
    /// # Returns
    ///
    /// `[batch, 1 + patches, d_model]`, the class token first.
    pub fn forward(
        &self,
        patches: Tensor<3>,
    ) -> Tensor<3> {
        let [b] = unpack_shape_contract!(
            ["batch", "patches", "d_model"],
            &patches.dims(),
            &["batch"],
            &[("d_model", self.cls_token.dims()[2])]
        );
        let cls = self.cls_token.val().expand([b as i64, -1, -1]);
        let tokens = self
            .layers
            .iter()
            .fold(Tensor::cat(alloc::vec![cls, patches], 1), |x, layer| {
                layer.forward(x)
            });
        self.norm.forward(tokens)
    }
}

// The tests read seeded timm fixtures, which need `store`.
#[cfg(all(test, feature = "store"))]
mod tests {
    use super::*;
    use crate::{
        blocks::{
            activation::BunsenActivationConfig,
            mlp::BunsenMlpConfig,
            norm::BunsenLayerNormConfig,
        },
        support::testing::{
            ToyFixture,
            assert_io_close,
            cpu_device,
            testdata,
            torch_linear,
        },
    };

    /// The fixtures' block: 16 wide in 4 heads, biased, torch's default
    /// `LayerNorm`, a GELU MLP four times as wide.
    fn config(update: ClassAttentionUpdate) -> ClassAttentionBlockConfig {
        ClassAttentionBlockConfig::new(
            ClassAttentionConfig::new(16, 4),
            BunsenMlpConfig::expansion(16, 4)
                .with_act(BunsenActivationConfig::Gelu)
                .with_bias(true)
                .into(),
            BunsenLayerNormConfig::new(0).with_epsilon(1e-5).into(),
        )
        .with_update(update)
    }

    /// The case's block, its weights timm's; `scales` names its layer
    /// scales (`CaiT`'s `gamma_1`, `XCiT`'s `gamma1`).
    fn load(
        fixture: &ToyFixture,
        case: &str,
        update: ClassAttentionUpdate,
        scales: [&str; 2],
    ) -> ClassAttentionBlock {
        let device = fixture.device().clone();
        let mut block = config(update).try_init(&device).unwrap();
        let t2 = |k: &str| fixture.io::<2>(&format!("{case}.block.{k}"));
        let t1 = |k: &str| fixture.io::<1>(&format!("{case}.block.{k}"));
        let linear =
            |k: &str| torch_linear(t2(&format!("{k}.weight")), Some(t1(&format!("{k}.bias"))));
        for (norm, k) in [
            (&mut block.attn_norm, "norm1"),
            (&mut block.mlp_norm, "norm2"),
        ] {
            let BunsenNormalization::Layer(norm) = norm else {
                panic!("a layer norm");
            };
            norm.gamma = Param::from_tensor(t1(&format!("{k}.weight")));
            norm.beta = Some(Param::from_tensor(t1(&format!("{k}.bias"))));
        }
        block.attn.c_q = linear("attn.q");
        block.attn.c_k = linear("attn.k");
        block.attn.c_v = linear("attn.v");
        block.attn.c_proj = linear("attn.proj");
        let TransformerFeedForward::Mlp(mlp) = &mut block.mlp else {
            panic!("a plain MLP");
        };
        mlp.linear1 = linear("mlp.fc1");
        mlp.linear2 = linear("mlp.fc2");
        block.attn_layer_scale = Some(Param::from_tensor(t1(scales[0])));
        block.mlp_layer_scale = Some(Param::from_tensor(t1(scales[1])));
        block
    }

    /// Each block is timm's: `CaiT`'s, which updates the class token alone,
    /// and `XCiT`'s, which updates every token, with its second norm over the
    /// class token or every token.
    #[test]
    fn test_class_attention_blocks_are_timms() {
        let device = cpu_device();
        let fixture = ToyFixture::load_io(testdata!("cait/class_attention.safetensors"), &device);
        for (case, update, scales) in [
            (
                "cait",
                ClassAttentionUpdate::ClassOnly,
                ["gamma_1", "gamma_2"],
            ),
            (
                "xcit",
                ClassAttentionUpdate::AllTokens { tokens_norm: false },
                ["gamma1", "gamma2"],
            ),
            (
                "xcit_tokens_norm",
                ClassAttentionUpdate::AllTokens { tokens_norm: true },
                ["gamma1", "gamma2"],
            ),
        ] {
            let block = load(&fixture, case, update, scales);
            let x: Tensor<3> = fixture.io(&format!("{case}.x"));
            assert_io_close(
                case,
                block.forward(x),
                fixture.io::<3>(&format!("{case}.y")),
            );
        }
    }
}
