//! # The sparse mixture-of-experts feed-forward
//!
//! ## Discussion
//!
//! - Qwen gates its shared expert with a sigmoid on the layer's input
//!   ([`SharedExpertConfig::gated`]).
//! - `ZONOS3`'s latent mixture of experts runs them in a narrower latent
//!   ([`SparseMoeConfig::latent`]).

use alloc::string::ToString;

use burn::{
    Tensor,
    config::Config,
    module::Module,
    nn::{
        Linear,
        LinearConfig,
    },
    tensor::{
        Device,
        activation::sigmoid,
    },
};

use crate::{
    blocks::{
        mlp::{
            BunsenGatedMlp,
            BunsenGatedMlpConfig,
        },
        transformers::moe::{
            experts::{
                ExpertStack,
                ExpertStackConfig,
                ExpertStackMeta,
            },
            router::{
                RouterChoice,
                TopKRouter,
                TopKRouterConfig,
                TopKRouterMeta,
            },
        },
    },
    burner::module::{
        ModuleInit,
        Rekey,
    },
    contracts::unpack_shape_contract,
    errors::{
        BunsenResult,
        ConstraintError,
        Rule,
    },
};

/// A shared expert's config: an always-on `SwiGLU` feed-forward at the
/// layer's width, beside the routed experts, its output added to theirs;
/// scaled, when gated, by `sigmoid(gate · x)`, a bias-free `D -> 1`
/// projection of the layer's input.
///
/// ## Discussion
///
/// This is Qwen's `shared_expert` and `DeepSeek`'s `n_shared_experts`.
#[derive(Config, Debug)]
pub struct SharedExpertConfig {
    /// Its hidden width.
    pub hidden: usize,

    /// Whether a sigmoid gate on the layer's input scales it.
    #[config(default = false)]
    pub gated: bool,
}

/// Config for [`SparseMoe`].
#[derive(Config, Debug)]
pub struct SparseMoeConfig {
    /// The router; its width is the layer's.
    pub router: TopKRouterConfig,

    /// The routed experts; their width is the latent's, or the layer's
    /// without one.
    pub experts: ExpertStackConfig,

    /// A latent the experts run in: the rows are
    /// projected down to this width before dispatch, and back up after,
    /// each by a linear without a bias. The router reads the full width.
    /// `None`, no latent.
    #[config(default = "None")]
    pub latent: Option<usize>,

    /// A shared expert, at the layer's width (a latent's or not); `None`,
    /// none.
    #[config(default = "None")]
    pub shared: Option<SharedExpertConfig>,
}

impl SparseMoeConfig {
    /// The plain top-k mixture at width `d_model`: a router over `n_experts`
    /// choosing `top_k` per row (its defaults otherwise), and `n_experts`
    /// `SwiGLU` experts `d_expert` wide, at the layer's width; no latent, no
    /// shared expert.
    pub fn top_k(
        d_model: usize,
        n_experts: usize,
        top_k: usize,
        d_expert: usize,
    ) -> Self {
        Self::new(
            TopKRouterConfig::new(d_model, n_experts, top_k),
            ExpertStackConfig::new(n_experts, d_model, d_expert),
        )
    }

    /// The layer's width: the router's.
    pub fn d_model(&self) -> usize {
        self.router.width
    }
}

impl ModuleInit<SparseMoe> for SparseMoeConfig {
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) when the router and the experts disagree on the expert count, or the
    /// experts' width is not the latent's (the layer's without one), or a
    /// shared expert's hidden width is 0; as the router's own.
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<SparseMoe> {
        let width = self.d_model();
        let expert_width = self.latent.unwrap_or(width);
        if self.experts.width() != expert_width {
            return Err(ConstraintError::new(
                "SparseMoeConfig",
                "experts",
                Rule::Relation {
                    lhs: (
                        "the experts' width".into(),
                        self.experts.width().to_string(),
                    ),
                    op: "==",
                    rhs: (
                        match self.latent {
                            Some(_) => "the latent",
                            None => "the layer's width",
                        }
                        .into(),
                        expert_width.to_string(),
                    ),
                },
            )
            .into());
        }
        if self.experts.n_experts() != self.router.n_experts() {
            return Err(ConstraintError::new(
                "SparseMoeConfig",
                "router",
                Rule::Relation {
                    lhs: (
                        "router.n_experts".into(),
                        self.router.n_experts().to_string(),
                    ),
                    op: "==",
                    rhs: ("the experts".into(), self.experts.n_experts().to_string()),
                },
            )
            .into());
        }
        if self
            .shared
            .as_ref()
            .is_some_and(|shared| shared.hidden == 0)
        {
            return Err(ConstraintError::zero_or_empty("SparseMoeConfig", "shared.hidden").into());
        }
        let linear = |d_in, d_out| LinearConfig::new(d_in, d_out).with_bias(false).init(device);
        Ok(SparseMoe {
            router: self.router.try_init(device)?,
            experts: self.experts.try_init(device)?,
            latent_down: self.latent.map(|l| linear(width, l)),
            latent_up: self.latent.map(|l| linear(l, width)),
            shared_expert: self
                .shared
                .as_ref()
                .map(|shared| BunsenGatedMlpConfig::new(width, shared.hidden).try_init(device))
                .transpose()?,
            shared_expert_gate: self
                .shared
                .as_ref()
                .filter(|shared| shared.gated)
                .map(|_| linear(width, 1)),
        })
    }
}

/// A sparse mixture-of-experts feed-forward: each position routed to its
/// `k` experts, run through the dispatch seam
/// ([`ExpertStack::forward`]), weighted and summed; in a latent when there
/// is one; plus a shared expert's output when there is one.
///
/// ```text
/// (ids, w) = router(x)
/// y = up(experts(down(x), ids, w))     (a latent)
/// y = experts(x, ids, w)               (none)
/// y += shared(x)                       (a shared expert)
/// y += sigmoid(gate(x)) * shared(x)    (a gated one)
/// ```
///
/// Built by [`SparseMoeConfig`].
#[derive(Module, Debug)]
pub struct SparseMoe {
    /// The router.
    pub router: TopKRouter,

    /// The routed experts.
    pub experts: ExpertStack,

    /// The projection into the latent, `[D, L]`, if there is one.
    pub latent_down: Option<Linear>,

    /// The projection out of the latent, `[L, D]`, if there is one.
    pub latent_up: Option<Linear>,

    /// The shared expert, if there is one.
    pub shared_expert: Option<BunsenGatedMlp>,

    /// The shared expert's gate, `[D, 1]`, if it is gated.
    pub shared_expert_gate: Option<Linear>,
}

impl SparseMoe {
    /// The names a state dict gives a sparse mixture of experts' tensors,
    /// relative to it, onto its paths: `gate` the router's projection; the
    /// experts one tensor per expert (`experts.{e}.{gate,up,down}_proj.weight`)
    /// stacked into the packed weights ([`Rekey::stack`]), or packed already
    /// (`experts.gate_up_proj`, `experts.down_proj`) as they are; a shared
    /// expert (`shared_expert.{gate,up,down}_proj`, `shared_expert_gate`) as
    /// it is. Any other name passes to the map it is mounted in, so a dense
    /// layer's names (`gate_proj`, ...) pass through one mounted over both.
    pub fn expert_rekey() -> Rekey {
        Rekey::pass_rest()
            .stack(
                "experts.",
                "experts.gate_up_proj",
                &["gate_proj.weight", "up_proj.weight"],
            )
            .stack("experts.", "experts.down_proj", &["down_proj.weight"])
            .exact("gate.weight", "router.gate.weight")
    }

    /// The layer's width.
    pub fn d_model(&self) -> usize {
        self.router.width()
    }

    /// The feed-forward, position by position.
    ///
    /// # Arguments
    /// - `x`: `[B, T, D]`.
    ///
    /// # Returns
    /// - `[B, T, D]`.
    pub fn forward(
        &self,
        x: Tensor<3>,
    ) -> Tensor<3> {
        self.forward_routed(x).0
    }

    /// [`forward`](Self::forward), with the router's choice over the
    /// flattened `[B T]` rows.
    pub fn forward_routed(
        &self,
        x: Tensor<3>,
    ) -> (Tensor<3>, RouterChoice) {
        let [b, t, d] = unpack_shape_contract!(
            ["B", "T", "D"],
            &x.dims(),
            &["B", "T", "D"],
            &[("D", self.d_model())]
        );
        let x = x.reshape([b * t, d]);
        let choice = self.router.forward(x.clone());
        let rows = match &self.latent_down {
            Some(down) => down.forward(x.clone()),
            None => x.clone(),
        };
        let y = self
            .experts
            .forward(rows, choice.ids.clone(), choice.weights.clone());
        let y = match &self.latent_up {
            Some(up) => up.forward(y),
            None => y,
        };
        let y = match &self.shared_expert {
            Some(shared) => {
                let out = shared.forward(x.clone());
                y + match &self.shared_expert_gate {
                    Some(gate) => sigmoid(gate.forward(x)) * out,
                    None => out,
                }
            }
            None => y,
        };
        (y.reshape([b, t, d]), choice)
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::Distribution;
    use serial_test::serial;

    use super::*;
    use crate::{
        errors::testing::ErrorMatcher,
        ops::transformers::moe::{
            ExpertDispatchStrategy,
            expert_dispatch,
        },
        support::testing::{
            ROUNDING,
            assert_tensors_close,
            cpu_device,
            seeded_tensor,
        },
    };

    /// With a latent, the layer is the router's choice over the full-width
    /// rows, dispatched in the latent and projected back; without one, the
    /// dispatch on the rows themselves.
    #[test]
    #[serial]
    fn test_sparse_moe_is_its_parts() {
        let device = cpu_device();
        for latent in [Some(6), None] {
            let width = latent.unwrap_or(8);
            let moe: SparseMoe = SparseMoeConfig::new(
                TopKRouterConfig::new(8, 5, 2),
                ExpertStackConfig::new(5, width, 12),
            )
            .with_latent(latent)
            .init(&device);
            assert_eq!(moe.d_model(), 8);
            assert_eq!(moe.latent_down.is_some(), latent.is_some());

            let x: Tensor<3> = seeded_tensor(2, [2, 3, 8], Distribution::Default, &device);
            let (y, choice) = moe.forward_routed(x.clone());
            assert_eq!(y.dims(), [2, 3, 8]);

            let rows = x.reshape([6, 8]);
            let reference_choice = moe.router.forward(rows.clone());
            assert_eq!(
                choice.ids.clone().into_data(),
                reference_choice.ids.clone().into_data()
            );
            let z = match &moe.latent_down {
                Some(down) => down.forward(rows),
                None => rows,
            };
            let out = expert_dispatch(
                z,
                reference_choice.ids,
                reference_choice.weights,
                &moe.experts.packed(),
                ExpertDispatchStrategy::DenseMasked,
            );
            let out = match &moe.latent_up {
                Some(up) => up.forward(out),
                None => out,
            };
            assert_tensors_close(&y, &out.reshape([2, 3, 8]), ROUNDING);
        }
    }

    /// A shared expert adds its output, at the layer's width, to the routed
    /// experts'; a gated one scales it by `sigmoid` of its gate over the
    /// layer's input first.
    #[test]
    #[serial]
    fn test_shared_expert_is_its_parts() {
        let device = cpu_device();
        let config = SparseMoeConfig::new(
            TopKRouterConfig::new(8, 5, 2),
            ExpertStackConfig::new(5, 8, 12),
        );
        let routed: SparseMoe = config.clone().init(&device);
        let x: Tensor<3> = seeded_tensor(3, [2, 3, 8], Distribution::Default, &device);
        let rows = x.clone().reshape([6, 8]);
        for gated in [false, true] {
            let mut moe: SparseMoe = config
                .clone()
                .with_shared(Some(SharedExpertConfig::new(10).with_gated(gated)))
                .init(&device);
            assert_eq!(moe.shared_expert_gate.is_some(), gated);
            moe.router = routed.router.clone();
            moe.experts = routed.experts.clone();
            let shared = moe.shared_expert.as_ref().unwrap().forward(rows.clone());
            let shared = match &moe.shared_expert_gate {
                Some(gate) => sigmoid(gate.forward(rows.clone())) * shared,
                None => shared,
            };
            assert_tensors_close(
                &moe.forward(x.clone()),
                &(routed.forward(x.clone()) + shared.reshape([2, 3, 8])),
                ROUNDING,
            );
        }
    }

    /// The first layer's MoE block of each MoE toy (`testdata/qwen3/` and
    /// `testdata/qwen3_5/`), loaded from the toy's own tensors into a whole
    /// expert stack and into one in groups of three, is `transformers`' over
    /// the same input, by every dispatch strategy: the
    /// Qwen3 toys' experts stored one tensor per expert and stacked at load
    /// ([`Rekey::stack`]), `norm_topk_prob` on and off; the Qwen3.5 toy's
    /// packed, with a gated shared expert.
    ///
    /// [`Rekey::stack`]: crate::burner::module::Rekey::stack
    #[cfg(feature = "store")]
    #[test]
    #[serial]
    fn test_sparse_moe_is_transformers() {
        use crate::support::testing::{
            ToyFixture,
            assert_io_close,
            testdata,
        };

        let device = cpu_device();
        let block = Rekey::keep_rest().mount("", "", SparseMoe::expert_rekey());
        for (file, prefix, width, norm_top_k, shared) in [
            ("qwen3/toy_moe", "model.layers.0.mlp.", 24, true, None),
            (
                "qwen3/toy_moe_unnormalized",
                "model.layers.0.mlp.",
                24,
                false,
                None,
            ),
            (
                "qwen3_5/toy_moe",
                "model.language_model.layers.0.mlp.",
                32,
                true,
                Some(24),
            ),
        ] {
            for per_group in [None, Some(3)] {
                let mut fixture =
                    ToyFixture::load(testdata!(format!("{file}.safetensors")), &device);
                let mut moe: SparseMoe = SparseMoeConfig::new(
                    TopKRouterConfig::new(width, 8, 2).with_norm_top_k(norm_top_k),
                    ExpertStackConfig::new(8, width, 16).with_experts_per_group(per_group),
                )
                .with_shared(shared.map(|hidden| SharedExpertConfig::new(hidden).with_gated(true)))
                .init(&device);
                let applied = Rekey::drop_rest()
                    .mount(prefix, "", block.clone())
                    .load(&mut moe, fixture.take_weights(), None)
                    .unwrap();
                assert_eq!(
                    moe.experts.gate_up_proj.chunk_rows(),
                    match per_group {
                        Some(_) => vec![3, 3, 2],
                        None => vec![8],
                    }
                );
                assert!(applied.unused.iter().all(|name| !name.starts_with(prefix)));
                for strategy in [
                    ExpertDispatchStrategy::DenseMasked,
                    ExpertDispatchStrategy::Bucketed,
                    ExpertDispatchStrategy::Gathered,
                ] {
                    moe.experts.strategy = strategy;
                    assert_io_close(
                        &format!("{file} {per_group:?} {strategy:?}"),
                        moe.forward(fixture.io("moe0_in")),
                        fixture.io::<3>("moe0"),
                    );
                }
            }
        }
    }

    /// The plain top-k mixture is the router and the experts it names, at
    /// the layer's width, with no latent or shared expert.
    #[test]
    fn test_top_k() {
        let config = SparseMoeConfig::top_k(8, 4, 2, 12);
        assert_eq!(config.d_model(), 8);
        assert_eq!((config.router.n_experts, config.router.top_k), (4, 2));
        assert_eq!(
            (
                config.experts.n_experts,
                config.experts.width,
                config.experts.hidden
            ),
            (4, 8, 12)
        );
        assert!(config.latent.is_none() && config.shared.is_none());
    }

    /// A shared expert of no hidden width, experts of another width than the
    /// layer with no latent, or a router over another number of experts than
    /// the stack, are `Constraint`.
    #[test]
    #[serial]
    fn test_refusals() {
        let device = cpu_device();
        let base = SparseMoeConfig::new(
            TopKRouterConfig::new(8, 4, 2),
            ExpertStackConfig::new(4, 6, 12),
        )
        .with_latent(Some(6));
        ErrorMatcher::constraint()
            .constraint_on("SparseMoeConfig", "shared.hidden")
            .assert_err(
                &base
                    .clone()
                    .with_shared(Some(SharedExpertConfig::new(0)))
                    .try_init(&device),
            );
        ErrorMatcher::constraint()
            .message_contains("the experts' width (6) must be == the layer's width (8)")
            .assert_err(&base.clone().with_latent(None).try_init(&device));
        ErrorMatcher::constraint()
            .constraint_on("SparseMoeConfig", "router")
            .assert_err(
                &SparseMoeConfig {
                    router: TopKRouterConfig::new(8, 5, 2),
                    ..base.clone()
                }
                .try_init(&device),
            );
    }
}
