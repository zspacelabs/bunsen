//! # The expert stack

use burn::{
    Tensor,
    config::Config,
    module::Module,
    nn::Initializer,
    prelude::Int,
    tensor::Device,
};

use crate::{
    burner::module::{
        ModuleInit,
        RowChunkedParam,
        chunk_rows_for,
    },
    errors::{
        BunsenResult,
        ConstraintError,
    },
    ops::transformers::moe::{
        ExpertDispatchStrategy,
        PackedExperts,
        expert_dispatch,
    },
};

/// Common meta for [`ExpertStack`] and [`ExpertStackConfig`].
pub trait ExpertStackMeta {
    /// The expert count, `E`.
    fn n_experts(&self) -> usize;

    /// The width the experts read and write, `W`.
    fn width(&self) -> usize;

    /// Each expert's hidden width, `H`.
    fn hidden(&self) -> usize;
}

/// Config for [`ExpertStack`].
#[derive(Config, Debug)]
pub struct ExpertStackConfig {
    /// The expert count.
    pub n_experts: usize,

    /// The width the experts read and write: the model's, or a latent's.
    pub width: usize,

    /// Each expert's hidden width.
    pub hidden: usize,

    /// How rows reach their experts.
    #[config(default = "ExpertDispatchStrategy::Auto")]
    pub strategy: ExpertDispatchStrategy,

    /// The experts of each group but the last, which holds the rest; `None`,
    /// as the device needs ([`chunk_rows_for`] of an expert's `gate_up`, the
    /// larger of its two): whole on the CPU and cuda, in groups under
    /// wgpu's 2 GiB buffers. A stack of at most this many experts is whole.
    #[config(default = "None")]
    pub experts_per_group: Option<usize>,

    /// The weights' initializer.
    #[config(default = "Initializer::Normal { mean: 0.0, std: 0.02 }")]
    pub initializer: Initializer,
}

impl ExpertStackMeta for ExpertStackConfig {
    fn n_experts(&self) -> usize {
        self.n_experts
    }

    fn width(&self) -> usize {
        self.width
    }

    fn hidden(&self) -> usize {
        self.hidden
    }
}

impl ModuleInit<ExpertStack> for ExpertStackConfig {
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for groups of
    /// no experts.
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<ExpertStack> {
        let (e, w, h) = (self.n_experts, self.width, self.hidden);
        let per_group = match self.experts_per_group {
            Some(0) => {
                return Err(ConstraintError::zero_or_empty(
                    "ExpertStackConfig",
                    "experts_per_group",
                )
                .into());
            }
            Some(n) => Some(n),
            None => chunk_rows_for(e, 2 * h * w, device),
        };
        Ok(ExpertStack {
            gate_up_proj: RowChunkedParam::init_rows(e, per_group, |n| {
                self.initializer
                    .init_with([n, 2 * h, w], Some(w), Some(2 * h), device)
            }),
            down_proj: RowChunkedParam::init_rows(e, per_group, |n| {
                self.initializer
                    .init_with([n, w, h], Some(h), Some(w), device)
            }),
            strategy: self.strategy,
        })
    }
}

/// A packed stack of `SwiGLU` experts: `expert_e(x) = down_e · (silu(gate_e ·
/// x) ⊙ (up_e · x))`, all `E` in two tensors, each expert's gate rows
/// before its up rows. A checkpoint that stores one
/// tensor per expert stacks them at load
/// ([`Rekey::stack`](crate::burner::module::Rekey::stack)).
///
/// A stack larger than one buffer of its device holds is in groups of
/// experts, each group's pair its own parameters ([`RowChunkedParam`], whose
/// docs give the paths); the dispatch runs the groups in turn, to the same
/// values.
///
/// Built by [`ExpertStackConfig`].
///
/// ## Discussion
///
/// The packed layout is the one `transformers` packs its experts in.
#[derive(Module, Debug)]
pub struct ExpertStack {
    /// `[E, 2H, W]`: each expert's gate rows, then its up rows.
    pub gate_up_proj: RowChunkedParam<3>,

    /// `[E, W, H]`: each expert's down projection, in the same groups.
    pub down_proj: RowChunkedParam<3>,

    /// How rows reach their experts.
    #[module(skip)]
    pub strategy: ExpertDispatchStrategy,
}

impl ExpertStackMeta for ExpertStack {
    fn n_experts(&self) -> usize {
        self.gate_up_proj.n_rows()
    }

    fn width(&self) -> usize {
        self.gate_up_proj.dims()[2]
    }

    fn hidden(&self) -> usize {
        self.down_proj.dims()[2]
    }
}

impl ExpertStack {
    /// The experts as the dispatch seam reads them.
    pub fn packed(&self) -> PackedExperts {
        PackedExperts {
            gate_up: self.gate_up_proj.vals(),
            down: self.down_proj.vals(),
        }
    }

    /// The weighted sum of each row's chosen experts' outputs
    /// ([`expert_dispatch`], by [`strategy`](Self::strategy)).
    ///
    /// # Arguments
    /// - `x`: `[N, W]`, the rows.
    /// - `ids`: `[N, k]`, each row's chosen experts, distinct within a row.
    /// - `weights`: `[N, k]`, their weights.
    ///
    /// # Returns
    /// - `[N, W]`.
    pub fn forward(
        &self,
        x: Tensor<2>,
        ids: Tensor<2, Int>,
        weights: Tensor<2>,
    ) -> Tensor<2> {
        expert_dispatch(x, ids, weights, &self.packed(), self.strategy)
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::Tolerance;
    use serial_test::serial;

    use super::*;
    use crate::{
        errors::testing::ErrorMatcher,
        support::testing::{
            assert_meta,
            assert_tensors_close,
            cpu_device,
            seeded_tensor,
        },
    };

    /// The config's geometry is the module's; its forward is the seam's on
    /// its packed weights.
    #[test]
    #[serial]
    fn test_expert_stack() {
        let device = cpu_device();
        let config = ExpertStackConfig::new(4, 6, 10);
        let stack: ExpertStack = config.init(&device);
        assert_eq!(stack.gate_up_proj.dims(), [4, 20, 6]);
        assert_eq!(stack.down_proj.dims(), [4, 6, 10]);
        assert_meta!([config, stack] => { n_experts: 4, width: 6, hidden: 10 });
        assert_eq!(stack.strategy, ExpertDispatchStrategy::Auto);

        let x = seeded_tensor::<2>(1, [3, 6], burn::tensor::Distribution::Default, &device);
        let ids = Tensor::<2, Int>::from_data([[0, 3], [1, 2], [3, 1]], &device);
        let weights = Tensor::<2>::from_data([[0.6f32, 0.4], [0.5, 0.5], [0.9, 0.1]], &device);
        assert_tensors_close(
            &stack.forward(x.clone(), ids.clone(), weights.clone()),
            &expert_dispatch(
                x,
                ids,
                weights,
                &stack.packed(),
                ExpertDispatchStrategy::DenseMasked,
            ),
            Tolerance::default(),
        );
    }

    /// Experts per group split both weights at the same experts, the last
    /// group holding the rest; the stack in groups computes the whole
    /// stack's values. No experts per group is `Constraint`, and the CPU sizes
    /// any stack whole.
    #[test]
    #[serial]
    fn test_groups() {
        let device = cpu_device();
        let config = ExpertStackConfig::new(5, 6, 10).with_experts_per_group(Some(2));
        let grouped: ExpertStack = config.init(&device);
        assert_eq!(grouped.gate_up_proj.chunk_rows(), [2, 2, 1]);
        assert_eq!(grouped.down_proj.chunk_rows(), [2, 2, 1]);
        assert_meta!([config, grouped] => { n_experts: 5, width: 6, hidden: 10 });
        let whole = ExpertStack {
            gate_up_proj: Tensor::cat(grouped.gate_up_proj.vals(), 0).into(),
            down_proj: Tensor::cat(grouped.down_proj.vals(), 0).into(),
            strategy: grouped.strategy,
        };
        let x = seeded_tensor::<2>(1, [3, 6], burn::tensor::Distribution::Default, &device);
        let ids = Tensor::<2, Int>::from_data([[0, 4], [1, 2], [3, 1]], &device);
        let weights = Tensor::<2>::from_data([[0.6f32, 0.4], [0.5, 0.5], [0.9, 0.1]], &device);
        assert_tensors_close(
            &grouped.forward(x.clone(), ids.clone(), weights.clone()),
            &whole.forward(x, ids, weights),
            Tolerance::default(),
        );

        ErrorMatcher::constraint()
            .constraint_on("ExpertStackConfig", "experts_per_group")
            .assert_err(&config.with_experts_per_group(Some(0)).try_init(&device));
        let sized: ExpertStack = ExpertStackConfig::new(5, 6, 10).init(&device);
        assert!(matches!(sized.gate_up_proj, RowChunkedParam::Whole(_)));
    }
}
