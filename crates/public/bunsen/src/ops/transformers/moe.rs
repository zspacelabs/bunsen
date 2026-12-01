//! # Mixture-of-experts dispatch
//!
//! [`expert_dispatch`]: the one seam every sparse mixture of experts runs its
//! experts through. Given each row's chosen experts and their weights, it
//! returns the weighted sum of those experts' outputs; the router, the
//! shared expert and the block around it call only this, never a strategy
//! behind it.
//!
//! The experts are `SwiGLU` feed-forwards packed in one pair of tensors,
//! [`PackedExperts`], whose layout is part of the contract (a kernel reads the
//! same parameters):
//!
//! ```text
//! gate_up [E, 2H, W]: rows [0, H) expert e's gate, [H, 2H) its up projection
//! down    [E, W, H]
//! expert_e(x) = down[e] · (silu(gate_e · x) ⊙ (up_e · x))
//! ```
//!
//! `W` is the width the experts run at: the model's, or a latent's.
//!
//! A stack larger than one buffer of its device holds (wgpu's 2 GiB) comes
//! in groups of consecutive experts, each group's pair packed so; every
//! strategy runs the groups in turn into one sum, and keeps each batch of
//! its own under the device's buffer size.
//!
//! How the rows reach their experts is an [`ExpertDispatchStrategy`]. Every
//! strategy computes the same function; [`DenseMasked`] is its definition,
//! and a strategy is accepted by agreeing with it.
//!
//! [`DenseMasked`]: ExpertDispatchStrategy::DenseMasked

use alloc::vec::Vec;

use burn::{
    Tensor,
    config::Config,
    prelude::{
        Int,
        TensorData,
        s,
    },
    tensor::{
        IndexingUpdateOp,
        activation::silu,
    },
};

use crate::{
    burner::{
        device::max_buffer_bytes,
        tensor::{
            Widening,
            WideningScope,
        },
    },
    contracts::unpack_shape_contract,
};

/// A packed stack of `SwiGLU` experts, as [`expert_dispatch`] reads them: in
/// groups of consecutive experts, each group's pair packed as the module
/// docs lay out. A stack one buffer of its device holds is one group
/// ([`whole`](Self::whole)).
#[derive(Clone, Debug)]
pub struct PackedExperts {
    /// Each group's `[E_g, 2H, W]`, in expert order: its experts' gate rows,
    /// then their up rows.
    pub gate_up: Vec<Tensor<3>>,

    /// Each group's `[E_g, W, H]`, in expert order: its experts' down
    /// projections.
    pub down: Vec<Tensor<3>>,
}

impl PackedExperts {
    /// The experts as one group.
    pub fn whole(
        gate_up: Tensor<3>,
        down: Tensor<3>,
    ) -> Self {
        Self {
            gate_up: vec![gate_up],
            down: vec![down],
        }
    }

    /// The expert count, `E`, over every group.
    pub fn n_experts(&self) -> usize {
        self.gate_up.iter().map(|t| t.dims()[0]).sum()
    }

    /// The experts' hidden width, `H`.
    pub fn hidden(&self) -> usize {
        self.down[0].dims()[2]
    }

    /// The width the experts read and write, `W`.
    pub fn width(&self) -> usize {
        self.down[0].dims()[1]
    }

    /// Each group: its first expert, and its pair.
    fn groups(&self) -> impl Iterator<Item = (usize, &Tensor<3>, &Tensor<3>)> {
        let mut first = 0;
        self.gate_up
            .iter()
            .zip(&self.down)
            .map(move |(gate_up, down)| {
                let at = first;
                first += gate_up.dims()[0];
                (at, gate_up, down)
            })
    }

    /// `silu(gate) ⊙ up` of a `[.., 2H]` projection, `[.., H]`.
    fn activate<const D: usize>(
        projected: Tensor<D>,
        hidden: usize,
    ) -> Tensor<D> {
        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            [..., 2 * "H"],
            &projected.dims(),
            &[("H", hidden)]
        );
        let gate = projected.clone().slice_dim(D - 1, 0..hidden);
        let up = projected.slice_dim(D - 1, hidden..2 * hidden);
        silu(gate) * up
    }
}

/// How [`expert_dispatch`] brings rows to their experts.
#[derive(Config, Copy, Debug, PartialEq, Eq)]
pub enum ExpertDispatchStrategy {
    /// Every expert on every row, weighted by a dense `[N, E]` matrix that is
    /// zero off the chosen experts: the seam's definition, and the reference
    /// every other strategy is held to. `E` times the work; for tests.
    DenseMasked,

    /// Rows grouped by expert: the chosen ids read on the host once, then
    /// every expert that any row chose run in one batched matmul over its
    /// rows, gathered, and scattered back. The buckets are padded to the
    /// largest one's size and the experts' count up, each to a power of two
    /// (into a scratch row, at weight zero), so a shape-keyed autotune sees
    /// recurring shapes; exact, since the padding is sized from the buckets.
    /// On a device with a buffer cap, the experts run in batches under it.
    /// A prefill's form.
    Bucketed,

    /// Each row's `k` experts' weights gathered into a batch of their own,
    /// then one batched matmul: no host read, and `N k` copies of an
    /// expert's weights. A decode step's form.
    Gathered,

    /// [`Gathered`](Self::Gathered) for at most
    /// [`AUTO_GATHER_ROWS`](ExpertDispatchStrategy::AUTO_GATHER_ROWS) rows,
    /// [`Bucketed`](Self::Bucketed) past that. The default.
    Auto,
}

// By hand: `Config`'s derive copies the enum without `Default`'s, so a
// `#[default]` variant does not compile.
#[allow(clippy::derivable_impls)]
impl Default for ExpertDispatchStrategy {
    fn default() -> Self {
        Self::Auto
    }
}

impl ExpertDispatchStrategy {
    /// The most rows [`Auto`](Self::Auto) gathers for.
    pub const AUTO_GATHER_ROWS: usize = 8;

    /// The strategy that runs `rows` rows: `Auto` resolved, the others as
    /// they are.
    pub fn resolve(
        self,
        rows: usize,
    ) -> Self {
        match self {
            Self::Auto if rows <= Self::AUTO_GATHER_ROWS => Self::Gathered,
            Self::Auto => Self::Bucketed,
            other => other,
        }
    }
}

/// The weighted sum of each row's chosen experts' outputs:
/// `y[n] = Σ_j weights[n, j] · expert_{ids[n, j]}(x[n])`.
///
/// The sum is taken widened to f32 ([`Widening::F32`]) and returned in `x`'s
/// dtype.
///
/// # Arguments
/// - `x`: `[N, W]`, the rows.
/// - `ids`: `[N, k]`, each row's chosen experts, distinct within a row.
/// - `weights`: `[N, k]`, their weights.
/// - `experts`: the packed experts.
/// - `strategy`: how rows reach their experts.
///
/// # Returns
/// - `[N, W]`.
///
/// # Panics
/// If the shapes disagree, the groups' pairs disagree in number or in their
/// experts, or (for [`Bucketed`](ExpertDispatchStrategy::Bucketed)) an id
/// is not an expert.
pub fn expert_dispatch(
    x: Tensor<2>,
    ids: Tensor<2, Int>,
    weights: Tensor<2>,
    experts: &PackedExperts,
    strategy: ExpertDispatchStrategy,
) -> Tensor<2> {
    let [n, w] = unpack_shape_contract!(
        ["N", "W"],
        &x.dims(),
        &["N", "W"],
        &[("W", experts.width())]
    );
    #[cfg(not(any(debug_assertions, test)))]
    let _ = w;
    let [k] = unpack_shape_contract!(["N", "k"], &ids.dims(), &["k"], &[("N", n)]);
    #[cfg(not(any(debug_assertions, test)))]
    let _ = k;
    #[cfg(any(debug_assertions, test))]
    crate::contracts::assert_shape_contract_periodically!(
        ["N", "k"],
        &weights.dims(),
        &[("N", n), ("k", k)]
    );
    assert!(
        experts.gate_up.len() == experts.down.len()
            && experts
                .gate_up
                .iter()
                .zip(&experts.down)
                .all(|(gate_up, down)| gate_up.dims()[0] == down.dims()[0]),
        "the experts' gate_up and down groups disagree"
    );
    let y = Widening::F32.around(x.dtype(), |scope| match strategy.resolve(n) {
        ExpertDispatchStrategy::DenseMasked => dense_masked(x, ids, weights, experts, scope),
        ExpertDispatchStrategy::Bucketed => {
            let cap = max_buffer_bytes(&x.device());
            bucketed(x, ids, weights, experts, scope, cap)
        }
        ExpertDispatchStrategy::Gathered | ExpertDispatchStrategy::Auto => {
            gathered(x, ids, weights, experts, scope)
        }
    });
    #[cfg(any(debug_assertions, test))]
    crate::contracts::assert_shape_contract_periodically!(
        ["N", "W"],
        &y.dims(),
        &[("N", n), ("W", w)]
    );
    y
}

/// Every expert on every row, `[E_g, N, W]` group by group, weighted by the
/// dense routing matrix's columns of the group and summed in `scope`'s
/// compute dtype.
fn dense_masked(
    x: Tensor<2>,
    ids: Tensor<2, Int>,
    weights: Tensor<2>,
    experts: &PackedExperts,
    scope: &WideningScope,
) -> Tensor<2> {
    let [n, w] = unpack_shape_contract!(["N", "W"], &x.dims());
    let (e, h) = (experts.n_experts(), experts.hidden());
    // [N, E]: each row's weights at its chosen experts, zero elsewhere.
    let dense = Tensor::<2>::zeros([n, e], (&weights.device(), scope.compute())).scatter(
        1,
        ids,
        scope.widen(weights),
        IndexingUpdateOp::Add,
    );
    let mut y: Option<Tensor<2>> = None;
    for (first, gate_up, down) in experts.groups() {
        let eg = gate_up.dims()[0];
        // [E_g, N, 2H] -> [E_g, N, H] -> [E_g, N, W]
        let projected = x
            .clone()
            .unsqueeze::<3>()
            .expand([eg, n, w])
            .matmul(gate_up.clone().swap_dims(1, 2));
        let outputs =
            scope.widen(PackedExperts::activate(projected, h).matmul(down.clone().swap_dims(1, 2)));
        let routed = dense.clone().slice(s![.., first..first + eg]);
        let part = (outputs * routed.swap_dims(0, 1).unsqueeze_dim::<3>(2))
            .sum_dim(0)
            .reshape([n, w]);
        y = Some(match y {
            Some(y) => y + part,
            None => part,
        });
    }
    y.expect("experts in a group")
}

/// Each row's `k` experts gathered, group by group: `[N k, 2H, W]` and
/// `[N k, W, H]`, one batched matmul each, weighted and summed over `k` in
/// `scope`'s compute dtype. Of a stack in several groups, each group gathers
/// every row's ids shifted to it and clamped into it, the weights of the
/// ids outside it zero: no host read, `G` times the gathers.
fn gathered(
    x: Tensor<2>,
    ids: Tensor<2, Int>,
    weights: Tensor<2>,
    experts: &PackedExperts,
    scope: &WideningScope,
) -> Tensor<2> {
    let [n, w] = unpack_shape_contract!(["N", "W"], &x.dims());
    let [k] = unpack_shape_contract!(["N", "k"], &ids.dims(), &["k"], &[("N", n)]);
    let (e, h) = (experts.n_experts(), experts.hidden());
    // [N k, 1, W]
    let rows = x
        .unsqueeze_dim::<3>(1)
        .expand([n, k, w])
        .reshape([n * k, 1, w]);
    let weights = scope.widen(weights);
    let mut y: Option<Tensor<2>> = None;
    for (first, gate_up, down) in experts.groups() {
        let eg = gate_up.dims()[0];
        let (local, weights) = if eg == e {
            (ids.clone(), weights.clone())
        } else {
            let local = ids.clone().sub_scalar(first as i64);
            let outside = local
                .clone()
                .lower_elem(0)
                .bool_or(local.clone().greater_equal_elem(eg as i64));
            (
                local.clamp(0, eg as i64 - 1),
                weights.clone().mask_fill(outside, 0.0),
            )
        };
        let flat = local.reshape([n * k]);
        let projected = rows
            .clone()
            .matmul(gate_up.clone().select(0, flat.clone()).swap_dims(1, 2));
        let outputs = scope.widen(
            PackedExperts::activate(projected, h)
                .matmul(down.clone().select(0, flat).swap_dims(1, 2))
                .reshape([n, k, w]),
        );
        let part = (outputs * weights.unsqueeze_dim::<3>(2))
            .sum_dim(1)
            .reshape([n, w]);
        y = Some(match y {
            Some(y) => y + part,
            None => part,
        });
    }
    y.expect("experts in a group")
}

/// The rows grouped by expert, group by group of the stack, its hit experts
/// run in batched matmuls: `[E', M, W]`, `M` the batch's largest bucket and
/// `E'` its hit experts' count, each rounded up to a power of two. The
/// padding reads row 0 and a zero weight, and is scattered into an
/// `[N + 1, W]` sum's last row, in `scope`'s compute dtype.
///
/// A group's hit experts run in one batch, or, under a buffer cap in bytes
/// (the device's [`max_buffer_bytes`]), in as few as keep each batch's
/// activations and gathered weights under it.
fn bucketed(
    x: Tensor<2>,
    ids: Tensor<2, Int>,
    weights: Tensor<2>,
    experts: &PackedExperts,
    scope: &WideningScope,
    cap: Option<u64>,
) -> Tensor<2> {
    let [n, w] = unpack_shape_contract!(["N", "W"], &x.dims());
    let [k] = unpack_shape_contract!(["N", "k"], &ids.dims(), &["k"], &[("N", n)]);
    let (e, h) = (experts.n_experts(), experts.hidden());
    let device = x.device();
    let chosen: Vec<i64> = ids
        .into_data()
        .try_into_vec_as::<i64>()
        .expect("expert ids as integers");
    // Per expert, the flat positions `row * k + j` that chose it.
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); e];
    for (position, &id) in chosen.iter().enumerate() {
        let id = usize::try_from(id)
            .ok()
            .filter(|&id| id < e)
            .unwrap_or_else(|| panic!("expert id {id} of {e} experts"));
        buckets[id].push(position);
    }
    let index = |v: Vec<i64>| {
        let len = v.len();
        Tensor::<1, Int>::from_data(TensorData::new(v, [len]), &device)
    };
    // The weights, flat, with a zero at `n k` for the padding.
    let flat_weights = Tensor::cat(
        vec![
            scope.widen(weights).reshape([n * k]),
            Tensor::zeros([1], (&device, scope.compute())),
        ],
        0,
    );
    // Bytes of one slot's activations per row of depth, and of its weights.
    let element = x.dtype().size().max(4);
    let (slot_row_bytes, slot_weight_bytes) = (2 * h * element, 3 * h * w * element);
    let mut sum = Tensor::<2>::zeros([n + 1, w], (&device, scope.compute()));
    for (first, gate_up, down) in experts.groups() {
        let eg = gate_up.dims()[0];
        let hit: Vec<usize> = (0..eg)
            .filter(|&i| !buckets[first + i].is_empty())
            .collect();
        let Some(depth) = hit.iter().map(|&i| buckets[first + i].len()).max() else {
            continue;
        };
        let depth = depth.next_power_of_two();
        let per_batch = cap.map_or(hit.len(), |cap| {
            let fits = (cap as usize / (depth * slot_row_bytes))
                .min(cap as usize / slot_weight_bytes)
                .max(1);
            // The batch rounds up to a power of two: keep it under the cap.
            1 << (usize::BITS - 1 - fits.leading_zeros())
        });
        for batch in hit.chunks(per_batch) {
            let slots = batch.len().next_power_of_two();
            let depth = batch
                .iter()
                .map(|&i| buckets[first + i].len())
                .max()
                .unwrap_or(1)
                .next_power_of_two();
            // Per slot and depth: the row read, the row written, the
            // weight's flat position. Padding reads row 0, writes the scratch
            // row `n`, and weighs by the appended zero at `n k`.
            let cells = slots * depth;
            let (mut reads, mut writes, mut picks) = (
                Vec::with_capacity(cells),
                Vec::with_capacity(cells),
                Vec::with_capacity(cells),
            );
            let mut slot_experts = Vec::with_capacity(slots);
            for slot in 0..slots {
                let local = batch.get(slot).copied();
                let bucket = local.map_or(&[][..], |i| &buckets[first + i][..]);
                slot_experts.push(local.unwrap_or(batch[0]) as i64);
                for d in 0..depth {
                    match bucket.get(d) {
                        Some(&p) => {
                            reads.push((p / k) as i64);
                            writes.push((p / k) as i64);
                            picks.push(p as i64);
                        }
                        None => {
                            reads.push(0);
                            writes.push(n as i64);
                            picks.push((n * k) as i64);
                        }
                    }
                }
            }
            // [E', 2H, W] and [E', W, H]: the group itself when every one of
            // its experts is in the batch in order, else the batch's gathered.
            let (gate_up, down) = if slots == eg && batch.len() == eg {
                (gate_up.clone(), down.clone())
            } else {
                let slot_experts = index(slot_experts);
                (
                    gate_up.clone().select(0, slot_experts.clone()),
                    down.clone().select(0, slot_experts),
                )
            };
            // [E', M, W]
            let rows = x.clone().select(0, index(reads)).reshape([slots, depth, w]);
            let out = PackedExperts::activate(rows.matmul(gate_up.swap_dims(1, 2)), h)
                .matmul(down.swap_dims(1, 2))
                .reshape([cells, w]);
            let scaled = scope.widen(out)
                * flat_weights
                    .clone()
                    .select(0, index(picks))
                    .unsqueeze_dim(1);
            sum = sum.select_assign(0, index(writes), scaled, IndexingUpdateOp::Add);
        }
    }
    sum.slice(s![..n])
}

#[cfg(test)]
mod tests {
    use burn::tensor::{
        Device,
        Distribution,
        Tolerance,
    };
    use serial_test::serial;

    use super::*;
    use crate::support::testing::{
        DeviceMemoryGuard,
        assert_tensors_close,
        cpu_device,
        performance_device,
        seeded_tensor,
    };

    fn experts(
        e: usize,
        h: usize,
        w: usize,
        device: &Device,
    ) -> PackedExperts {
        PackedExperts::whole(
            seeded_tensor(1, [e, 2 * h, w], Distribution::Normal(0.0, 0.3), device),
            seeded_tensor(2, [e, w, h], Distribution::Normal(0.0, 0.3), device),
        )
    }

    /// `DenseMasked` written out row by row: each chosen expert's `SwiGLU`,
    /// weighted.
    #[test]
    fn test_dense_masked_is_the_definition() {
        let device = cpu_device();
        let (e, h, w) = (4, 6, 5);
        let experts = experts(e, h, w, &device);
        let x: Tensor<2> = seeded_tensor(3, [3, w], Distribution::Default, &device);
        let ids = Tensor::<2, Int>::from_data([[0, 2], [3, 0], [2, 1]], &device);
        let weights = Tensor::<2>::from_data([[0.7f32, 0.3], [0.5, 0.5], [0.1, 0.9]], &device);

        let expert = |e: usize, row: Tensor<2>| {
            let gate_up = experts.gate_up[0]
                .clone()
                .slice(s![e..e + 1])
                .reshape([2 * h, w]);
            let down = experts.down[0].clone().slice(s![e..e + 1]).reshape([w, h]);
            let p = row.matmul(gate_up.transpose());
            let act = silu(p.clone().slice(s![.., ..h])) * p.slice(s![.., h..]);
            act.matmul(down.transpose())
        };
        let chosen = [[0, 2], [3, 0], [2, 1]];
        let ws = [[0.7f32, 0.3], [0.5, 0.5], [0.1, 0.9]];
        let expected = Tensor::cat(
            (0..3)
                .map(|r| {
                    let row = x.clone().slice(s![r..r + 1]);
                    expert(chosen[r][0], row.clone()) * ws[r][0]
                        + expert(chosen[r][1], row) * ws[r][1]
                })
                .collect(),
            0,
        );
        assert_tensors_close(
            &expert_dispatch(
                x,
                ids,
                weights,
                &experts,
                ExpertDispatchStrategy::DenseMasked,
            ),
            &expected,
            Tolerance::default(),
        );
    }

    /// Every strategy agrees with `DenseMasked`: on a batch where one expert
    /// is chosen by no row, one by most rows, with equal weights (ties), and
    /// bucket sizes that are not powers of two; and on a single row. On the
    /// CPU and on the performance device, whose scatters differ.
    #[test]
    #[serial]
    fn test_strategies_agree() {
        let gpu = performance_device();
        let _memory = DeviceMemoryGuard::new(&gpu);
        for device in [cpu_device(), gpu.clone()] {
            strategies_agree(&device);
            all_experts_hit_agree(&device);
        }
    }

    /// Every expert of a power-of-two stack chosen: `Bucketed` runs the stack
    /// as it is, without gathering it.
    fn all_experts_hit_agree(device: &Device) {
        let experts = experts(4, 3, 5, device);
        let ids = Tensor::<2, Int>::from_data([[0, 1], [2, 3], [3, 0]], device);
        let weights = Tensor::<2>::from_data([[0.4f32, 0.6], [0.5, 0.5], [0.2, 0.8]], device);
        let x: Tensor<2> = seeded_tensor(6, [3, 5], Distribution::Default, device);
        assert_tensors_close(
            &expert_dispatch(
                x.clone(),
                ids.clone(),
                weights.clone(),
                &experts,
                ExpertDispatchStrategy::Bucketed,
            ),
            &expert_dispatch(
                x,
                ids,
                weights,
                &experts,
                ExpertDispatchStrategy::DenseMasked,
            ),
            Tolerance::rel_abs(1e-5, 1e-6),
        );
    }

    fn strategies_agree(device: &Device) {
        let device = device.clone();
        let (e, h, w) = (5, 6, 4);
        let experts = experts(e, h, w, &device);
        // Expert 4 is never chosen; expert 0 by six of seven rows.
        let ids = Tensor::<2, Int>::from_data(
            [[0, 1], [0, 2], [3, 0], [0, 1], [2, 0], [1, 3], [0, 2]],
            &device,
        );
        let weights = Tensor::<2>::from_data(
            [
                [0.5f32, 0.5],
                [0.9, 0.1],
                [0.2, 0.8],
                [0.5, 0.5],
                [0.6, 0.4],
                [0.3, 0.7],
                [1.0, 0.0],
            ],
            &device,
        );
        let x: Tensor<2> = seeded_tensor(4, [7, w], Distribution::Default, &device);
        let tolerance = Tolerance::rel_abs(1e-5, 1e-6);
        for (rows, x, ids, weights) in [
            (7, x.clone(), ids.clone(), weights.clone()),
            (
                1,
                x.slice(s![2..3]),
                ids.slice(s![2..3]),
                weights.slice(s![2..3]),
            ),
        ] {
            let reference = expert_dispatch(
                x.clone(),
                ids.clone(),
                weights.clone(),
                &experts,
                ExpertDispatchStrategy::DenseMasked,
            );
            for strategy in [
                ExpertDispatchStrategy::Bucketed,
                ExpertDispatchStrategy::Gathered,
                ExpertDispatchStrategy::Auto,
            ] {
                assert_tensors_close(
                    &expert_dispatch(x.clone(), ids.clone(), weights.clone(), &experts, strategy),
                    &reference,
                    tolerance,
                );
                assert_eq!(
                    expert_dispatch(x.clone(), ids.clone(), weights.clone(), &experts, strategy)
                        .dims(),
                    [rows, w]
                );
            }
        }
    }

    /// `experts` in groups of `sizes` consecutive experts.
    fn grouped(
        experts: &PackedExperts,
        sizes: &[usize],
    ) -> PackedExperts {
        let (mut gate_up, mut down, mut first) = (Vec::new(), Vec::new(), 0);
        for &size in sizes {
            gate_up.push(experts.gate_up[0].clone().slice(s![first..first + size]));
            down.push(experts.down[0].clone().slice(s![first..first + size]));
            first += size;
        }
        PackedExperts { gate_up, down }
    }

    /// A stack in groups computes the whole stack's values by every
    /// strategy: groups of one, of two, and uneven ones, a group no row
    /// chooses among them; many rows and one. On the CPU and on the
    /// performance device.
    #[test]
    #[serial]
    fn test_groups_are_whole() {
        let gpu = performance_device();
        let _memory = DeviceMemoryGuard::new(&gpu);
        for device in [cpu_device(), gpu.clone()] {
            let (e, h, w) = (5, 6, 4);
            let whole = experts(e, h, w, &device);
            // Expert 4 is never chosen.
            let ids = Tensor::<2, Int>::from_data(
                [[0, 1], [0, 2], [3, 0], [0, 1], [2, 0], [1, 3], [0, 2]],
                &device,
            );
            let weights: Tensor<2> =
                seeded_tensor(7, [7, 2], Distribution::Uniform(0.0, 1.0), &device);
            let x: Tensor<2> = seeded_tensor(4, [7, w], Distribution::Default, &device);
            for rows in [7, 1] {
                let (x, ids, weights) = (
                    x.clone().slice(s![..rows]),
                    ids.clone().slice(s![..rows]),
                    weights.clone().slice(s![..rows]),
                );
                let reference = expert_dispatch(
                    x.clone(),
                    ids.clone(),
                    weights.clone(),
                    &whole,
                    ExpertDispatchStrategy::DenseMasked,
                );
                for sizes in [&[1, 1, 1, 1, 1][..], &[2, 2, 1], &[3, 2], &[4, 1]] {
                    let experts = grouped(&whole, sizes);
                    assert_eq!(experts.n_experts(), e);
                    for strategy in [
                        ExpertDispatchStrategy::DenseMasked,
                        ExpertDispatchStrategy::Bucketed,
                        ExpertDispatchStrategy::Gathered,
                    ] {
                        assert_tensors_close(
                            &expert_dispatch(
                                x.clone(),
                                ids.clone(),
                                weights.clone(),
                                &experts,
                                strategy,
                            ),
                            &reference,
                            Tolerance::rel_abs(1e-5, 1e-6),
                        );
                    }
                }
            }
        }
    }

    /// Under a buffer cap too small for a group's hit experts at once,
    /// `Bucketed` runs them in batches, a slot at a time at the least, to
    /// the same values.
    #[test]
    fn test_capped_buckets_are_whole() {
        let device = cpu_device();
        let (e, h, w) = (5, 6, 4);
        let experts = experts(e, h, w, &device);
        let ids = Tensor::<2, Int>::from_data(
            [[0, 1], [0, 2], [3, 0], [0, 1], [2, 0], [1, 3], [0, 2]],
            &device,
        );
        let weights: Tensor<2> = seeded_tensor(7, [7, 2], Distribution::Uniform(0.0, 1.0), &device);
        let x: Tensor<2> = seeded_tensor(4, [7, w], Distribution::Default, &device);
        let scope = Widening::F32.scope(x.dtype());
        let run = |cap| {
            bucketed(
                x.clone(),
                ids.clone(),
                weights.clone(),
                &experts,
                &scope,
                cap,
            )
        };
        let whole = run(None);
        // One slot's weights are 3 H W 4 = 288 bytes; its activations at
        // depth 8 (expert 0's six rows, rounded up), 2 H 4 = 48 a row.
        for cap in [1, 400, 800, 2000] {
            assert_tensors_close(&run(Some(cap)), &whole, Tolerance::rel_abs(1e-5, 1e-6));
        }
    }

    /// `Auto` gathers for a few rows and buckets for more.
    #[test]
    fn test_auto_resolves_by_rows() {
        let auto = ExpertDispatchStrategy::default();
        assert_eq!(auto, ExpertDispatchStrategy::Auto);
        assert_eq!(auto.resolve(1), ExpertDispatchStrategy::Gathered);
        assert_eq!(
            auto.resolve(ExpertDispatchStrategy::AUTO_GATHER_ROWS),
            ExpertDispatchStrategy::Gathered
        );
        assert_eq!(
            auto.resolve(ExpertDispatchStrategy::AUTO_GATHER_ROWS + 1),
            ExpertDispatchStrategy::Bucketed
        );
        assert_eq!(
            ExpertDispatchStrategy::DenseMasked.resolve(1),
            ExpertDispatchStrategy::DenseMasked
        );
    }

    /// Every strategy sums an f64 batch in f64: the output is the f64
    /// definition's, row by row, to f64's precision, far inside an f32
    /// sum's error.
    #[test]
    fn test_dispatch_keeps_f64() {
        use burn::tensor::DType;

        let device = cpu_device();
        assert!(device.supports_dtype(DType::F64));
        let (e, h, w) = (4, 6, 5);
        let packed = experts(e, h, w, &device);
        let experts = PackedExperts::whole(
            packed.gate_up[0].clone().cast(DType::F64),
            packed.down[0].clone().cast(DType::F64),
        );
        let x = seeded_tensor::<2>(3, [3, w], Distribution::Default, &device).cast(DType::F64);
        let chosen = [[0, 2], [3, 0], [2, 1]];
        let ws = [[0.7f64, 0.3], [0.5, 0.5], [0.1, 0.9]];
        let ids = Tensor::<2, Int>::from_data([[0, 2], [3, 0], [2, 1]], &device);
        let weights = Tensor::<2>::from_data(ws, (&device, DType::F64));

        let expert = |e: usize, row: Tensor<2>| {
            let gate_up = experts.gate_up[0]
                .clone()
                .slice(s![e..e + 1])
                .reshape([2 * h, w]);
            let down = experts.down[0].clone().slice(s![e..e + 1]).reshape([w, h]);
            let p = row.matmul(gate_up.transpose());
            let act = silu(p.clone().slice(s![.., ..h])) * p.slice(s![.., h..]);
            act.matmul(down.transpose())
        };
        let expected = Tensor::cat(
            (0..3)
                .map(|r| {
                    let row = x.clone().slice(s![r..r + 1]);
                    expert(chosen[r][0], row.clone()).mul_scalar(ws[r][0])
                        + expert(chosen[r][1], row).mul_scalar(ws[r][1])
                })
                .collect(),
            0,
        );
        for strategy in [
            ExpertDispatchStrategy::DenseMasked,
            ExpertDispatchStrategy::Gathered,
            ExpertDispatchStrategy::Bucketed,
        ] {
            let y = expert_dispatch(x.clone(), ids.clone(), weights.clone(), &experts, strategy);
            assert_eq!(y.dtype(), DType::F64, "{strategy:?}");
            y.into_data()
                .assert_approx_eq::<f64>(&expected.clone().into_data(), Tolerance::absolute(1e-12));
        }
    }
}
