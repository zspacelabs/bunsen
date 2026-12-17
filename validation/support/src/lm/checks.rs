//! A decode held to the reference's record.

use bunsen::{
    ops::transformers::attention::{
        KVCacheStorage,
        testing::KV_CACHE_STORAGES,
    },
    support::testing::{
        NamedBound,
        NamedTolerance,
        ToleranceMeasurement,
        ToleranceReportEntry,
    },
};
use burn::{
    Tensor,
    tensor::{
        DType,
        Device,
    },
};

use super::GreedyRecord;
use crate::argmax;

/// The top-1 minus top-2 logit under which a greedy step is a near-tie: two
/// float32 implementations may pick either token there, and their decodes
/// part. Each decode's near-ties go into the tolerance report
/// ([`report_near_ties`]).
///
/// The steps each crate compared, those that parted and the largest margin
/// one parted at are in the tolerance ledger, `validation/tolerances.yml`
/// (each crate's `near tie`).
pub const NEAR_TIE: NamedBound = NamedBound::new("near tie", 0.02);

/// The bf16 counterpart of [`NEAR_TIE`]: two bf16 implementations can each
/// be bf16's own error from float32, in opposite directions, so a step whose
/// margin is under this may go either way.
///
/// Its record is in the tolerance ledger, `validation/tolerances.yml`
/// (each crate's `bf16 near tie`), as [`NEAR_TIE`]'s.
pub const BF16_NEAR_TIE: NamedBound = NamedBound::new("bf16 near tie", 0.5);

/// The tolerance of a bf16 prefill's logits against the reference's bf16
/// logits, given the reference's own bf16 error (`own`, its bf16 logits'
/// distance from its float32 ones): relative `5e-2`, absolute twice `own`
/// (two bf16 implementations can each be `own` from float32, in opposite
/// directions), at least [`BF16_NEAR_TIE`]'s reach.
///
/// Its worst measurement is in the tolerance ledger,
/// `validation/tolerances.yml` (each crate's `bf16 logits`).
pub fn bf16_logits_tolerance(own: f64) -> NamedTolerance {
    NamedTolerance::new(
        "bf16 logits",
        5e-2,
        (2.0 * own).max(BF16_NEAR_TIE.value.default_value()),
    )
}

/// The bound of a bf16 prefill's logits at the end of a long conversation
/// against the reference's bf16 logits (their largest absolute difference),
/// given the reference's own bf16 error there (`own`, its bf16 logits'
/// distance from its float32 ones): twice `own`, as two bf16
/// implementations can each be `own` from float32, in opposite directions.
///
/// Its worst measurement is in the tolerance ledger,
/// `validation/tolerances.yml` (each crate's `long bf16 logits`).
pub fn long_bf16_logits_bound(own: f64) -> NamedBound {
    NamedBound::new("long bf16 logits", 2.0 * own)
}

/// Appends to the tolerance report, when one is asked for
/// ([`TOLERANCE_REPORT_ENV`](bunsen::support::testing::TOLERANCE_REPORT_ENV)),
/// a decode's near-ties under `near_tie` on `device`'s backend: `steps`
/// steps held to the reference's tokens, and the reference's margin at each
/// step that parted from them. At the caller's location.
///
/// # Panics
/// When the report asked for cannot be written.
#[track_caller]
pub fn report_near_ties(
    near_tie: NamedBound,
    steps: usize,
    parting_margins: &[f64],
    device: &Device,
) {
    if !ToleranceReportEntry::is_asked_for() {
        return;
    }
    ToleranceReportEntry::new(
        device,
        Some(near_tie.name),
        ToleranceMeasurement::NearTie {
            bound: near_tie.on(device),
            steps,
            parted: parting_margins.len(),
            largest_parting_margin: parting_margins.iter().copied().reduce(f64::max),
        },
    )
    .append();
}

/// Holds each of `steps`' argmax to the reference's token in `ids`, but
/// where the reference's margin (`margins`) is under `near_tie` on the
/// steps' backend, and reports the decode's near-ties
/// ([`report_near_ties`]). A failure names `what`, the step, and the
/// reference by `reference`.
///
/// # Returns
/// How many near-ties parted them.
///
/// # Panics
/// When a step's argmax is not its token where the reference's margin is
/// `near_tie` or more.
#[track_caller]
pub fn assert_greedy_steps(
    what: &str,
    reference: &str,
    ids: &[i64],
    margins: &[f64],
    steps: &[Tensor<2>],
    near_tie: NamedBound,
) -> usize {
    let Some(device) = steps.first().map(Tensor::device) else {
        return 0;
    };
    let bound = near_tie.on(&device);
    let mut parting = Vec::new();
    for (k, logits) in steps.iter().enumerate() {
        let got = argmax(logits);
        if got != ids[k] {
            assert!(
                margins[k] < bound,
                "{what}, step {k}: {got}, {reference} {} by a margin of {}",
                ids[k],
                margins[k]
            );
            parting.push(margins[k]);
        }
    }
    report_near_ties(near_tie, steps.len(), &parting, &device);
    parting.len()
}

/// Holds `steps`, bunsen's decode fed `record`'s tokens, to it: the
/// prefill's logits within `tolerance` of the reference's, and each step's
/// argmax its token, but where the reference's margin is under `near_tie`
/// ([`assert_greedy_steps`]). Reports the agreement on stderr, under `what`.
///
/// # Returns
/// How many near-ties parted them.
///
/// # Panics
/// When the prefill's logits are out of `tolerance`, or a step's argmax is
/// not its token where the reference's margin is `near_tie` or more.
#[track_caller]
pub fn assert_decode(
    what: &str,
    record: &GreedyRecord,
    steps: &[Tensor<2>],
    tolerance: NamedTolerance,
    near_tie: NamedBound,
) -> usize {
    let error = record.last_logits.assert_matches(
        &format!("{what} prefill logits"),
        steps[0].clone(),
        tolerance,
    );
    let ties = assert_greedy_steps(
        what,
        "transformers",
        &record.ids,
        &record.margins,
        steps,
        near_tie,
    );
    eprintln!(
        "{what}: prefill logits within {error}; {} of {} tokens agree ({ties} near-ties): {:?}",
        steps.len() - ties,
        steps.len(),
        record.text
    );
    ties
}

/// Holds `row`'s model, loaded in bf16, to `record`, the reference's bf16
/// decode, through every KV cache storage: the model's weights bf16
/// (`model_dtype`), the logits leaving it in f32, the prefill's logits
/// within [`bf16_logits_tolerance`] of the reference's, and each step its
/// token but a [`BF16_NEAR_TIE`].
///
/// # Arguments
/// * `decode` - bunsen's decode of `record`'s prompt, fed its tokens, through a
///   cache under the storage: the `[1, vocab]` logits after the prefill and
///   after each step.
///
/// # Panics
/// When `record` has no bf16 error of its own, the model is not bf16, the
/// logits are not f32, or [`assert_decode`] fails.
#[track_caller]
pub fn assert_bf16_row(
    row: &str,
    record: &GreedyRecord,
    model_dtype: DType,
    mut decode: impl FnMut(KVCacheStorage) -> Vec<Tensor<2>>,
) {
    let own = record.f32_last_logits_max_abs.expect("bf16's own error");
    assert_eq!(
        model_dtype,
        DType::BF16,
        "{row}: performance() keeps bf16 where CUDA accelerates it"
    );
    for storage in KV_CACHE_STORAGES {
        let steps = decode(storage);
        assert_eq!(
            steps[0].dtype(),
            DType::F32,
            "{row}: the logits leave in f32"
        );
        assert_decode(
            &format!("{row} {storage:?} bf16 (transformers' own bf16 error {own:.3})"),
            record,
            &steps,
            bf16_logits_tolerance(own),
            BF16_NEAR_TIE,
        );
    }
}

#[cfg(test)]
mod tests {
    use bunsen::support::testing::{
        TensorRecord,
        cpu_device,
    };
    use burn::tensor::TensorData;

    use super::*;

    /// A record of two steps over a vocabulary of 3, its prefill's logits
    /// `[0, 1, 2]` and its tokens `2, 0`, the second step a near-tie.
    fn record() -> GreedyRecord {
        GreedyRecord {
            prompt: None,
            prompt_ids: vec![5],
            ids: vec![2, 0],
            text: "ab".into(),
            margins: vec![1.0, 0.01],
            last_logits: TensorRecord {
                shape: vec![1, 3],
                sum: 3.0,
                abs_sum: 3.0,
                stride: 1,
                samples: vec![0.0, 1.0, 2.0],
            },
            window: None,
            lm_head_vs_embed_max_abs: None,
            f32_last_logits_max_abs: Some(0.1),
        }
    }

    fn logits(values: [f32; 3]) -> Tensor<2> {
        Tensor::from_data(TensorData::new(values.to_vec(), [1, 3]), &cpu_device())
    }

    const EXACT: NamedTolerance = NamedTolerance::new("exact", 0.0, 1e-6);

    #[test]
    fn test_long_bf16_logits_bound() {
        assert_eq!(long_bf16_logits_bound(0.25).value.default_value(), 0.5);
    }

    #[test]
    fn test_bf16_logits_tolerance() {
        let (_, small) = bf16_logits_tolerance(0.1).rel_abs.default_value();
        let (relative, large) = bf16_logits_tolerance(0.4).rel_abs.default_value();
        assert_eq!(small, 0.5);
        assert_eq!(large, 0.8);
        assert_eq!(relative, 5e-2);
    }

    /// A step that parts from the record at a near-tie counts; every other
    /// step agrees.
    #[test]
    fn test_assert_decode_counts_near_ties() {
        let steps = [logits([0.0, 1.0, 2.0]), logits([0.0, 1.0, 0.5])];
        assert_eq!(assert_decode("toy", &record(), &steps, EXACT, NEAR_TIE), 1);
        let steps = [logits([0.0, 1.0, 2.0]), logits([1.0, 0.0, 0.5])];
        assert_eq!(assert_decode("toy", &record(), &steps, EXACT, NEAR_TIE), 0);
    }

    /// A step that parts from the record where the margin is no near-tie
    /// fails.
    #[test]
    #[should_panic(expected = "toy, step 0: 2, transformers 1 by a margin of 1")]
    fn test_assert_decode_rejects_a_clear_step() {
        let mut record = record();
        record.ids[0] = 1;
        assert_decode("toy", &record, &[logits([0.0, 1.0, 2.0])], EXACT, NEAR_TIE);
    }

    /// Prefill logits out of the tolerance fail.
    #[test]
    #[should_panic(expected = "toy prefill logits")]
    fn test_assert_decode_rejects_the_prefill() {
        let steps = [logits([0.0, 1.5, 2.0])];
        assert_decode("toy", &record(), &steps, EXACT, NEAR_TIE);
    }

    /// A bf16 row's model must be bf16.
    #[test]
    #[should_panic(expected = "row: performance() keeps bf16")]
    fn test_assert_bf16_row_rejects_an_f32_model() {
        assert_bf16_row("row", &record(), DType::F32, |_| unreachable!());
    }

    /// A bf16 row decodes once per KV cache storage.
    #[test]
    fn test_assert_bf16_row_decodes_every_storage() {
        let mut storages = Vec::new();
        assert_bf16_row("row", &record(), DType::BF16, |storage| {
            storages.push(storage);
            vec![logits([0.0, 1.0, 2.0]), logits([1.0, 0.0, 0.5])]
        });
        assert_eq!(storages, KV_CACHE_STORAGES);
    }
}
