use alloc::format;

use crate::{
    burner::module::{
        Indices,
        Rekey,
    },
    errors::{
        BunsenResult,
        ConstraintError,
        Rule,
    },
};

/// Validates a sequence's steps as `owner`'s `steps`: non-empty, and each
/// step that requires input channels gets the channels the steps before it
/// produce. `in_channels` and `out_channels_for` read a step's channels.
///
/// # Errors
///
/// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
/// [`ConstraintError`] cause: an empty sequence, or a channel break.
pub(crate) fn try_validate_chain<T>(
    owner: &'static str,
    steps: &[T],
    in_channels: impl Fn(&T) -> Option<usize>,
    out_channels_for: impl Fn(&T, usize) -> usize,
) -> BunsenResult<()> {
    if steps.is_empty() {
        return Err(ConstraintError::zero_or_empty(owner, "steps").into());
    }
    let mut running: Option<usize> = None;
    for (index, step) in steps.iter().enumerate() {
        let wants = in_channels(step);
        if let (Some(out), Some(r#in)) = (running, wants)
            && out != r#in
        {
            return Err(ConstraintError::new(
                owner,
                "steps",
                Rule::Chain {
                    index,
                    out: format!("{out} channels"),
                    r#in: format!("{in} channels"),
                },
            )
            .into());
        }
        running = running.or(wants).map(|c| out_channels_for(step, c));
    }
    Ok(())
}

/// A checkpoint's flatly named, 1-based convolutions onto a sequence of conv
/// steps: `{n}.{rest}` is step `n - 1`'s `conv.{rest}`. The body of
/// [`MapSeq1d::one_based_conv_rekey`](super::MapSeq1d::one_based_conv_rekey)
/// and [`MapSeq2d::one_based_conv_rekey`](super::MapSeq2d::one_based_conv_rekey).
pub(crate) fn one_based_conv_rekey() -> Rekey {
    Rekey::pass_rest().mount_indexed_with(
        "",
        "steps.",
        Indices::From(1),
        Rekey::keep_rest().rename("", "conv."),
    )
}
