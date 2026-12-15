//! Pool shape arithmetic.

use alloc::format;

use burn::nn::PaddingConfig2d;

use super::get_same_padding;
use crate::errors::{
    BunsenResult,
    ConstraintError,
    ResultContext,
};

/// The output length of a pool along one axis: windows of `kernel_size`
/// taps `dilation` apart, laid `stride` apart over the input padded by
/// `before` and `after`:
///
/// ```text
/// span = dilation * (kernel_size - 1) + 1
/// out  = floor((input_size + before + after - span) / stride) + 1
/// ```
///
/// In ceil mode the division rounds up, and a last window that starts in the
/// end padding is dropped, as torch's pools drop it.
///
/// # Reference
///
/// - [pytorch max_pool2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.MaxPool2d.html)
///
/// # Arguments
///
/// - `input_size`: the input length along the axis.
/// - `kernel_size`: the window's taps, > 0.
/// - `stride`: the step between windows, > 0.
/// - `padding`: `[before, after]`, the padding at each end.
/// - `dilation`: the step between a window's taps, > 0.
/// - `ceil_mode`: whether a last partial window counts.
///
/// # Errors
///
/// A [`ConstraintError`] for a zero kernel, stride or dilation, or a window
/// that does not fit the padded input (no output).
pub fn try_pool1d_output_size(
    input_size: usize,
    kernel_size: usize,
    stride: usize,
    padding: [usize; 2],
    dilation: usize,
    ceil_mode: bool,
) -> BunsenResult<usize> {
    const OWNER: &str = "try_pool1d_output_size";
    for (name, value) in [
        ("kernel_size", kernel_size),
        ("stride", stride),
        ("dilation", dilation),
    ] {
        if value == 0 {
            return Err(ConstraintError::zero_or_empty(OWNER, name).into());
        }
    }
    let [before, after] = padding;
    let span = dilation * (kernel_size - 1) + 1;
    let Some(free) = (input_size + before + after).checked_sub(span) else {
        return Err(ConstraintError::custom(
            OWNER,
            "input_size",
            format!(
                "{input_size} padded {padding:?} has no output under kernel_size {kernel_size}, \
                 dilation {dilation}"
            ),
        )
        .into());
    };
    let out = if ceil_mode {
        free.div_ceil(stride) + 1
    } else {
        free / stride + 1
    };
    Ok(if ceil_mode && (out - 1) * stride >= input_size + before {
        out - 1
    } else {
        out
    })
}

/// The output resolution of a 2D pool: [`try_pool1d_output_size`] along each
/// axis, padded as `padding` states.
///
/// [`PaddingConfig2d::Same`] pads as burn's pools pad it: each axis'
/// [`get_same_padding`] for the undilated kernel, the odd pixel at the end
/// (bottom, right).
///
/// # Arguments
///
/// - `input_resolution`: `[height, width]`.
/// - `kernel_size`, `stride`, `dilation`: `[height, width]`, each > 0.
/// - `padding`: the pool's padding.
/// - `ceil_mode`: whether a last partial window counts.
///
/// # Returns
///
/// `[out_height, out_width]`.
///
/// # Errors
///
/// As [`try_pool1d_output_size`], on the first axis that fails, naming it.
pub fn try_pool_output_resolution(
    input_resolution: [usize; 2],
    kernel_size: [usize; 2],
    stride: [usize; 2],
    padding: &PaddingConfig2d,
    dilation: [usize; 2],
    ceil_mode: bool,
) -> BunsenResult<[usize; 2]> {
    let mut out = [0; 2];
    for d in 0..2 {
        let pads = match padding {
            PaddingConfig2d::Valid => [0, 0],
            // `Explicit` is `(top, left, bottom, right)`.
            PaddingConfig2d::Explicit(top, left, bottom, right) => {
                [[*top, *bottom], [*left, *right]][d]
            }
            // A zero stride has no SAME padding; the axis' size refuses it.
            PaddingConfig2d::Same if stride[d] == 0 => [0, 0],
            PaddingConfig2d::Same => {
                let total = get_same_padding(input_resolution[d], kernel_size[d], stride[d], 1);
                [total / 2, total - total / 2]
            }
        };
        out[d] = try_pool1d_output_size(
            input_resolution[d],
            kernel_size[d],
            stride[d],
            pads,
            dilation[d],
            ceil_mode,
        )
        .context(format!("axis {d} of {input_resolution:?}"))?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errors::testing::ErrorMatcher;

    /// Floor mode is the conv length; ceil mode counts a last partial window
    /// unless it starts in the end padding.
    #[test]
    fn test_pool1d_output_size() {
        // 7 under a 3-window leaves 4 free: 2 whole strides, in either mode.
        assert_eq!(
            try_pool1d_output_size(7, 3, 2, [0, 0], 1, false).unwrap(),
            3
        );
        assert_eq!(try_pool1d_output_size(7, 3, 2, [0, 0], 1, true).unwrap(), 3);
        // 8 leaves 5 free: 3 windows, a 4th partial one in ceil mode.
        assert_eq!(
            try_pool1d_output_size(8, 3, 2, [0, 0], 1, false).unwrap(),
            3
        );
        assert_eq!(try_pool1d_output_size(8, 3, 2, [0, 0], 1, true).unwrap(), 4);
        // 6 padded [0, 2] leaves 5 free; the ceil window starts at 6, in the
        // end padding, and is dropped.
        assert_eq!(try_pool1d_output_size(6, 3, 2, [0, 2], 1, true).unwrap(), 3);
        // Dilation 2 spans 5 taps.
        assert_eq!(
            try_pool1d_output_size(7, 3, 1, [0, 0], 2, false).unwrap(),
            3
        );
    }

    /// A zero kernel, stride or dilation, or a window wider than the padded
    /// input, is refused.
    #[test]
    fn test_pool1d_refusals() {
        for (args, field) in [
            ((8, 0, 1, 1), "kernel_size"),
            ((8, 2, 0, 1), "stride"),
            ((8, 2, 1, 0), "dilation"),
            ((4, 5, 1, 1), "input_size"),
        ] {
            let (size, kernel, stride, dilation) = args;
            ErrorMatcher::constraint()
                .constraint_on("try_pool1d_output_size", field)
                .assert_err(&try_pool1d_output_size(
                    size,
                    kernel,
                    stride,
                    [0, 0],
                    dilation,
                    false,
                ));
        }
    }

    /// Each padding form, per axis: explicit sides by axis, and SAME padded
    /// for the undilated kernel, `ceil(size / stride)` outputs when undilated
    /// and fewer when dilated; a zero stride is refused, SAME too.
    #[test]
    fn test_pool_output_resolution() {
        let resolution = |padding: PaddingConfig2d, dilation| {
            try_pool_output_resolution([7, 8], [3, 2], [2, 2], &padding, dilation, false).unwrap()
        };
        assert_eq!(resolution(PaddingConfig2d::Valid, [1, 1]), [3, 4]);
        assert_eq!(
            resolution(PaddingConfig2d::Explicit(1, 0, 1, 0), [1, 1]),
            [4, 4]
        );
        assert_eq!(resolution(PaddingConfig2d::Same, [1, 1]), [4, 4]);
        // SAME pads for the undilated kernel, which the dilated window
        // outgrows.
        assert_eq!(resolution(PaddingConfig2d::Same, [2, 2]), [3, 3]);
        ErrorMatcher::constraint()
            .constraint_on("try_pool1d_output_size", "stride")
            .assert_err(&try_pool_output_resolution(
                [8, 8],
                [2, 2],
                [2, 0],
                &PaddingConfig2d::Same,
                [1, 1],
                false,
            ));
    }
}
