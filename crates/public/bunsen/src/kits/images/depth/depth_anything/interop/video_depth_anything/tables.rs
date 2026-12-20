//! The checkpoint's position tables, against bunsen's.

use alloc::{
    format,
    vec::Vec,
};

use burn::store::{
    bridge,
    burn_pack::Tensor as PackTensor,
};

use super::video_depth_anything_motion_modules;
use crate::{
    blocks::images::attention::FrameSelfAttentionMeta,
    errors::{
        BunsenError,
        BunsenErrorCategory,
        BunsenResult,
        ForeignResultExt,
    },
    kits::images::depth::depth_anything::DepthAnythingContractConfig,
    ops::embedding::interleaved_sinusoid_data,
};

/// How far a checkpoint's position table may sit from bunsen's: upstream
/// computes its table in float32, which leaves the eight tables of
/// `Video-Depth-Anything-Small` at most `1.6e-6` from the float64 one; a
/// table of another layout or timescale is off by order one.
pub const VIDEO_DEPTH_ANYTHING_TABLE_TOLERANCE: f64 = 1e-5;

/// Checks each motion module's position table in a Video Depth Anything
/// checkpoint (`head.motion_modules.{m}.temporal_transformer.
/// transformer_blocks.{l}.attention_blocks.{a}.pos_encoder.pe`, `[1, frames,
/// channels]`) against the table bunsen computes for its frame attention
/// ([`FrameSelfAttentionMeta::position_table`]), to within
/// [`VIDEO_DEPTH_ANYTHING_TABLE_TOLERANCE`]: the buffer the load then drops
/// is the table the model computes. A table of no motion module of
/// `config`'s model is left to the load to report.
///
/// # Returns
///
/// The tables checked.
///
/// # Errors
///
/// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed) for a
/// table of another shape than `[1, frames, channels]` (a checkpoint of
/// another window than the policy's `frames`), one that does not read, or
/// one further from bunsen's than the tolerance; as
/// [`video_depth_anything_motion_modules`].
pub fn check_video_depth_anything_tables(
    config: &DepthAnythingContractConfig,
    tensors: &[PackTensor],
) -> BunsenResult<usize> {
    let modules = video_depth_anything_motion_modules(config)?;
    let Some(temporal) = &config.temporal else {
        unreachable!("the motion modules are a temporal policy's")
    };
    let mut checked = 0;
    for tensor in tensors {
        let Some(m) = tensor
            .name
            .strip_prefix("head.motion_modules.")
            .filter(|rest| rest.ends_with(".pos_encoder.pe"))
            .and_then(|rest| rest.split('.').next())
            .and_then(|m| m.parse::<usize>().ok())
        else {
            continue;
        };
        let Some(module) = modules.get(m) else {
            continue;
        };
        let attention = temporal.frame_attention(module.channels);
        let (frames, channels) = (attention.frames(), attention.channels());
        if tensor.shape.as_slice() != [1, frames, channels] {
            return Err(BunsenError::malformed(format!(
                "{}: shape {:?}, where the policy's frame attention computes [1, {frames}, \
                 {channels}]",
                tensor.name, tensor.shape
            )));
        }
        let cannot_read = || format!("cannot read {}", tensor.name);
        let stored: Vec<f64> = bridge::to_data(tensor)
            .or_category_with(BunsenErrorCategory::Malformed, cannot_read)?
            .convert::<f64>()
            .try_to_vec::<f64>()
            .or_category_with(BunsenErrorCategory::Malformed, cannot_read)?;
        let computed: Vec<f64> =
            interleaved_sinusoid_data(frames, channels, attention.position_max_timescale())
                .try_to_vec::<f64>()
                .expect("an f64 table");
        // A NaN anywhere is the gap: it is no table.
        let gap = stored
            .iter()
            .zip(&computed)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, |worst: f64, d| {
                if worst.is_nan() || d.is_nan() {
                    f64::NAN
                } else {
                    worst.max(d)
                }
            });
        if gap.is_nan() || gap > VIDEO_DEPTH_ANYTHING_TABLE_TOLERANCE {
            return Err(BunsenError::malformed(format!(
                "{}: {gap:e} from the frame attention's position table, beyond \
                 {VIDEO_DEPTH_ANYTHING_TABLE_TOLERANCE:e}",
                tensor.name
            )));
        }
        checked += 1;
    }
    Ok(checked)
}
