//! Object detection on bunsen's detection kits
//! ([`bunsen::kits::images::detection`]), as `bunsen-tool detect` runs it.
//!
//! - [`DetectCommandGroup`]: `detect <run|list|fetch>`: image files to the
//!   objects in them, and the checkpoints.
//! - [`load_detector`]: a checkpoint by name, as an
//!   [`ImageDensePredictor`](bunsen::kits::images::support::dense::ImageDensePredictor)
//!   and its card. [`fetch_detector`] fetches one's files.

mod detect_command_group;
mod detector;

pub use detect_command_group::*;
pub use detector::*;
