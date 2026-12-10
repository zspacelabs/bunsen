//! Images on bunsen's image kits ([`bunsen::kits::images`]), as
//! `bunsen-tool images` runs them: one command per task.
//!
//! - [`ImagesCommandGroup`]: `images <classify|embed|detect|segment>`.
//!   - `images classify <run|list|fetch>`: image files to their top classes,
//!     and the checkpoints ([`ImagesClassifyCommandGroup`]).
//!   - `images embed run`: image files to their pooled features, as safetensors
//!     ([`ImagesEmbedCommandGroup`]).
//!   - `images detect <run|list|fetch>`: image files to the objects in them,
//!     and the checkpoints ([`ImagesDetectCommandGroup`]).
//!   - `images segment <run|list|fetch>`: image files to a class per pixel, and
//!     the checkpoints ([`ImagesSegmentCommandGroup`]).
//! - [`load_image_model`]: a checkpoint by name, as an
//!   [`ImageClassifier`](bunsen::kits::images::classification::driver::ImageClassifier)
//!   and its card, whatever its kit; `classify` and `embed` load through it.
//!   [`fetch_image_model`] fetches one's files.
//! - [`load_detector`]: a detector by name, as an
//!   [`ImageDensePredictor`](bunsen::kits::images::support::dense::ImageDensePredictor)
//!   and its card. [`fetch_detector`] fetches one's files.
//! - [`load_segmenter`]: a semantic segmenter by name, as an
//!   [`ImageDensePredictor`](bunsen::kits::images::support::dense::ImageDensePredictor)
//!   and its card. [`fetch_segmenter`] fetches one's files.

mod detector;
mod image_model;
mod images_command_group;
mod segmenter;

pub use detector::*;
pub use image_model::*;
pub use images_command_group::*;
pub use segmenter::*;
