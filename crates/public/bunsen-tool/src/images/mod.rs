//! Images on bunsen's image kits ([`bunsen::kits::images`]), as
//! `bunsen-tool images` runs them: one command per task.
//!
//! - [`ImagesCommandGroup`]: `images <classify|embed|detect|segment|depth>`.
//!   - `images classify <run|list|fetch>`: image files to their top classes,
//!     and the checkpoints ([`ImagesClassifyCommandGroup`]).
//!   - `images embed run`: image files to their pooled features, as safetensors
//!     ([`ImagesEmbedCommandGroup`]).
//!   - `images detect <run|list|fetch>`: image files to the objects in them,
//!     and the checkpoints ([`ImagesDetectCommandGroup`]).
//!   - `images segment <run|list|fetch>`: image files to a class per pixel, and
//!     the checkpoints ([`ImagesSegmentCommandGroup`]).
//!   - `images depth <run|list|fetch>`: image files to a depth per pixel, and
//!     the checkpoints ([`ImagesDepthCommandGroup`]).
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
//! - [`load_depth_estimator`]: a depth estimator by name, as an
//!   [`ImageDensePredictor`](bunsen::kits::images::support::dense::ImageDensePredictor)
//!   and its card. [`fetch_depth_estimator`] fetches one's files.
//! - [`output`]: the run commands' shared flags
//!   ([`ImagesRunArgs`](output::ImagesRunArgs)) and the files they write.

mod depth_estimator;
mod detector;
mod image_model;
mod images_command_group;
pub mod output;
mod segmenter;

pub use depth_estimator::*;
pub use detector::*;
pub use image_model::*;
pub use images_command_group::*;
pub use segmenter::*;
