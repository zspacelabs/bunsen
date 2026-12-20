//! Images on bunsen's image kits ([`bunsen::kits::images`]), as
//! `bunsen-tool images` runs them: one command per task.
//!
//! - [`ImagesCommandGroup`], the commands `images
//!   <classify|embed|detect|segment|depth|probe>`.
//!   - `images classify <run|list|fetch>`: image files to their top classes,
//!     and the checkpoints ([`ImagesClassifyCommandGroup`]).
//!   - `images embed <run|list|fetch>`: image files to their pooled features,
//!     as safetensors, and the checkpoints ([`ImagesEmbedCommandGroup`]).
//!   - `images detect <run|list|fetch>`: image files to the objects in them,
//!     and the checkpoints ([`ImagesDetectCommandGroup`]).
//!   - `images segment <run|list|fetch>`: image files to a class per pixel, and
//!     the checkpoints ([`ImagesSegmentCommandGroup`]).
//!   - `images depth <run|list|fetch>`: image files to a depth per pixel, and
//!     the checkpoints ([`ImagesDepthCommandGroup`]).
//! - [`ImageTask`]: the tasks with checkpoints, each over its kits' table in
//!   bunsen, and its run's default; each command's
//!   [`ModelTask`](crate::support::ModelTask) over it ([`ImagesTaskKind`]:
//!   [`ImagesClassifyTask`] and the others), whose families are its kits, so
//!   `--family` scopes `list`, `fetch` and `run` to a kit.
//! - [`load_image_model`]: a checkpoint by name, as an
//!   [`ImageClassifier`](bunsen::kits::images::classification::driver::ImageClassifier)
//!   and its card, whatever its kit; `classify` and `embed` load through it.
//! - [`load_dense_model`]: a detector, segmenter or depth estimator by name, as
//!   an [`ImageDensePredictor`](bunsen::kits::images::support::dense::ImageDensePredictor)
//!   and its card, whatever its kit.
//! - [`ImagesProbeCommand`]: `images probe`, a catalog extension for a timm Hub
//!   repo's image classifier, its build of the template class its
//!   `config.json`'s architecture names.
//! - [`output`]: the run commands' shared flags
//!   ([`ImagesModelArgs`](output::ImagesModelArgs),
//!   [`ImagesRunArgs`](output::ImagesRunArgs)) and the files they write.
//! - [`DepthOutput`] and [`DepthSummary`]: the depth map files the depth runs
//!   write (`images depth run`, `video depth run`), and a map's summary.

mod dense_model;
mod depth_output;
mod image_model;
mod image_task;
mod images_command_group;
mod images_probe;
pub mod output;

pub use dense_model::*;
pub use depth_output::*;
pub use image_model::*;
pub use image_task::*;
pub use images_command_group::*;
pub use images_probe::*;
