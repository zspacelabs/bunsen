//! # The image crates' photo fixtures
//!
//! What the image validation crates share of their fixtures (feature
//! `photos`): the dense crates (detection, segmentation, depth), each over
//! the workspace's committed photos (and the depth crate's video checks over
//! its committed clip), and timm, over `ImageNet`'s.
//!
//! - [`SafetensorsFixture`]: a safetensors file read whole, a committed fixture
//!   or the reference's cached inputs: its tensors by name, its `__metadata__`
//!   entries by key, and a [`ReferenceInput`] by name.
//! - [`PHOTOS`], the photos every dense fixture covers, and [`PhotoHeader`],
//!   what a fixture states of each one ([`read_photo_headers`]).
//! - [`PhotoFixtureLayout`]: where a crate's fixtures are committed
//!   ([`fixture_path`](PhotoFixtureLayout::fixture_path)), where the
//!   reference's preprocessed inputs are kept
//!   ([`inputs_path`](PhotoFixtureLayout::inputs_path)), the inputs read and
//!   checked against a fixture's headers
//!   ([`read_photo_inputs`](PhotoFixtureLayout::read_photo_inputs),
//!   [`photo_inputs`](PhotoFixtureLayout::photo_inputs)), and the plan its
//!   generator reads
//!   ([`fixture_plan_main`](PhotoFixtureLayout::fixture_plan_main); a plan
//!   binary of its own lists the photos by [`plan_photos`]).
//! - [`input_key`]: the key of an eval transform's inputs.
//! - [`preprocess_gap`]: bunsen's own preprocessing of a photo against the
//!   reference's input, and [`PreprocessBounds`], how far it may be.
//! - [`compare`]: a check's values against the reference's under a
//!   [`NamedTolerance`](bunsen::support::testing::NamedTolerance), as a
//!   [`Comparison`].
//! - [`CLIP`], the committed clip a video fixture covers; where its frames are
//!   extracted ([`frames_dir`](PhotoFixtureLayout::frames_dir)), how a plan
//!   lists it ([`plan_clip`]), and [`CheckedFrames`], a frame source held to a
//!   fixture's frames as a driver reads it.

mod clips;
mod comparison;
mod header;
mod layout;
mod preprocess;
mod safetensors_fixture;

pub use clips::*;
pub use comparison::*;
pub use header::*;
pub use layout::*;
pub use preprocess::*;
pub use safetensors_fixture::*;
