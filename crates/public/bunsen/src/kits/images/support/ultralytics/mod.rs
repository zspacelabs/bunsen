//! # `ultralytics`: the Ultralytics format, for the YOLO kits
//!
//! The image kits' shared tier for the checkpoints Ultralytics releases,
//! below each kit's own `interop::ultralytics`:
//!
//! - [`interop`]: a release file's container (a pickle whose `model` is the
//!   pickled module, its tensors in float16), and the names its layer table
//!   gives each tensor (`model.{layer}.…`, a conv block's `conv` and `bn`).
//! - The pretrained pathway the YOLO kits share (feature `store`):
//!   `UltralyticsYoloContract`, what each kit states of its release files (its
//!   rekey, the checks on its tensors), and the generics over it:
//!   `load_ultralytics` (the one load path) and `load_ultralytics_tensors` (in
//!   [`interop`], re-exported here), `ultralytics_providers`, and the card's
//!   labels from a release file (`ImageModelCard::try_with_ultralytics_names`);
//!   with `testing`, the row audit (`testing`).
//!
//! The models these files load are built from the YOLO structure, in
//! [`yolo`](super::yolo).
//!
//! The checkpoints are AGPL-3.0, as the rows that name them say; bunsen
//! reads them where a user downloads them, and ships none.

pub mod interop;
#[cfg(feature = "store")]
mod pretrained;
#[cfg(all(feature = "store", any(test, feature = "testing")))]
pub mod testing;

#[cfg(feature = "store")]
pub use interop::{
    load_ultralytics,
    load_ultralytics_tensors,
};
#[cfg(feature = "store")]
pub use pretrained::*;
