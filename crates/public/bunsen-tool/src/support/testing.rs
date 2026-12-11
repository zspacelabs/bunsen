//! Test helpers for the commands' model choice: a command's
//! [`ChooseArgs`](crate::support::ChooseArgs) from its flags, and the card the
//! fit tests hold choices to.

pub use bunsen_app::choose::testing::choose_args;

use crate::support::ModelFit;

/// A 24 GB card that loads a half-precision checkpoint widened to f32, as
/// wgpu does.
pub fn card_24gb() -> ModelFit {
    ModelFit {
        device_bytes: 24_000_000_000,
        widens_half: true,
    }
}
