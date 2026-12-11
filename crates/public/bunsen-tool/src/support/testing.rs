//! Test helpers for the commands' model choice: a command's [`ChooseArgs`]
//! from its flags, and the card the fit tests hold choices to.

use clap::Parser;

use crate::support::{
    ChooseArgs,
    ModelFit,
};

/// The [`ChooseArgs`] `argv` (the flags alone, no program name) parse to,
/// as in a command that flattens them.
///
/// # Panics
/// If the flags do not parse.
pub fn choose_args(argv: &[&str]) -> ChooseArgs {
    #[derive(Parser, Debug)]
    struct Flags {
        #[command(flatten)]
        choose: ChooseArgs,
    }
    let argv = std::iter::once("flags").chain(argv.iter().copied());
    Flags::try_parse_from(argv).unwrap().choose
}

/// A 24 GB card that loads a half-precision checkpoint widened to f32, as
/// wgpu does.
pub fn card_24gb() -> ModelFit {
    ModelFit {
        device_bytes: 24_000_000_000,
        widens_half: true,
    }
}
