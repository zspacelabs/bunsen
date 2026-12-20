//! Test helpers for a command's model choice: its [`ChooseArgs`] from its
//! flags.

use clap::Parser;

use crate::choose::ChooseArgs;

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
