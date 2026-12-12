//! Typed questions about a context, answered with calibrated probabilities by
//! a Laya decision model ([`bunsen::kits::language::decision::laya`]), as
//! `bunsen-tool language decide` runs them.
//!
//! - [`DecideCommandGroup`]: the `language decide` command tree, `language
//!   decide <run|list|fetch>`.
//! - [`choose_decide_model`]: the checkpoint `--model` and the selection flags
//!   choose among Laya's builds ([`decide_menu`]).

mod decide_command_group;
mod decide_select;

pub use decide_command_group::*;
pub use decide_select::*;
