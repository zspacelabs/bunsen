//! `bunsen-tool detect`: the command group.

mod detect_fetch;
mod detect_list;
mod detect_run;

pub use detect_fetch::*;
pub use detect_list::*;
pub use detect_run::*;

mod command_group;

pub use command_group::*;
