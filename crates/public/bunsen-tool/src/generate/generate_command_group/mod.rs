//! `bunsen-tool language generate`: the command group.

mod generate_fetch;
mod generate_list;
mod generate_run;

pub use generate_fetch::*;
pub use generate_list::*;
pub use generate_run::*;

mod command_group;

pub use command_group::*;
