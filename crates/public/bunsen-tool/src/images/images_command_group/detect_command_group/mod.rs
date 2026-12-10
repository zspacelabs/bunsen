//! `bunsen-tool images detect`: the command group.

mod images_detect_fetch;
mod images_detect_list;
mod images_detect_run;

pub use images_detect_fetch::*;
pub use images_detect_list::*;
pub use images_detect_run::*;

mod command_group;

pub use command_group::*;
