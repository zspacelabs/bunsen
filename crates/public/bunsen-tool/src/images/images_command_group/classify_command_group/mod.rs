//! `bunsen-tool images classify`: the command group.

mod images_classify_fetch;
mod images_classify_list;
mod images_classify_run;

pub use images_classify_fetch::*;
pub use images_classify_list::*;
pub use images_classify_run::*;

mod command_group;

pub use command_group::*;
