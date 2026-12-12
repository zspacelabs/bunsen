//! `bunsen-tool images`: the command group.

mod classify_command_group;
mod depth_command_group;
mod detect_command_group;
mod embed_command_group;
mod images_model_fetch;
mod images_model_list;
mod segment_command_group;

pub use classify_command_group::*;
pub use depth_command_group::*;
pub use detect_command_group::*;
pub use embed_command_group::*;
pub use images_model_fetch::*;
pub use images_model_list::*;
pub use segment_command_group::*;

mod command_group;

pub use command_group::*;
