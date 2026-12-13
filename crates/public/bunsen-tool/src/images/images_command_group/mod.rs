//! `bunsen-tool images`: the command group.

mod classify_command_group;
mod depth_command_group;
mod detect_command_group;
mod embed_command_group;
mod segment_command_group;

pub use classify_command_group::*;
pub use depth_command_group::*;
pub use detect_command_group::*;
pub use embed_command_group::*;
pub use segment_command_group::*;

mod command_group;

pub use command_group::*;
