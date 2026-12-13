//! What the command trees share: the model choice (bunsen's [`ModelMenu`] and
//! `bunsen-app`'s [`ChooseArgs`], re-exported here, with the build a command
//! logs, [`log_build`]), a task over its kits' tables and its `list` and
//! `fetch` commands ([`ModelTask`], [`ModelListCommand`],
//! [`ModelFetchCommand`]), the fetch and list commands' flags, a row's presets
//! and a checkpoint's row as the listings print them ([`print_model_row`]),
//! the `--format` choice ([`Format`], `bunsen-app`'s) and an ordered document
//! for it to render ([`Value`]), "did you
//! mean?" on a failed lookup ([`did_you_mean`]), and a command's text from an
//! argument, a file or stdin ([`text_or_stdin`], [`file_or_stdin`]), every
//! area's `probe` flags and run ([`ProbeArgs`]); with
//! `live`, the host's audio devices (`find_audio_device`, `list_audio_devices`)
//! and the microphone, captured at a rate asked for (`Capture`), resampled when
//! the device's differs (bunsen's `ops::signal::resample::StreamingResampler`).

#[cfg(feature = "live")]
mod audio_devices;
mod build_log;
#[cfg(feature = "live")]
mod capture;
pub mod did_you_mean;
mod fetch_args;
mod input;
mod list_args;
mod model_row;
mod model_task;
mod presets;
mod probe_args;
pub mod testing;
mod value;

#[cfg(feature = "live")]
pub use audio_devices::*;
pub use build_log::*;
pub use bunsen::data::catalog::{
    process::process_catalog,
    select::menu::*,
};
pub use bunsen_app::{
    choose::*,
    format::Format,
};
#[cfg(feature = "live")]
pub use capture::*;
pub use fetch_args::*;
pub use input::*;
pub use list_args::*;
pub use model_row::*;
pub use model_task::*;
pub use presets::*;
pub use probe_args::*;
pub use value::*;

#[cfg(test)]
mod tests;
