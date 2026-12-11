//! What the command trees share: the model menu a command chooses among
//! and `--model list` ([`ModelMenu`]), a lookup expression with presets or a
//! patch added, a row's presets and a checkpoint's row as the listings print
//! them ([`print_model_row`]), the `--format` choice
//! ([`Format`]), an ordered document for it to render ([`Value`]), "did you
//! mean?" on a failed lookup ([`did_you_mean`]), and a command's text from an
//! argument, a file or stdin ([`text_or_stdin`], [`file_or_stdin`]); with
//! `live`, the host's audio devices (`find_audio_device`, `list_audio_devices`)
//! and the microphone, captured at a rate asked for (`Capture`), resampled when
//! the device's differs (bunsen's `ops::signal::resample::StreamingResampler`).

#[cfg(feature = "live")]
mod audio_devices;
#[cfg(feature = "live")]
mod capture;
mod choose_args;
pub mod did_you_mean;
mod fetch_args;
mod input;
mod list_args;
mod model_fit;
mod model_menu;
mod model_row;
mod output_format;
mod presets;
pub mod testing;
mod value;

#[cfg(feature = "live")]
pub use audio_devices::*;
#[cfg(feature = "live")]
pub use capture::*;
pub use choose_args::*;
pub use fetch_args::*;
pub use input::*;
pub use list_args::*;
pub use model_fit::*;
pub use model_menu::*;
pub use model_row::*;
pub use output_format::*;
pub use presets::*;
pub use value::*;

#[cfg(test)]
mod tests;
