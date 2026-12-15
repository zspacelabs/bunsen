//! The host's audio devices, for capture and playback.

use bunsen::errors::{
    BunsenBlame,
    BunsenError,
    BunsenErrorCategory,
    BunsenResult,
    ForeignResultExt,
    LookupError,
};
use cpal::{
    Device,
    Host,
    SampleFormat,
    SupportedStreamConfig,
    traits::{
        DeviceTrait,
        HostTrait,
    },
};

use crate::support::Value;

/// Which way a device carries audio.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioDirection {
    /// Capture: a microphone.
    Input,

    /// Playback: a speaker.
    Output,
}

impl AudioDirection {
    /// `input` or `output`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Input => "input",
            Self::Output => "output",
        }
    }

    /// The flag that names a device of this direction.
    fn device_flag(self) -> &'static str {
        match self {
            Self::Input => "--input-device",
            Self::Output => "--output-device",
        }
    }

    fn default_device(
        self,
        host: &Host,
    ) -> Option<Device> {
        match self {
            Self::Input => host.default_input_device(),
            Self::Output => host.default_output_device(),
        }
    }

    fn devices(
        self,
        host: &Host,
    ) -> BunsenResult<Vec<Device>> {
        let listed = match self {
            Self::Input => host.input_devices().map(Iterator::collect),
            Self::Output => host.output_devices().map(Iterator::collect),
        };
        listed.or_category_with(BunsenErrorCategory::Sys, || {
            format!("could not list the {} devices", self.name())
        })
    }

    /// The device's default configuration in this direction.
    ///
    /// # Errors
    /// [`Sys`](bunsen::errors::BunsenErrorCategory::Sys) when the device cannot
    /// say.
    pub fn default_config(
        self,
        device: &Device,
    ) -> BunsenResult<SupportedStreamConfig> {
        let config = match self {
            Self::Input => device.default_input_config(),
            Self::Output => device.default_output_config(),
        };
        config.or_category_with(BunsenErrorCategory::Sys, || {
            format!(
                "could not read the device's default {} configuration",
                self.name()
            )
        })
    }
}

/// The device of `direction` `want` names, by a case-insensitive substring
/// of its id or name; the host's default without one.
///
/// # Errors
/// [`Constraint`](bunsen::errors::BunsenErrorCategory::Constraint)/[`User`](bunsen::errors::BunsenBlame::User)
/// when there is no default;
/// [`Absent`](bunsen::errors::BunsenErrorCategory::Absent), with a
/// [`LookupError`] listing the devices' ids, when nothing matches; as the host
/// listing its devices.
pub fn find_audio_device(
    host: &Host,
    direction: AudioDirection,
    want: Option<&str>,
) -> BunsenResult<Device> {
    match want {
        None => direction.default_device(host).ok_or_else(|| {
            BunsenError::constraint(format!(
                "no default {} device; name one with {}",
                direction.name(),
                direction.device_flag()
            ))
            .with_blame(BunsenBlame::User)
        }),
        Some(want) => {
            let needle = want.to_lowercase();
            let devices = direction.devices(host)?;
            let ids: Vec<String> = devices.iter().map(audio_device_id).collect();
            devices
                .into_iter()
                .find(|device| {
                    audio_device_id(device).to_lowercase().contains(&needle)
                        || audio_device_name(device).to_lowercase().contains(&needle)
                })
                .ok_or_else(|| {
                    BunsenError::absent(
                        LookupError::missing(format!("{} device", direction.name()), want)
                            .with_candidates(ids),
                    )
                })
        }
    }
}

/// The host's devices of `direction`: its default's id (`none` without
/// one), and each device that opens, its id, name and default configuration
/// (`2 ch, 48000 Hz, f32`). One that does not open (ALSA lists plugins with
/// no device behind them) is logged at debug.
///
/// # Errors
/// As the host listing its devices.
pub fn audio_devices(
    host: &Host,
    direction: AudioDirection,
) -> BunsenResult<Value> {
    let default = direction
        .default_device(host)
        .map_or_else(|| "none".to_string(), |device| audio_device_id(&device));
    let mut devices = Vec::new();
    for device in direction.devices(host)? {
        let id = audio_device_id(&device);
        let name = audio_device_name(&device);
        match direction.default_config(&device) {
            Ok(config) => devices.push(Value::map([
                ("id", Value::str(id)),
                ("name", Value::str(name)),
                (
                    "config",
                    Value::str(format!(
                        "{} ch, {} Hz, {}",
                        config.channels(),
                        config.sample_rate(),
                        config.sample_format(),
                    )),
                ),
            ])),
            Err(err) => log::debug!("{id} ({name}): {err}"),
        }
    }
    Ok(Value::map([
        ("default", Value::str(default)),
        ("devices", Value::List(devices)),
    ]))
}

/// The device's human-readable name; `?` when the host cannot say.
pub fn audio_device_name(device: &Device) -> String {
    device
        .description()
        .map(|description| description.name().to_string())
        .unwrap_or_else(|_| "?".to_string())
}

/// The device's id within its host (ALSA's PCM name, for one); `?` when
/// the host cannot say.
pub fn audio_device_id(device: &Device) -> String {
    device
        .id()
        .map(|id| id.id().to_string())
        .unwrap_or_else(|_| "?".to_string())
}

/// Preference among the sample formats capture and playback convert;
/// `None` for one they do not.
pub fn sample_format_rank(format: SampleFormat) -> Option<u8> {
    Some(match format {
        SampleFormat::F32 => 0,
        SampleFormat::I16 => 1,
        SampleFormat::I32 => 2,
        SampleFormat::I24 => 3,
        SampleFormat::F64 => 4,
        SampleFormat::U16 => 5,
        SampleFormat::U32 => 6,
        SampleFormat::U24 => 7,
        SampleFormat::I8 => 8,
        SampleFormat::U8 => 9,
        SampleFormat::I64 => 10,
        SampleFormat::U64 => 11,
        _ => return None,
    })
}
