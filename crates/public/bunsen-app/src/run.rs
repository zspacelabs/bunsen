//! The flags every model run takes, and the run they open: logging, the
//! weights cache, the device, and the load floor.

use bunsen::{
    burner::device::DeviceSession,
    data::{
        formats::LoadPolicy,
        resources::ResourceCache,
    },
    errors::BunsenResult,
};

use crate::{
    cache::WeightsCacheArgs,
    device::BackendArgs,
    logging::{
        LogArgs,
        LogPolicy,
    },
    precision::MinPrecisionArgs,
};

/// A model run's flags, for `#[command(flatten)]`: logging, the weights
/// cache, the device, and the load floor.
#[derive(clap::Args, Debug)]
pub struct ModelRunArgs {
    /// The log levels.
    #[command(flatten)]
    pub logging: LogArgs,

    /// The weights cache.
    #[command(flatten)]
    pub cache: WeightsCacheArgs,

    /// The device. A checkpoint loads at the precision it ships in where the
    /// device accelerates it, else in f32: bf16 on cuda and metal, f32 on
    /// vulkan, wgpu and the CPU ([`LoadPolicy::performance`]);
    /// `--min-precision` puts a floor under that.
    #[command(flatten)]
    pub device: BackendArgs,

    /// The narrowest float the checkpoint's weights are placed in.
    #[command(flatten)]
    pub precision: MinPrecisionArgs,
}

/// What a model run loads with: the cache, the device, and the load policy.
pub struct ModelRun {
    /// The weights cache.
    pub cache: ResourceCache,

    /// The device, held for as long as the run uses it.
    pub device: DeviceSession,

    /// The load policy `--min-precision` asks for.
    pub policy: LoadPolicy,
}

impl ModelRunArgs {
    /// Starts logging under `log`: a run's first step, before it answers
    /// anything early.
    ///
    /// # Errors
    /// As [`LogArgs::try_init`].
    pub fn try_init_logging(
        &self,
        log: LogPolicy,
    ) -> BunsenResult<()> {
        self.logging.try_init(log)
    }

    /// The load policy `--min-precision` asks for
    /// ([`MinPrecisionArgs::load_policy`]).
    pub fn load_policy(&self) -> LoadPolicy {
        self.precision.load_policy()
    }

    /// Opens the cache and the device, once logging is up.
    ///
    /// # Errors
    /// As [`WeightsCacheArgs::try_init`] and [`BackendArgs::open`].
    pub fn open(&self) -> BunsenResult<ModelRun> {
        Ok(ModelRun {
            cache: self.cache.try_init()?,
            device: self.device.open()?,
            policy: self.load_policy(),
        })
    }

    /// [`try_init_logging`](Self::try_init_logging), then [`open`](Self::open): a
    /// run that answers nothing early.
    ///
    /// # Errors
    /// As both.
    pub fn start(
        &self,
        log: LogPolicy,
    ) -> BunsenResult<ModelRun> {
        self.try_init_logging(log)?;
        self.open()
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::FloatDType;
    use clap::Parser;

    use super::*;
    use crate::device::DeviceChoice;

    #[derive(Parser, Debug)]
    struct Cli {
        #[command(flatten)]
        run: ModelRunArgs,
    }

    /// The four groups' flags parse into one; the load policy is the floor's.
    #[test]
    fn test_flags_parse_into_one_group() {
        let cli = Cli::try_parse_from(["run", "-q", "--device", "flex", "--min-precision", "f64"])
            .unwrap();
        assert!(cli.run.logging.quiet);
        assert_eq!(cli.run.device.device, DeviceChoice::Flex);
        assert_eq!(
            cli.run.load_policy(),
            LoadPolicy::min_precision(FloatDType::F64)
        );

        let cli = Cli::try_parse_from(["run"]).unwrap();
        assert_eq!(cli.run.load_policy(), LoadPolicy::performance());
    }
}
