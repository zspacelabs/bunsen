use std::sync::Arc;

use bunsen::{
    data::{
        formats::LoadPolicy,
        resources::ResourceCache,
    },
    errors::BunsenResult,
    kits::speech::diarization::{
        SpeakerActivityModel,
        sortformer::{
            SortformerConstruct,
            pretrained::DEFAULT_SORTFORMER_MODEL,
        },
    },
};
use bunsen_app::run::{
    ModelRun,
    ModelRunArgs,
};
use burn::tensor::Device;

use super::load_diarizer;
use crate::{
    speech::{
        SpeechFormat,
        diarize::SpeechDiarizeTask,
    },
    support::{
        ChooseArgs,
        ModelTask,
    },
};

/// The diarizer: the model `--model` and the selection flags choose among
/// the diarizer's builds, and the presets that say how far behind the audio
/// it runs (`latency`: `--preset very-low`) and how its activity becomes
/// turns (`postprocess`: `--preset dihard3`); `diarize list` shows each
/// model's.
#[derive(clap::Args, Debug)]
pub struct DiarizerArgs {
    #[clap(flatten)]
    pub choose: ChooseArgs,
}

impl DiarizerArgs {
    /// Answers `--select-help` and `--model list`, before anything is read
    /// or loaded ([`ChooseArgs::answer_early_on`]); `true` when it did.
    ///
    /// # Errors
    /// As [`ChooseArgs::answer_early_on`] and the diarizer's menu.
    pub fn answer_early(
        &self,
        run: &ModelRunArgs,
    ) -> BunsenResult<bool> {
        self.choose.answer_early_on(
            || SpeechDiarizeTask::menu(None),
            &run.device,
            run.load_policy(),
            &[],
        )
    }

    /// Loads the model the flags choose, held to the device's fit, under its
    /// presets, logging its info card.
    ///
    /// # Errors
    /// As [`ChooseArgs::choose`] and [`load_diarizer`].
    pub fn load(
        &self,
        run: &ModelRun,
    ) -> BunsenResult<Arc<SortformerConstruct>> {
        let ModelRun {
            cache,
            device,
            policy,
        } = run;
        let spec = self
            .choose
            .choose(
                SpeechDiarizeTask::menu(None)?,
                &[],
                self.choose.fit(device, *policy),
            )?
            .spec;
        load_diarizer(&spec, cache, device, *policy)
    }
}

/// A speech recognizer's diarizer: `--diarize` on every family's
/// `transcribe` and `live`.
#[derive(clap::Args, Debug)]
pub struct SpeakerArgs {
    /// Label each word or segment with its speaker, through a diarizer.
    ///
    /// `--diarize` alone for `nvidia/nemotron-3-diarization`, `--diarize=EXPR`
    /// for another, or its presets
    /// (`--diarize='nvidia/nemotron-3-diarization[very-low]'`; `diarize list`
    /// shows them).
    #[arg(
        long,
        value_name = "EXPR",
        num_args = 0..=1,
        require_equals = true,
        default_missing_value = DEFAULT_SORTFORMER_MODEL
    )]
    pub diarize: Option<String>,
}

impl SpeakerArgs {
    /// The diarizer `--diarize` names, loaded through `cache`; `None`
    /// without the flag. The recognizers see only the trait object.
    ///
    /// # Errors
    /// As [`load_diarizer`].
    pub fn diarizer(
        &self,
        cache: &ResourceCache,
        device: &Device,
        policy: LoadPolicy,
    ) -> BunsenResult<Option<Arc<dyn SpeakerActivityModel>>> {
        let Some(model) = &self.diarize else {
            return Ok(None);
        };
        let construct = load_diarizer(model, cache, device, policy)?;
        Ok(Some(Arc::new(construct.diarizer(construct.streaming()?)?)))
    }
}

/// How turns are printed.
#[derive(clap::Args, Debug)]
pub struct DiarizeOutputArgs {
    /// The form the turns are printed in.
    ///
    /// `text` is a line per turn, `{start} {end} speaker_{k}` (seconds);
    /// `json` an object per file for `run` (its turns and each speaker's
    /// total), one per turn for `live`; `rttm` a `SPEAKER` line per turn, the
    /// file's stem as its recording id.
    #[arg(long, value_enum, default_value_t = SpeechFormat::Text)]
    pub format: SpeechFormat,
}
