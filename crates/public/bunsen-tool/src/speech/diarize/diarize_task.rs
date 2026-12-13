//! [`SpeechDiarizeTask`]: what `speech diarize` chooses among.

use bunsen::{
    data::builds::KitFactory,
    errors::BunsenResult,
    kits::speech::diarization::{
        pretrained::diarizer_kit_factories,
        sortformer::pretrained::{
            DEFAULT_SORTFORMER_MODEL,
            SORTFORMER_KIT,
        },
    },
};
use bunsen_app::choose::ModelExample;

use crate::support::ModelTask;

/// `speech diarize`'s models: the diarizer's, Sortformer's.
#[derive(Debug)]
pub struct SpeechDiarizeTask;

impl ModelTask for SpeechDiarizeTask {
    type Family = ();

    const COMMAND: &'static str = "speech diarize";
    /// None, so `--model` alone chooses.
    const DEFAULTS: &'static str = "[]";
    const EXAMPLES: &'static [ModelExample] = &[
        ModelExample {
            model: "nemotron-3-diarization",
            what: "Nemotron's speaker diarizer",
        },
        ModelExample {
            model: "nemotron-3-diarization[offline]",
            what: "Nemotron's diarizer, its most accurate preset, for files",
        },
        ModelExample {
            model: "diar_streaming_sortformer_4spk-v2[low]",
            what: "Sortformer v2, at about a second's latency",
        },
    ];

    fn families() -> BunsenResult<Vec<()>> {
        Ok(vec![()])
    }

    fn family_name((): ()) -> &'static str {
        SORTFORMER_KIT
    }

    fn kits((): ()) -> BunsenResult<Vec<Box<dyn KitFactory>>> {
        Ok(diarizer_kit_factories()?
            .into_iter()
            .filter(|kit| kit.kit() == SORTFORMER_KIT)
            .collect())
    }

    fn default_model(_: Option<()>) -> BunsenResult<String> {
        Ok(DEFAULT_SORTFORMER_MODEL.to_string())
    }
}

#[cfg(test)]
mod tests {
    use bunsen_app::cache::WeightsCacheArgs;

    use super::*;

    /// Offline, over an empty cache, a name the diarizer does not have is a
    /// lookup error, and its default cannot be fetched; nothing is written.
    #[test]
    fn test_fetch_offline() {
        let dir = tempfile::tempdir().unwrap();
        let cache = WeightsCacheArgs {
            cache_dir: Some(dir.path().to_path_buf()),
            offline: true,
            converted_weights: bunsen_app::cache::ConvertedWeightsArg::Off,
        }
        .init()
        .unwrap();
        assert!(SpeechDiarizeTask::fetch(None, "no/such-model", None, &cache).is_err());
        assert!(
            SpeechDiarizeTask::fetch(None, DEFAULT_SORTFORMER_MODEL, None, &cache).is_err(),
            "the diarizer fetched offline"
        );
        assert!(cache.cached_files(&Default::default()).unwrap().is_empty());
    }
}
