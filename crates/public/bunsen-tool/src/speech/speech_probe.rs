//! `speech probe`.

use std::collections::BTreeSet;

use bunsen::{
    data::{
        builds::KitFactory,
        catalog::{
            CatalogRef,
            document::OrderedNode,
            process_stack,
        },
    },
    errors::{
        BunsenBlame,
        BunsenError,
        BunsenResult,
    },
    kits::{
        speech::{
            asr::{
                pretrained::asr_kit_factories,
                whisper::{
                    interop::WhisperScanDefaults,
                    pretrained::{
                        CHECKPOINT,
                        WhisperReader,
                    },
                },
            },
            diarization::pretrained::diarizer_kit_factories,
            tts::pretrained::tts_kit_factories,
        },
        support::pretrained::catalog_build::HubProbe,
    },
};

use crate::support::{
    ProbeArgs,
    ProbeTarget,
};

/// Writes a catalog extension for a Hub repo's speech model, to load with
/// `--catalog-ext-path`.
///
/// `--family` names the kit, and so the contract: a speech repo's files
/// don't say which kit reads them. A contract with variants (Qwen3-ASR's,
/// Voxtral's) takes its `probed` one when the repo has a `config.json`, and
/// its `stated` one otherwise, whose geometry is read from the checkpoint
/// where the kit can (Whisper's `.pt`, fetched into the weights cache), or
/// given with `--arg geometry=@FILE`. The build is named, pinned, bound and
/// probed as `language probe` writes one, and checked over the catalog
/// before it is written.
#[derive(clap::Args, Debug)]
pub struct SpeechProbeCommand {
    /// The kit the repo is a model of.
    ///
    /// `parakeet`, `qwen3-asr`, `voxtral`, `whisper`, `sortformer`, `zonos3`
    /// or `qwen3-tts`.
    #[arg(long)]
    pub family: String,

    #[clap(flatten)]
    pub args: ProbeArgs,
}

/// The speech kits' factories: transcription, diarization and speech.
fn speech_kits() -> BunsenResult<Vec<Box<dyn KitFactory>>> {
    let mut kits = asr_kit_factories()?;
    kits.extend(diarizer_kit_factories()?);
    kits.extend(tts_kit_factories()?);
    Ok(kits)
}

impl SpeechProbeCommand {
    pub fn run(&self) -> BunsenResult<()> {
        let family = self.family.replace('-', "_");
        self.args.run_scanning(
            "speech probe",
            |probe| {
                let kits = speech_kits()?;
                let kit = kits.iter().find(|k| k.kit() == family).ok_or_else(|| {
                    BunsenError::constraint(format!(
                        "no speech kit `{}`; the kits are {}",
                        self.family,
                        kits.iter()
                            .map(|k| k.kit().replace('_', "-"))
                            .collect::<Vec<_>>()
                            .join(", ")
                    ))
                    .with_blame(BunsenBlame::User)
                })?;
                let contracts: BTreeSet<String> = kit
                    .rows()?
                    .into_iter()
                    .filter_map(|(_, row)| row.contract.as_ref().and_then(|c| c.contract_path()))
                    .collect();
                let stack = process_stack()?;
                let declared =
                    |c: &str| CatalogRef::parse(c).is_ok_and(|r| stack.expect_contract(&r).is_ok());
                contract_of(&contracts, probe.has("config.json"), declared)
                    .map(ProbeTarget::from)
                    .ok_or_else(|| {
                        BunsenError::unsupported(format!(
                            "the kit `{}` has no catalog contract to probe for",
                            self.family
                        ))
                    })
            },
            |probe, layer, contract| self.scan(probe, layer, contract),
        )
    }

    /// The arguments the kit reads from the repo's checkpoint: Whisper's
    /// geometry, from its `.pt`, fetched into the weights cache.
    fn scan(
        &self,
        probe: &HubProbe<'_>,
        layer: &OrderedNode,
        contract: &str,
    ) -> BunsenResult<Vec<(String, serde_json::Value)>> {
        if contract != "whisper-asr" {
            return Ok(Vec::new());
        }
        let cache = self.args.cache.init()?;
        let loaded = cache.load(&probe.slot_set(layer, CHECKPOINT)?)?;
        let geometry = WhisperReader::default()
            .config(&loaded, &WhisperScanDefaults::new())?
            .geometry();
        let value = serde_json::to_value(geometry)
            .map_err(|e| BunsenError::malformed(format!("the scanned geometry: {e}")))?;
        log::info!("whisper geometry, from the checkpoint: {value}");
        Ok(vec![("geometry".to_string(), value)])
    }
}

/// The contract a kit's `contracts` (its rows', by path) make the repo's.
/// When they are variants of one parent, the parent's `probed` variant if
/// the repo has a `config.json` and the catalog `declared` it, else its
/// `stated` one; otherwise the kit's one contract.
fn contract_of(
    contracts: &BTreeSet<String>,
    has_config: bool,
    declared: impl Fn(&str) -> bool,
) -> Option<String> {
    let parents: BTreeSet<&str> = contracts
        .iter()
        .filter_map(|c| c.split_once('/').map(|(p, _)| p))
        .collect();
    if let [parent] = parents.into_iter().collect::<Vec<_>>()[..] {
        let probed = format!("{parent}/probed");
        let stated = format!("{parent}/stated");
        return if has_config && declared(&probed) {
            Some(probed)
        } else {
            declared(&stated).then_some(stated)
        };
    }
    match contracts.len() {
        1 => contracts.first().cloned(),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A kit of one contract probes for it; of a parent's variants, for
    /// `probed` with a `config.json` (when the catalog has it), else for
    /// `stated`, whatever variants the kit's rows are of.
    #[test]
    fn test_contract_of() {
        let set = |c: &[&str]| c.iter().map(|s| s.to_string()).collect::<BTreeSet<_>>();
        let all = |_: &str| true;
        assert_eq!(
            contract_of(&set(&["whisper-asr"]), false, all).as_deref(),
            Some("whisper-asr")
        );
        let variants = set(&["qwen3-asr/probed", "qwen3-asr/stated"]);
        assert_eq!(
            contract_of(&variants, true, all).as_deref(),
            Some("qwen3-asr/probed")
        );
        assert_eq!(
            contract_of(&variants, false, all).as_deref(),
            Some("qwen3-asr/stated")
        );
        // Voxtral's rows are all `stated`, and its catalog has `probed`.
        let voxtral = set(&["voxtral-asr/stated"]);
        assert_eq!(
            contract_of(&voxtral, true, all).as_deref(),
            Some("voxtral-asr/probed")
        );
        let only_stated = |c: &str| c.ends_with("/stated");
        assert_eq!(
            contract_of(&voxtral, true, only_stated).as_deref(),
            Some("voxtral-asr/stated")
        );
        assert_eq!(contract_of(&set(&["a", "b"]), true, all), None);
    }
}
