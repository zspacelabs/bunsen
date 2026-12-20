//! # The kits' build-catalog contracts
//!
//! Each kit with a pretrained index writes the contract its loader
//! implements, a signature of the resources and arguments it reads, in a
//! `contract.yml` beside the loader (`{KIT}_CONTRACT`). A fragment is a map
//! of `$contracts` entries: the kit's contract, its variants and its types
//! ([`catalog_format`](crate::data::catalog::catalog_format)).
//! Kits whose loaders read the same slots share an abstract contract, written
//! in the tier they share (`timm-classifier` in
//! [`timm::interop`](crate::kits::images::support::timm::interop),
//! `yolo-dense` in
//! [`ultralytics::interop`](crate::kits::images::support::ultralytics::interop)),
//! which each kit's contract extends with `$base`, keeping its own name.
//! The catalog builder gathers every fragment into the base catalog's
//! `$contracts` section, so the built catalog's contracts are the ones the
//! loaders are written against, and each kit's tests hold its fragment to the
//! resource keys and formats the kit reads.

use alloc::{
    string::String,
    vec::Vec,
};

use crate::{
    data::catalog::{
        document::OrderedNode,
        error::{
            CatalogErrorExt,
            CatalogRule,
            catalog_error,
        },
    },
    errors::BunsenResult,
};

/// One kit's contract fragment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KitCatalogContract {
    /// The kit, by its name (`{KIT}_KIT`).
    pub kit: &'static str,

    /// The fragment: `$contracts` entries, as YAML.
    pub yaml: &'static str,
}

/// The contract fragment of every compiled kit with a pretrained index, in
/// a fixed order.
pub fn kit_catalog_contracts() -> Vec<KitCatalogContract> {
    use crate::kits::{
        images::{
            classification::{
                beit::pretrained::{
                    BEIT_CONTRACT,
                    BEIT_KIT,
                },
                cait::pretrained::{
                    CAIT_CONTRACT,
                    CAIT_KIT,
                },
                deit::pretrained::{
                    DEIT_CONTRACT,
                    DEIT_KIT,
                },
                regnet::pretrained::{
                    REGNET_CONTRACT,
                    REGNET_KIT,
                },
                res2net::pretrained::{
                    RES2NET_CONTRACT,
                    RES2NET_KIT,
                },
                resnest::pretrained::{
                    RESNEST_CONTRACT,
                    RESNEST_KIT,
                },
                resnet::pretrained::{
                    RESNET_CONTRACT,
                    RESNET_KIT,
                },
                resnetv2::pretrained::{
                    RESNETV2_CONTRACT,
                    RESNETV2_KIT,
                },
                sknet::pretrained::{
                    SKNET_CONTRACT,
                    SKNET_KIT,
                },
                swin::{
                    v1::pretrained::{
                        SWIN_V1_CONTRACT,
                        SWIN_V1_KIT,
                    },
                    v2::pretrained::{
                        SWIN_V2_CONTRACT,
                        SWIN_V2_KIT,
                    },
                },
                vit::pretrained::{
                    VIT_CONTRACT,
                    VIT_KIT,
                },
                xcit::pretrained::{
                    XCIT_CONTRACT,
                    XCIT_KIT,
                },
                yolo::pretrained::{
                    YOLO_CLS_CONTRACT,
                    YOLO_CLS_KIT,
                },
            },
            depth::{
                depth_anything::pretrained::{
                    DEPTH_ANYTHING_CONTRACT,
                    DEPTH_ANYTHING_KIT,
                },
                yolo::pretrained::{
                    YOLO_DEPTH_CONTRACT,
                    YOLO_DEPTH_KIT,
                },
            },
            detection::yolo::pretrained::{
                YOLO_DET_CONTRACT,
                YOLO_DET_KIT,
            },
            segmentation::yolo::pretrained::{
                YOLO_SEM_CONTRACT,
                YOLO_SEM_KIT,
            },
            support::{
                timm::interop::{
                    TIMM_CLASSIFIER_CONTRACT,
                    TIMM_KIT,
                },
                ultralytics::interop::{
                    ULTRALYTICS_KIT,
                    YOLO_DENSE_CONTRACT,
                },
            },
        },
        language::{
            decision::laya::pretrained::{
                LAYA_CONTRACT,
                LAYA_KIT,
            },
            generation::{
                gemma::pretrained::{
                    GEMMA_CONTRACT,
                    GEMMA_KIT,
                },
                llama::pretrained::{
                    LLAMA_CONTRACT,
                    LLAMA_KIT,
                },
                mllama::pretrained::{
                    MLLAMA_CONTRACT,
                    MLLAMA_KIT,
                },
                nanochat::pretrained::{
                    NANOCHAT_CONTRACT,
                    NANOCHAT_KIT,
                },
                olmo::pretrained::{
                    OLMO_CONTRACT,
                    OLMO_KIT,
                },
                qwen3::pretrained::{
                    QWEN3_CONTRACT,
                    QWEN3_KIT,
                },
                qwen3_5::pretrained::{
                    QWEN3_5_CONTRACT,
                    QWEN3_5_KIT,
                },
            },
        },
    };

    let contract = |kit, yaml| KitCatalogContract { kit, yaml };
    #[allow(unused_mut)]
    let mut contracts = alloc::vec![
        contract(
            crate::data::resources::hub::HUB_KIT,
            crate::data::resources::hub::HF_MIRROR_CONTRACT,
        ),
        contract(
            crate::data::datasets::DATASETS_KIT,
            crate::data::datasets::PARQUET_SHARDS_CONTRACT,
        ),
        contract(
            crate::data::datasets::DATASETS_KIT,
            crate::data::datasets::WEBDATASET_SHARDS_CONTRACT,
        ),
        contract(LAYA_KIT, LAYA_CONTRACT),
        contract(TIMM_KIT, TIMM_CLASSIFIER_CONTRACT),
        contract(RESNET_KIT, RESNET_CONTRACT),
        contract(REGNET_KIT, REGNET_CONTRACT),
        contract(RESNETV2_KIT, RESNETV2_CONTRACT),
        contract(RES2NET_KIT, RES2NET_CONTRACT),
        contract(RESNEST_KIT, RESNEST_CONTRACT),
        contract(SKNET_KIT, SKNET_CONTRACT),
        contract(VIT_KIT, VIT_CONTRACT),
        contract(DEIT_KIT, DEIT_CONTRACT),
        contract(BEIT_KIT, BEIT_CONTRACT),
        contract(CAIT_KIT, CAIT_CONTRACT),
        contract(XCIT_KIT, XCIT_CONTRACT),
        contract(SWIN_V1_KIT, SWIN_V1_CONTRACT),
        contract(SWIN_V2_KIT, SWIN_V2_CONTRACT),
        contract(YOLO_CLS_KIT, YOLO_CLS_CONTRACT),
        contract(ULTRALYTICS_KIT, YOLO_DENSE_CONTRACT),
        contract(YOLO_DET_KIT, YOLO_DET_CONTRACT),
        contract(YOLO_SEM_KIT, YOLO_SEM_CONTRACT),
        contract(YOLO_DEPTH_KIT, YOLO_DEPTH_CONTRACT),
        contract(DEPTH_ANYTHING_KIT, DEPTH_ANYTHING_CONTRACT),
        contract(GEMMA_KIT, GEMMA_CONTRACT),
        contract(LLAMA_KIT, LLAMA_CONTRACT),
        contract(MLLAMA_KIT, MLLAMA_CONTRACT),
        contract(NANOCHAT_KIT, NANOCHAT_CONTRACT),
        contract(OLMO_KIT, OLMO_CONTRACT),
        contract(QWEN3_KIT, QWEN3_CONTRACT),
        contract(QWEN3_5_KIT, QWEN3_5_CONTRACT),
    ];
    #[cfg(feature = "speech")]
    {
        use crate::kits::speech::{
            asr::{
                parakeet::pretrained::{
                    PARAKEET_CONTRACT,
                    PARAKEET_KIT,
                },
                qwen3_asr::pretrained::{
                    QWEN3_ASR_CONTRACT,
                    QWEN3_ASR_KIT,
                },
                voxtral::pretrained::{
                    VOXTRAL_CONTRACT,
                    VOXTRAL_KIT,
                },
                whisper::pretrained::{
                    WHISPER_CONTRACT,
                    WHISPER_KIT,
                },
            },
            diarization::sortformer::pretrained::{
                SORTFORMER_CONTRACT,
                SORTFORMER_KIT,
            },
            tts::{
                qwen3_tts::pretrained::{
                    QWEN3_TTS_CONTRACT,
                    QWEN3_TTS_KIT,
                },
                zonos3::pretrained::{
                    ZONOS3_CONTRACT,
                    ZONOS3_KIT,
                },
            },
            vad::silero_vad::pretrained::{
                SILERO_CONTRACT,
                SILERO_KIT,
            },
        };
        contracts.extend([
            contract(PARAKEET_KIT, PARAKEET_CONTRACT),
            contract(QWEN3_ASR_KIT, QWEN3_ASR_CONTRACT),
            contract(VOXTRAL_KIT, VOXTRAL_CONTRACT),
            contract(WHISPER_KIT, WHISPER_CONTRACT),
            contract(SORTFORMER_KIT, SORTFORMER_CONTRACT),
            contract(SILERO_KIT, SILERO_CONTRACT),
            contract(QWEN3_TTS_KIT, QWEN3_TTS_CONTRACT),
            contract(ZONOS3_KIT, ZONOS3_CONTRACT),
        ]);
    }
    contracts
}

/// The `$contracts` section `contracts` make: their entries, in order.
///
/// # Errors
/// [`CatalogRule::Parse`] when a fragment isn't a YAML map, and
/// [`CatalogRule::Structure`] when two fragments declare one name.
pub fn contracts_section(contracts: &[KitCatalogContract]) -> BunsenResult<OrderedNode> {
    let mut entries: Vec<(String, OrderedNode)> = Vec::new();
    for contract in contracts {
        let at = alloc::format!("the {} kit's contract", contract.kit);
        let OrderedNode::Map(fragment) =
            OrderedNode::from_yaml(contract.yaml).map_err(|e| e.at(&at))?
        else {
            return Err(catalog_error(
                CatalogRule::Parse,
                "a contract fragment is a map of `$contracts` entries",
            )
            .at(&at));
        };
        for (name, entry) in fragment {
            if entries.iter().any(|(n, _)| n.eq_ignore_ascii_case(&name)) {
                return Err(catalog_error(
                    CatalogRule::Structure,
                    alloc::format!("`{name}` is declared by another kit's contract too"),
                )
                .at(&at));
            }
            entries.push((name, entry));
        }
    }
    Ok(OrderedNode::Map(entries))
}

/// What a kit's tests hold its catalog contract fragment to: the fragment's
/// contracts, one line per slot, for a table comparison.
///
/// This module exists with the `testing` feature, and in bunsen's own unit
/// tests.
#[cfg(any(test, feature = "testing"))]
pub mod testing {
    use alloc::{
        collections::BTreeMap,
        format,
        string::{
            String,
            ToString,
        },
        vec::Vec,
    };

    use super::*;
    use crate::data::catalog::{
        BunsenCatalog,
        BunsenCatalogStack,
        document::CatalogEntry,
        name::CatalogName,
    };

    /// `yaml`'s contracts as lines, one per slot, after it loads as a base
    /// catalog with bunsen's formats
    /// ([`builtin_formats`](crate::data::catalog::builtin::builtin_formats)),
    /// so each slot's formats are declared ones, and with every gathered
    /// fragment ([`kit_catalog_contracts`]), so a `$base` it names resolves:
    /// `{contract}: {slot} [{formats}]` for a resource slot,
    /// `{contract}: {slot}: {type}` for an argument slot, a `?` after an
    /// optional slot's name, and `{contract}: abstract` for an abstract
    /// contract; a variant's contract is its path (`qwen3-asr/stated`). A
    /// contract that extends a base lists the base's slots with its own, as
    /// its loader reads them; a variant lists only the slots it adds.
    pub fn contract_lines(yaml: &'static str) -> Vec<String> {
        let mut fragments: Vec<KitCatalogContract> = kit_catalog_contracts()
            .into_iter()
            .filter(|c| c.yaml != yaml)
            .collect();
        fragments.push(KitCatalogContract { kit: "test", yaml });
        let section = |fragments: &[KitCatalogContract]| {
            BunsenCatalog::from_node(OrderedNode::Map(alloc::vec![
                (
                    "$contracts".to_string(),
                    contracts_section(fragments).unwrap()
                ),
                (
                    "$formats".to_string(),
                    crate::data::catalog::builtin::builtin_formats().unwrap()
                ),
            ]))
            .unwrap()
        };
        let mut stack = BunsenCatalogStack::new();
        stack.push("contracts", None, section(&fragments)).unwrap();
        let own = section(&[KitCatalogContract { kit: "test", yaml }]);

        fn walk(
            stack: &BunsenCatalogStack,
            prefix: &str,
            entries: &[CatalogEntry],
            lines: &mut Vec<String>,
        ) {
            for entry in entries {
                let CatalogEntry::Contract(contract) = entry else {
                    continue;
                };
                let path = if prefix.is_empty() {
                    contract.name.clone()
                } else {
                    format!("{prefix}/{}", contract.name)
                };
                if contract.abstract_ {
                    lines.push(format!("{path}: abstract"));
                }
                let name = CatalogName::contracts_root().join(&CatalogName::parse(&path).unwrap());
                let lineage = if contract.base.is_some() {
                    stack.contract_lineage(&name)
                } else {
                    alloc::vec![(name, contract)]
                };
                let resources: BTreeMap<_, _> =
                    lineage.iter().flat_map(|(_, c)| &c.resources).collect();
                let args: BTreeMap<_, _> = lineage.iter().flat_map(|(_, c)| &c.args).collect();
                for (slot, spec) in resources {
                    let optional = if spec.optional { "?" } else { "" };
                    lines.push(format!(
                        "{path}: {slot}{optional} [{}]",
                        spec.formats.join(", ")
                    ));
                }
                for (slot, spec) in args {
                    let optional = if spec.optional { "?" } else { "" };
                    lines.push(format!("{path}: {slot}{optional}: {}", spec.type_expr));
                }
                walk(stack, &path, &contract.children, lines);
            }
        }
        let mut lines = Vec::new();
        walk(
            &stack,
            "",
            own.contracts.as_deref().unwrap_or(&[]),
            &mut lines,
        );
        lines
    }

    /// Asserts that the contract `name` of `yaml` (a kit's `contract.yml`)
    /// has exactly `slots`, in order: its [`contract_lines`] without the
    /// `{name}: ` they open with (`checkpoint [safetensors,
    /// safetensors-index]`). The lines of the file's other contracts are
    /// not held.
    ///
    /// # Panics
    /// When the slots differ, or the file has no contract `name`.
    #[track_caller]
    pub fn assert_contract_slots(
        yaml: &'static str,
        name: &str,
        slots: &[String],
    ) {
        let opening = format!("{name}: ");
        let found: Vec<String> = contract_lines(yaml)
            .into_iter()
            .filter_map(|line| line.strip_prefix(&opening).map(ToString::to_string))
            .collect();
        assert!(!found.is_empty(), "no contract `{name}`");
        assert_eq!(found, slots, "`{name}`'s slots");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every compiled kit's fragment loads, and together they make one
    /// `$contracts` section with no name twice.
    #[test]
    fn test_the_fragments_make_one_section() {
        let contracts = kit_catalog_contracts();
        let OrderedNode::Map(section) = contracts_section(&contracts).unwrap() else {
            unreachable!()
        };
        assert!(section.len() >= contracts.len());
        for contract in &contracts {
            assert!(!testing::contract_lines(contract.yaml).is_empty());
        }
    }

    /// Every compiled kit's tag is snake case: lowercase letters and digits
    /// in words joined by single underscores, a letter first (`qwen3_5`).
    #[test]
    fn test_every_kit_tag_is_snake_case() {
        for contract in kit_catalog_contracts() {
            let kit = contract.kit;
            assert!(
                kit.starts_with(|c: char| c.is_ascii_lowercase())
                    && kit.split('_').all(|word| {
                        !word.is_empty()
                            && word
                                .chars()
                                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
                    }),
                "`{kit}` is not snake case"
            );
        }
    }

    /// A name two fragments declare is refused.
    #[test]
    fn test_a_repeated_name_is_refused() {
        let a = KitCatalogContract {
            kit: "a",
            yaml: "m: { $kind: contract, $description: A. }",
        };
        let b = KitCatalogContract {
            kit: "b",
            yaml: "M: { $kind: contract, $description: B. }",
        };
        let err = contracts_section(&[a, b]).unwrap_err();
        assert!(err.has(CatalogRule::Structure), "{err}");
    }
}
