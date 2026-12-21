//! The language model families.

use crate::{
    data::catalog::ResolvedBuild,
    kits::language::generation::{
        attention_lm::pretrained::{
            DEFAULT_LLAMA_MODEL,
            DEFAULT_OLMOE_MODEL,
            DEFAULT_QWEN3_MODEL,
        },
        gemma::pretrained::DEFAULT_GEMMA_MODEL,
        hybrid_lm::pretrained::{
            DEFAULT_OLMICRO_MODEL,
            DEFAULT_QWEN3_5_MODEL,
        },
        mllama::pretrained::DEFAULT_MLLAMA_MODEL,
        nanochat::pretrained::DEFAULT_NANOCHAT_MODEL,
    },
};

/// The catalog facet whose groups a family selects by: a build's family
/// group (`qwen/qwen3`).
pub const LM_FAMILY_FACET: &str = "family";

/// A language model family: its name, the catalog family groups whose
/// builds are its checkpoints, and the checkpoints chat and text
/// continuation load when none is named.
///
/// A family is a set of family groups (the groups of the catalog's
/// [`LM_FAMILY_FACET`] facet), not a kit: a family's checkpoints are loaded
/// by whichever kits build them, and one kit's builds may be several
/// families'.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LmFamilySpec {
    /// The family's name, as a tool's `--family` takes it (`qwen3_5`).
    pub name: &'static str,

    /// The family groups whose builds it selects, by their full names
    /// (`allenai/olmicro`).
    pub groups: &'static [&'static str],

    /// The checkpoint a chat loads when none is named.
    pub chat_default: &'static str,

    /// The checkpoint text continuation loads when none is named; `None`
    /// for a family whose checkpoints only chat.
    pub generate_default: Option<&'static str>,
}

impl LmFamilySpec {
    /// Whether `build` is one of the family's checkpoints: its family group
    /// is one of [`groups`](Self::groups).
    pub fn selects(
        &self,
        build: &ResolvedBuild,
    ) -> bool {
        build.facets.iter().any(|(facet, group)| {
            *facet == LM_FAMILY_FACET && self.groups.iter().any(|g| group == g)
        })
    }

    /// Whether text continuation runs the family's checkpoints: it has a
    /// [`generate_default`](Self::generate_default).
    pub fn generates(&self) -> bool {
        self.generate_default.is_some()
    }
}

/// Every language model family, in the order a listing shows them.
///
/// | family | groups | chat default | generate default |
/// |---|---|---|---|
/// | `qwen3` | `qwen/qwen3` | Qwen3 0.6B | the same |
/// | `qwen3_5` | `qwen/qwen3.5` | Qwen3.5 0.8B | the same |
/// | `gemma` | `gemma/gemma` | Gemma 3 1B IT | the same |
/// | `llama` | `meta/llama` | Llama 3.2 1B Instruct | the same |
/// | `nanochat` | `nanochat` | nanochat d20 RL | none: it chats |
/// | `olmo` | `allenai/olmicro`, `allenai/olmoe` | `OLMoE` 0125 Instruct | Olmicro 275M |
/// | `mllama` | `meta/mllama` | Llama 3.2 11B Vision Instruct | the same |
pub fn lm_families() -> &'static [LmFamilySpec] {
    const FAMILIES: &[LmFamilySpec] = &[
        LmFamilySpec {
            name: "qwen3",
            groups: &["qwen/qwen3"],
            chat_default: DEFAULT_QWEN3_MODEL,
            generate_default: Some(DEFAULT_QWEN3_MODEL),
        },
        LmFamilySpec {
            name: "qwen3_5",
            groups: &["qwen/qwen3.5"],
            chat_default: DEFAULT_QWEN3_5_MODEL,
            generate_default: Some(DEFAULT_QWEN3_5_MODEL),
        },
        LmFamilySpec {
            name: "gemma",
            groups: &["gemma/gemma"],
            chat_default: DEFAULT_GEMMA_MODEL,
            generate_default: Some(DEFAULT_GEMMA_MODEL),
        },
        LmFamilySpec {
            name: "llama",
            groups: &["meta/llama"],
            chat_default: DEFAULT_LLAMA_MODEL,
            generate_default: Some(DEFAULT_LLAMA_MODEL),
        },
        LmFamilySpec {
            name: "nanochat",
            groups: &["nanochat"],
            chat_default: DEFAULT_NANOCHAT_MODEL,
            generate_default: None,
        },
        LmFamilySpec {
            name: "olmo",
            groups: &["allenai/olmicro", "allenai/olmoe"],
            chat_default: DEFAULT_OLMOE_MODEL,
            generate_default: Some(DEFAULT_OLMICRO_MODEL),
        },
        LmFamilySpec {
            name: "mllama",
            groups: &["meta/mllama"],
            chat_default: DEFAULT_MLLAMA_MODEL,
            generate_default: Some(DEFAULT_MLLAMA_MODEL),
        },
    ];
    FAMILIES
}

/// The family that selects `build` ([`LmFamilySpec::selects`]); `None` for
/// a build no family's groups hold.
pub fn lm_family_of(build: &ResolvedBuild) -> Option<&'static LmFamilySpec> {
    lm_families().iter().find(|family| family.selects(build))
}

#[cfg(test)]
mod tests {
    use alloc::{
        boxed::Box,
        vec::Vec,
    };

    use super::*;
    use crate::{
        data::builds::KitFactory,
        kits::language::generation::{
            mllama::pretrained::default_mllama_factory,
            pretrained::lm_kit_factories,
        },
    };

    /// Every language model kit's factory, Mllama's beside the table's.
    fn every_lm_kit() -> Vec<Box<dyn KitFactory>> {
        let mut kits: Vec<Box<dyn KitFactory>> = lm_kit_factories()
            .unwrap()
            .into_iter()
            .map(|kit| -> Box<dyn KitFactory> { kit })
            .collect();
        kits.push(Box::new(default_mllama_factory()));
        kits
    }

    /// Every row of every language model kit is selected by exactly one
    /// family, and every family selects a row; family names are distinct.
    #[test]
    fn test_every_row_is_one_familys() {
        let mut selecting: Vec<&str> = Vec::new();
        for kit in every_lm_kit() {
            for (id, row) in kit.rows().unwrap() {
                let families: Vec<&str> = lm_families()
                    .iter()
                    .filter(|f| f.selects(&row))
                    .map(|f| f.name)
                    .collect();
                assert_eq!(families.len(), 1, "{}: {id}: {families:?}", kit.kit());
                assert_eq!(lm_family_of(&row).map(|f| f.name), Some(families[0]));
                selecting.push(families[0]);
            }
        }
        for family in lm_families() {
            assert!(selecting.contains(&family.name), "{}", family.name);
            let same = lm_families().iter().filter(|f| f.name == family.name);
            assert_eq!(same.count(), 1, "{}", family.name);
        }
    }

    /// Each family's defaults are rows it selects; nanochat alone does not
    /// continue text.
    #[test]
    fn test_defaults_are_the_familys_own() {
        let kits = every_lm_kit();
        let row = |name: &str| {
            kits.iter()
                .find_map(|kit| kit.lookup(name).ok())
                .map(|(_, row)| row)
                .unwrap_or_else(|| panic!("{name}: no kit's row"))
        };
        for family in lm_families() {
            let defaults = [Some(family.chat_default), family.generate_default];
            for name in defaults.into_iter().flatten() {
                assert!(family.selects(&row(name)), "{}: {name}", family.name);
            }
        }
        let chat_only: Vec<&str> = lm_families()
            .iter()
            .filter(|f| !f.generates())
            .map(|f| f.name)
            .collect();
        assert_eq!(chat_only, ["nanochat"]);
    }
}
