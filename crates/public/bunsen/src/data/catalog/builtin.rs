//! The built-in catalog: the layers `bunsen-catalog` carries, imported.
//!
//! `bunsen-catalog` holds the catalog the catalog builder writes from its
//! probe-contract sources (`validation/catalog_builder`): the prelude, whose
//! `$contracts` are the kits' own
//! (`kits::support::pretrained::catalog_contracts`), the commons, and a layer
//! per kit, each with the bunsen feature it needs. [`builtin_stack`] imports
//! them in order, skipping a layer whose feature this build of bunsen doesn't
//! have.

use alloc::{
    format,
    string::{
        String,
        ToString,
    },
    vec::Vec,
};

use crate::{
    data::catalog::{
        BunsenCatalog,
        BunsenCatalogStack,
        CatalogName,
        error::{
            CatalogErrorExt,
            CatalogRule,
            catalog_error,
        },
        lookup::LeafMatch,
    },
    errors::BunsenResult,
};

/// Whether this build of bunsen has `feature`, as the built-in catalog's
/// manifest names it.
///
/// # Errors
/// [`CatalogRule::Parse`] for a feature bunsen doesn't know.
fn compiled(feature: &str) -> BunsenResult<bool> {
    match feature {
        "kits" => Ok(cfg!(feature = "kits")),
        "speech" => Ok(cfg!(feature = "speech")),
        other => Err(catalog_error(
            CatalogRule::Parse,
            format!("the built-in catalog names the feature `{other}`, which bunsen doesn't have"),
        )),
    }
}

/// The built-in catalog's layers, in import order, with whether this build
/// imports each.
///
/// # Errors
/// [`CatalogRule::Parse`] for a layer whose feature bunsen doesn't know.
pub fn builtin_layers() -> BunsenResult<Vec<(bunsen_catalog::CatalogFile, bool)>> {
    bunsen_catalog::files()
        .into_iter()
        .map(|file| {
            let imported = match file.feature {
                None => true,
                Some(feature) => compiled(feature).map_err(|e| e.in_layer(file.label()))?,
            };
            Ok((file, imported))
        })
        .collect()
}

/// The built-in catalog's `$formats` section: the resource formats bunsen's
/// loaders read
/// ([`RESOURCE_FORMATS`](crate::data::resources::RESOURCE_FORMATS)), which the
/// catalog builder writes into the prelude.
///
/// # Errors
/// [`CatalogRule::Parse`] if it doesn't read, a bug in the file.
pub fn builtin_formats() -> BunsenResult<crate::data::catalog::document::OrderedNode> {
    crate::data::catalog::document::OrderedNode::from_yaml(crate::data::resources::RESOURCE_FORMATS)
}

/// The built-in catalog, as a stack: each of its layers this build of
/// bunsen has the feature for, in order.
///
/// # Errors
/// Whatever a push finds, which would be a bug in the built catalog: the
/// builder imports every layer before it writes them.
pub fn builtin_stack() -> BunsenResult<BunsenCatalogStack> {
    let mut stack = BunsenCatalogStack::new();
    for (file, imported) in builtin_layers()? {
        if !imported {
            continue;
        }
        let label = file.label();
        let document = if file.name.ends_with(".json") {
            BunsenCatalog::from_json(file.text)
        } else {
            BunsenCatalog::from_yaml(file.text)
        }
        .map_err(|e| e.in_layer(label))?;
        stack.push(label, None, document)?;
    }
    Ok(stack)
}

/// The index `spelling` names among `names`: a full name (case aside), or
/// a shorter spelling whose segments are among one's in order; `label`
/// names an index for the error when two match.
///
/// # Errors
/// [`Absent`](crate::errors::BunsenErrorCategory::Absent) when two indices
/// match and neither is named in full.
pub(crate) fn find_spelling(
    names: &[(CatalogName, usize)],
    spelling: &str,
    label: impl Fn(usize) -> String,
) -> BunsenResult<Option<usize>> {
    if let Some((_, i)) = names
        .iter()
        .find(|(n, _)| n.to_string().eq_ignore_ascii_case(spelling))
    {
        return Ok(Some(*i));
    }
    let mut found: Vec<usize> = Vec::new();
    for (n, i) in names {
        if n.matches_query(spelling, LeafMatch::Exact) && !found.contains(i) {
            found.push(*i);
        }
    }
    match found.as_slice() {
        [] => Ok(None),
        [one] => Ok(Some(*one)),
        many => Err(catalog_error(
            CatalogRule::Lookup,
            format!(
                "`{spelling}` is ambiguous: {}",
                many.iter()
                    .map(|&i| label(i))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The built-in catalog imports whole, and its base layer is first.
    #[test]
    fn test_the_builtin_stack_imports() {
        let stack = builtin_stack().unwrap();
        let layers = builtin_layers().unwrap();
        assert_eq!(
            stack.layers().len(),
            layers.iter().filter(|(_, imported)| *imported).count()
        );
        assert_eq!(stack.layers()[0].label(), "prelude");
    }

    /// Every entry's children are the entries one segment below it, in
    /// declaration order, as a scan of every declaration finds them.
    #[test]
    fn test_the_builtin_children_are_the_entries_one_segment_below() {
        let stack = builtin_stack().unwrap();
        let asked = stack
            .declarations()
            .map(|e| e.name().clone())
            .chain([CatalogName::contracts_root()]);
        for name in asked {
            let depth = name.segments().len() + 1;
            let scanned: Vec<&CatalogName> = stack
                .declarations()
                .map(|e| e.name())
                .filter(|child| child.segments().len() == depth && child.is_within(&name))
                .collect();
            let children = stack.children(&name);
            let found: Vec<&CatalogName> = children.iter().map(|e| e.name()).collect();
            assert_eq!(found, scanned, "{name}");
        }
    }

    /// Its contracts are the compiled kits' own, as their fragments write
    /// them: a kit's changed `contract.yml` needs a `cargo catalog update`.
    #[cfg(all(feature = "kits", feature = "store"))]
    #[test]
    fn test_the_builtin_contracts_are_the_kits() {
        use crate::{
            data::catalog::document::OrderedNode,
            kits::support::pretrained::catalog_contracts::{
                contracts_section,
                kit_catalog_contracts,
            },
        };

        let stack = builtin_stack().unwrap();
        let built = stack.layers()[0].document().contracts.clone().unwrap();
        let fragments = BunsenCatalog::from_node(OrderedNode::Map(vec![(
            "$contracts".to_string(),
            contracts_section(&kit_catalog_contracts()).unwrap(),
        )]))
        .unwrap()
        .contracts
        .unwrap();
        #[cfg(feature = "speech")]
        assert_eq!(built, fragments);
        #[cfg(not(feature = "speech"))]
        for contract in &fragments {
            assert!(built.contains(contract), "{}", contract.name());
        }
    }

    /// Its formats are core's declarations (`formats.yml`), as the builder
    /// writes them: a changed declaration needs a `cargo catalog update`.
    #[test]
    fn test_the_builtin_formats_are_cores() {
        let stack = builtin_stack().unwrap();
        let built = stack.layers()[0].document().formats.clone().unwrap();
        let declared = BunsenCatalog::from_node(crate::data::catalog::document::OrderedNode::Map(
            vec![("$formats".to_string(), builtin_formats().unwrap())],
        ))
        .unwrap()
        .formats
        .unwrap();
        assert_eq!(built, declared);
    }

    /// A build of each kit resolves, by its short name.
    #[cfg(feature = "speech")]
    #[test]
    fn test_builtin_builds_resolve() {
        let stack = builtin_stack().unwrap();
        for (name, contract) in [
            ("qwen3-0.6b", "qwen3-lm"),
            ("qwen3.5-0.8b", "qwen3.5-lm"),
            ("gemma-3-1b-it", "gemma-lm"),
            ("rl-d20", "nanochat-lm"),
            ("laya", "laya-decision"),
            ("torchvision/resnet50", "resnet-classifier"),
            ("large", "whisper-asr"),
            ("phonon-2", "parakeet-asr"),
            ("phonon-1", "qwen3-asr/stated"),
            ("voxtral-mini-4b-realtime", "voxtral-asr/stated"),
            ("sortformer-v2", "sortformer-diarizer"),
            ("vad-16k", "silero-vad"),
        ] {
            let found = stack.find_build(name).unwrap();
            let build = stack.resolve_build(&found).unwrap();
            assert_eq!(
                build.tag("contract"),
                Some(&serde_json::json!(contract)),
                "{name}"
            );
        }
    }
}
