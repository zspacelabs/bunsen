//! What a command logs of the build it loaded.

use bunsen::data::{
    builds::BuildSummary,
    catalog::{
        CatalogName,
        builtin::builtin_catalog,
        revisions::split_revision,
    },
};

/// Logs, at `INFO`, what a command asked for, `intent` (the lookup
/// expression its flags made), and the build that answered it: the build's
/// id, its groups, and the presets its hook applied; then its license, where
/// the catalog knows it ([`catalog_license`]). Not its resolved config.
pub fn log_build(
    intent: &str,
    build: &BuildSummary,
) {
    log::info!("model {intent}: {build}");
    if let Some(license) = catalog_license(&build.id) {
        log::info!("  license: {license}");
    }
}

/// The license the built-in catalog states for the build a summary's `id`
/// names (`catalog:qwen/qwen3/qwen3-4b`, or `…@revision`); `None` for an
/// id no catalog build has (an `hf:` ref, a given set) or one that states
/// none.
pub fn catalog_license(id: &str) -> Option<String> {
    let name = id.strip_prefix("catalog:")?;
    let name = CatalogName::parse(split_revision(name).0).ok()?;
    builtin_catalog().ok()?.resolve_build(&name).ok()?.license
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A catalog build's license is found by its summary's id, a revision
    /// or not; an id no catalog build has has none.
    #[test]
    fn test_catalog_license() {
        assert_eq!(
            catalog_license("catalog:qwen/qwen3/qwen3-0.6b").as_deref(),
            Some("Apache-2.0")
        );
        assert_eq!(
            catalog_license("catalog:qwen/qwen3/qwen3-0.6b@main").as_deref(),
            Some("Apache-2.0")
        );
        assert_eq!(catalog_license("hf:Qwen/Qwen3-0.6B"), None);
        assert_eq!(catalog_license("catalog:no/such/build"), None);
        assert_eq!(catalog_license("model.bin"), None);
    }
}
