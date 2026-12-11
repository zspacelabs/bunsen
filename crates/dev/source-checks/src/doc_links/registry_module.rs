//! The registry module: a `#[cfg(doc)]` module in bunsen whose docs
//! intra-doc-link every registry item, so that `cargo doc` (its
//! `broken_intra_doc_links` lint, denied with the workspace's warnings) fails
//! on a rename that missed the registry.

use super::registry::Registry;

/// The registry module's source, for `registry`.
pub fn render(registry: &Registry) -> String {
    let mut out = String::from(
        "//! The Bunsen Modelopedia's concept registry, as intra-doc links: `cargo doc`\n\
         //! fails on an item a rename left behind.\n\
         //!\n\
         //! Written from `book/modelopedia/concepts.toml` by `cargo make doc-links`;\n\
         //! never by hand.\n",
    );
    for id in &registry.order {
        let concept = &registry.concepts[id];
        if concept.items.is_empty() {
            continue;
        }
        out.push_str(&format!("//!\n//! `{id}`:\n"));
        for item in &concept.items {
            let path = item.replacen("bunsen::", "crate::", 1);
            out.push_str(&format!("//! - [`{path}`]\n"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_render() {
        let registry = Registry::parse(
            r#"
[residual_unit]
page = "c-residual"
cites = []
items = ["bunsen::blocks::maps::MapResidual2d", "bunsen::blocks::maps"]

[names]
page = "names"
cites = []
items = []
"#,
        )
        .unwrap();
        let text = render(&registry);
        assert!(
            text.ends_with(
                "//!\n//! `residual_unit`:\n\
                 //! - [`crate::blocks::maps::MapResidual2d`]\n\
                 //! - [`crate::blocks::maps`]\n"
            ),
            "{text}"
        );
    }
}
