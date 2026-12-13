//! Build providers: namespaces over builds.

use alloc::{
    format,
    string::String,
    vec::Vec,
};
use core::fmt;

#[cfg(feature = "cache")]
use crate::data::resources::ResourceCache;
use crate::{
    data::catalog::{
        ResolvedBuild,
        revisions::REVISION_SEP,
    },
    errors::BunsenResult,
};

/// The name of the provider the catalog's builds sit behind:
/// `catalog:openai/whisper/tiny`.
pub const CATALOG: &str = "catalog";

/// A namespace of builds: the `provider` of `provider:ref`.
///
/// A provider names, lists and looks up, answering with the catalog's
/// [`ResolvedBuild`]: what the build is, its files in the
/// catalog's form, its presets and its arguments. It knows no hook, since
/// the function that loads a kit's models is the kit's and supplies one, and
/// it does not know which resource of a build is the model.
///
/// A [`BuildFactory`](crate::data::builds::BuildFactory)
/// holds a kit's providers in search order and offers each spec to them; its
/// [dispatch rules] are where `Ok(None)` and an error part ways. The
/// implementation in bunsen is
/// [`CatalogBuildProvider`](super::CatalogBuildProvider), for a catalog's
/// builds ([`CATALOG`]).
///
/// [dispatch rules]: crate::data::builds::BuildFactory#dispatch
///
/// Object-safe by construction, so a factory holds any mix of these behind
/// `Arc<dyn BuildProvider>`. [`lookup`](Self::lookup) is separate from
/// [`list`](Self::list) so that a provider answers more names than it lists:
/// aliases, and a build at a revision.
pub trait BuildProvider: Send + Sync + fmt::Debug {
    /// The namespace: the `provider` of `provider:ref`.
    fn name(&self) -> &str;

    /// A line for a listing.
    fn description(&self) -> &str;

    /// The license the rows are distributed under, when one covers them
    /// all.
    fn license(&self) -> Option<&str> {
        None
    }

    /// Where the builds come from.
    fn origin(&self) -> Option<&str> {
        None
    }

    /// The builds this provider has, in listing order.
    fn list(&self) -> Vec<ResolvedBuild>;

    /// The build `name` refers to, by its name or an alias
    /// ([`ResolvedBuild::answers_to`]).
    ///
    /// `Ok(None)` is "not here", and a factory moves on to the next
    /// provider. The default scans [`list`](Self::list).
    ///
    /// # Errors
    /// The provider's own: a revision's listing that cannot be read. Any
    /// error aborts the lookup; it is not "not here".
    fn lookup(
        &self,
        name: &str,
    ) -> BunsenResult<Option<ResolvedBuild>> {
        Ok(self.list().into_iter().find(|b| b.answers_to(name)))
    }

    /// The build `name` refers to, with a cache to hand: what a factory
    /// asks when it resolves a spec to load. The default is
    /// [`lookup`](Self::lookup). The catalog answers a build at a revision
    /// here, pinning its files from the Hub's listing at that commit, fetched
    /// once into the cache, so the same name is answered offline after.
    ///
    /// # Errors
    /// The provider's own, as [`lookup`](Self::lookup).
    #[cfg(feature = "cache")]
    fn resolve(
        &self,
        name: &str,
        cache: &ResourceCache,
    ) -> BunsenResult<Option<ResolvedBuild>> {
        let _ = cache;
        self.lookup(name)
    }

    /// The qualified id of a build: `provider:ref`, the ref its full name
    /// (`catalog:openai/whisper/tiny`).
    fn id(
        &self,
        build: &ResolvedBuild,
    ) -> String {
        build.qualified_id(self.name())
    }

    /// Every qualified id, in listing order.
    fn ids(&self) -> Vec<String> {
        self.list().iter().map(|b| self.id(b)).collect()
    }
}

impl ResolvedBuild {
    /// `provider:ref` for this build in `provider`, the ref the build's full
    /// name; a build at a revision is `provider:ref@revision`.
    pub fn qualified_id(
        &self,
        provider: &str,
    ) -> String {
        match &self.revision {
            Some(revision) => format!("{provider}:{}{REVISION_SEP}{revision}", self.name),
            None => format!("{provider}:{}", self.name),
        }
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;
    use crate::data::catalog::CatalogName;

    fn build(
        name: &str,
        aliases: &[&str],
    ) -> ResolvedBuild {
        let mut build = ResolvedBuild::new(CatalogName::parse(name).unwrap(), "a build");
        build.aliases = aliases
            .iter()
            .map(|a| CatalogName::parse(a).unwrap())
            .collect();
        build
    }

    /// A provider that only lists gets `lookup` and `ids` for free: a build
    /// answers to its full name, an alias's, or an alias's leaf, in any case.
    #[test]
    fn test_the_provided_lookup_scans_the_listing() {
        #[derive(Debug)]
        struct Flat;

        impl BuildProvider for Flat {
            fn name(&self) -> &str {
                "flat"
            }

            fn description(&self) -> &str {
                "two builds"
            }

            fn origin(&self) -> Option<&str> {
                Some("https://flat.example")
            }

            fn list(&self) -> Vec<ResolvedBuild> {
                alloc::vec![build("a/small", &["a/s"]), build("b/tiny", &[])]
            }
        }

        let flat = Flat;
        assert_eq!(flat.origin(), Some("https://flat.example"));
        assert_eq!(flat.ids(), ["flat:a/small", "flat:b/tiny"]);
        let found = |name: &str| flat.lookup(name).unwrap().map(|b| b.name.to_string());
        assert_eq!(found("A/Small").as_deref(), Some("a/small"));
        assert_eq!(found("s").as_deref(), Some("a/small"));
        assert_eq!(found("a/s").as_deref(), Some("a/small"));
        assert_eq!(found("small"), None, "a leaf of the name is no alias");
    }

    /// A build is qualified by its full name, and its revision when it has
    /// one.
    #[test]
    fn test_the_qualified_id() {
        assert_eq!(
            build("openai/whisper/tiny", &[]).qualified_id("catalog"),
            "catalog:openai/whisper/tiny"
        );
        let mut at = build("qwen/qwen3/qwen3-0.6b", &[]);
        at.revision = Some("s1".into());
        assert_eq!(
            at.qualified_id("catalog"),
            "catalog:qwen/qwen3/qwen3-0.6b@s1"
        );
    }
}
