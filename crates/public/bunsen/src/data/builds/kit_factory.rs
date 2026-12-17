//! [`KitFactory`]: a kit's pretrained pathway, type-erased.

use alloc::{
    boxed::Box,
    string::String,
    sync::Arc,
    vec::Vec,
};

use crate::{
    data::{
        builds::{
            BuildFactory,
            BuildProvider,
            BuildRef,
            CATALOG,
            ConstructInit,
        },
        catalog::ResolvedBuild,
        resources::{
            LoadedResourceSet,
            ResourceCache,
        },
    },
    errors::BunsenResult,
};

/// One kit's pretrained pathway, type-erased: what a tool needs to list a
/// kit's checkpoints, look one up, and fetch its files, whatever its model.
///
/// Every [`BuildFactory`] is one. A task's table narrows it with the load its
/// models share: the image classifiers'
/// [`ImageKitFactory`](crate::kits::images::classification::pretrained::ImageKitFactory)
/// is a `KitFactory` that also loads an
/// [`ImageClassifier`](crate::kits::images::classification::driver::ImageClassifier).
pub trait KitFactory {
    /// The kit's name: its rows' `kit` tag.
    fn kit(&self) -> &'static str;

    /// The factory's providers, in search order.
    fn providers(&self) -> Vec<Arc<dyn BuildProvider>>;

    /// The factory's listed builds, by id, in order
    /// ([`BuildFactory::rows`]).
    ///
    /// # Errors
    /// When a listed id doesn't look up.
    fn rows(&self) -> BunsenResult<Vec<(String, ResolvedBuild)>>;

    /// The provider that names `name`, and its build
    /// ([`BuildFactory::lookup`]).
    ///
    /// # Errors
    /// As [`BuildFactory::lookup`].
    fn lookup(
        &self,
        name: &str,
    ) -> BunsenResult<(String, ResolvedBuild)>;

    /// The build `name` resolves to through the factory, with `cache` to
    /// hand ([`BuildFactory::resolve`]'s model).
    ///
    /// # Errors
    /// As [`BuildFactory::resolve`].
    fn resolve(
        &self,
        name: &str,
        cache: &ResourceCache,
    ) -> BunsenResult<BuildRef>;

    /// The files of the build `name` names, fetched into `cache`: its id, and
    /// the loaded set ([`BuildFactory::fetch`]).
    ///
    /// # Errors
    /// As [`BuildFactory::fetch`].
    fn fetch(
        &self,
        name: &str,
        cache: &ResourceCache,
    ) -> BunsenResult<(String, LoadedResourceSet)>;
}

/// The kit among `kits` whose catalog names `name`; `None` when none does
/// (an unknown name), for the caller's own fallback.
pub fn kit_named<'k, K: KitFactory + ?Sized>(
    kits: &'k [Box<K>],
    name: &str,
) -> Option<&'k K> {
    kits.iter()
        .find(|kit| {
            kit.lookup(name)
                .is_ok_and(|(provider, _)| provider == CATALOG)
        })
        .map(Box::as_ref)
}

impl<H: ConstructInit> KitFactory for BuildFactory<H> {
    fn kit(&self) -> &'static str {
        BuildFactory::kit(self)
    }

    fn providers(&self) -> Vec<Arc<dyn BuildProvider>> {
        BuildFactory::providers(self).to_vec()
    }

    fn rows(&self) -> BunsenResult<Vec<(String, ResolvedBuild)>> {
        BuildFactory::rows(self)
    }

    fn lookup(
        &self,
        name: &str,
    ) -> BunsenResult<(String, ResolvedBuild)> {
        BuildFactory::lookup(self, name)
    }

    fn resolve(
        &self,
        name: &str,
        cache: &ResourceCache,
    ) -> BunsenResult<BuildRef> {
        Ok(BuildFactory::resolve(self, name, cache)?.model)
    }

    fn fetch(
        &self,
        name: &str,
        cache: &ResourceCache,
    ) -> BunsenResult<(String, LoadedResourceSet)> {
        BuildFactory::fetch(self, name, cache)
    }
}

#[cfg(test)]
mod tests {
    use alloc::boxed::Box;

    use super::*;
    use crate::data::builds::testing::{
        CheckpointPath,
        toy_build,
        toy_catalog,
    };

    /// A factory as a `dyn KitFactory` answers as the factory does.
    #[test]
    fn test_a_factory_is_a_kit_factory() {
        let factory = BuildFactory::<CheckpointPath>::new()
            .try_with_providers([
                toy_catalog(
                    "catalog",
                    &format!(
                        "a:\n  $kind: namespace\n  $description: \"Group a.\"\n{}",
                        toy_build("small", "")
                    ),
                ),
                toy_catalog(
                    "second",
                    &format!(
                        "b:\n  $kind: namespace\n  $description: \"Group b.\"\n{}",
                        toy_build("tiny", "")
                    ),
                ),
            ])
            .unwrap();
        let kit: Box<dyn KitFactory> = Box::new(factory.clone());
        assert_eq!(kit.kit(), factory.kit());
        let names: Vec<String> = kit.providers().iter().map(|p| p.name().into()).collect();
        let expected: Vec<String> = factory
            .providers()
            .iter()
            .map(|p| p.name().into())
            .collect();
        assert_eq!(names, expected);
        assert_eq!(kit.rows().unwrap(), factory.rows().unwrap());
        assert_eq!(
            kit.lookup("a/small").unwrap(),
            factory.lookup("a/small").unwrap()
        );
    }
}
