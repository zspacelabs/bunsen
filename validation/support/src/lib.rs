//! # What the validation crates share
//!
//! [`weights_cache`], the cache every validation crate loads its checkpoints
//! through. A crate re-exports it, so its tests and helpers call it as their
//! own.

use bunsen::data::resources::{
    ResourceCache,
    ResourceCacheOptions,
};

/// The weights cache the tests load the checkpoints through: bunsen's own
/// (`BUNSEN_CACHE_DIR`, or the user's cache directory), which fetches a
/// pinned file the first time it is asked for; offline when
/// `BUNSEN_VALIDATE_OFFLINE` is set. Routing the checkpoints through the
/// library's own factory is also what the validation crates validate.
///
/// # Panics
/// When the cache does not open.
pub fn weights_cache() -> ResourceCache {
    let offline = std::env::var_os("BUNSEN_VALIDATE_OFFLINE").is_some();
    ResourceCache::new(ResourceCacheOptions::default().with_offline(offline))
        .expect("open the resource cache")
}
