//! A network of fixed answers, for tests of a catalog layer's build.

use alloc::collections::BTreeMap;
use core::cell::Cell;

use super::CatalogRemote;
use crate::{
    data::resources::hub::HubRepo,
    errors::{
        BunsenError,
        BunsenResult,
    },
};

/// Fixed bodies and sizes by URL; it counts the requests it answers.
#[derive(Default)]
pub struct FakeRemote {
    /// What a `GET` of each URL returns.
    pub bodies: BTreeMap<String, Vec<u8>>,

    /// What a `HEAD` of each URL says the size is.
    pub sizes: BTreeMap<String, u64>,

    /// The requests answered.
    pub requests: Cell<usize>,
}

impl FakeRemote {
    /// A Hub repo whose files are `small` (fetched) and `lfs` (listed with
    /// their digest and size).
    pub fn with_repo(
        mut self,
        repo: &HubRepo,
        small: &[(&str, &[u8])],
        lfs: &[(&str, &[u8])],
    ) -> Self {
        let mut listing = Vec::new();
        for (path, bytes) in small {
            listing.push(serde_json::json!({"type": "file", "path": path, "size": bytes.len()}));
            self.bodies.insert(repo.file_url(path), bytes.to_vec());
        }
        for (path, bytes) in lfs {
            listing.push(serde_json::json!({
                "type": "file", "path": path, "size": 1,
                "lfs": {"oid": bunsen_fetch::sha256_of_bytes(bytes), "size": bytes.len() * 1000}
            }));
            self.bodies.insert(repo.file_url(path), bytes.to_vec());
        }
        listing.push(serde_json::json!({"type": "directory", "path": "sub"}));
        self.bodies
            .insert(repo.listing_url(), serde_json::to_vec(&listing).unwrap());
        self
    }
}

impl CatalogRemote for FakeRemote {
    fn get_page(
        &self,
        url: &str,
    ) -> BunsenResult<(Vec<u8>, Option<String>)> {
        self.requests.set(self.requests.get() + 1);
        let body = self
            .bodies
            .get(url)
            .cloned()
            .ok_or_else(|| BunsenError::invalid_resource(format!("no {url}")))?;
        Ok((body, None))
    }

    fn head_size(
        &self,
        url: &str,
    ) -> BunsenResult<Option<u64>> {
        self.requests.set(self.requests.get() + 1);
        Ok(self.sizes.get(url).copied())
    }

    fn sha256(
        &self,
        url: &str,
    ) -> BunsenResult<String> {
        Ok(bunsen_fetch::sha256_of_bytes(&self.get(url)?))
    }
}
