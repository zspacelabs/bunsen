//! [`CatalogRemote`], what a layer's build reads, and [`HttpRemote`].

use alloc::collections::BTreeMap;

use crate::{
    data::{
        cache::fetch_error,
        resources::hub::{
            HubEntry,
            HubRepo,
        },
    },
    errors::{
        BunsenErrorCategory,
        BunsenResult,
        ForeignResultExt,
    },
};

/// What a catalog layer's build reads from the network: Hub listings, small
/// files, sizes and digests.
pub trait CatalogRemote {
    /// The bytes at `url`.
    ///
    /// # Errors
    /// As [`get_page`](Self::get_page).
    fn get(
        &self,
        url: &str,
    ) -> BunsenResult<Vec<u8>> {
        Ok(self.get_page(url)?.0)
    }

    /// The bytes at `url`, and the URL of the next page when the response
    /// links one (`Link: <…>; rel="next"`).
    ///
    /// # Errors
    /// What the remote answers instead.
    fn get_page(
        &self,
        url: &str,
    ) -> BunsenResult<(Vec<u8>, Option<String>)>;

    /// The first `len` bytes at `url`, or all of it when it is shorter: a
    /// file's header, without the file.
    ///
    /// # Errors
    /// As [`get`](Self::get).
    fn get_prefix(
        &self,
        url: &str,
        len: u64,
    ) -> BunsenResult<Vec<u8>> {
        let mut bytes = self.get(url)?;
        bytes.truncate(usize::try_from(len).unwrap_or(usize::MAX));
        Ok(bytes)
    }

    /// The size of what is at `url`, from a `HEAD`'s `Content-Length`.
    ///
    /// # Errors
    /// What the remote answers instead.
    fn head_size(
        &self,
        url: &str,
    ) -> BunsenResult<Option<u64>>;

    /// The SHA-256 of what is at `url`, streamed.
    ///
    /// # Errors
    /// What the remote answers instead.
    fn sha256(
        &self,
        url: &str,
    ) -> BunsenResult<String>;
}

/// The network, through `bunsen_fetch`: a Hub URL carries the user's token
/// ([`bunsen_fetch::hub_authorization`]), since a gated repo's listing masks
/// its digests, and its files refuse, without it.
#[derive(Clone, Copy, Debug, Default)]
pub struct HttpRemote;

/// The largest listing page read: a listing, not a file.
const PAGE_LIMIT: u64 = 64 << 20;

impl CatalogRemote for HttpRemote {
    fn get_page(
        &self,
        url: &str,
    ) -> BunsenResult<(Vec<u8>, Option<String>)> {
        bunsen_fetch::fetch_page(url, PAGE_LIMIT).map_err(fetch_error)
    }

    fn get_prefix(
        &self,
        url: &str,
        len: u64,
    ) -> BunsenResult<Vec<u8>> {
        bunsen_fetch::fetch_prefix(url, len).map_err(fetch_error)
    }

    fn head_size(
        &self,
        url: &str,
    ) -> BunsenResult<Option<u64>> {
        bunsen_fetch::fetch_size(url).map_err(fetch_error)
    }

    fn sha256(
        &self,
        url: &str,
    ) -> BunsenResult<String> {
        bunsen_fetch::fetch_sha256(url).map_err(fetch_error)
    }
}

/// The files of `repo`, by path, across the listing's pages, from the Hub
/// served at `origin`.
///
/// # Errors
/// A page that can't be fetched, or
/// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed) for
/// one that doesn't read as a listing.
pub fn hub_listing(
    remote: &dyn CatalogRemote,
    repo: &HubRepo,
    origin: &str,
) -> BunsenResult<BTreeMap<String, HubEntry>> {
    let mut url = Some(repo.listing_url_at(origin));
    let mut files = BTreeMap::new();
    while let Some(page) = url {
        let (body, next) = remote.get_page(&page)?;
        let entries: Vec<HubEntry> = serde_json::from_slice(&body)
            .or_category_with(BunsenErrorCategory::Malformed, || {
                format!("{page}: not a tree listing")
            })?;
        for entry in entries {
            if entry.is_file() {
                files.insert(entry.path.clone(), entry);
            }
        }
        url = next;
    }
    Ok(files)
}

/// The dtype a `config.json` names: `torch_dtype`, `dtype`, or either under
/// `text_config`.
pub fn config_dtype(config: &[u8]) -> Option<String> {
    let json: serde_json::Value = serde_json::from_slice(config).ok()?;
    let find = |v: &serde_json::Value| {
        ["torch_dtype", "dtype"]
            .iter()
            .find_map(|k| v.get(k).and_then(|d| d.as_str()).map(str::to_string))
    };
    find(&json).or_else(|| json.get("text_config").and_then(find))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kits::support::pretrained::catalog_build::testing::FakeRemote;

    #[test]
    fn test_config_dtype() {
        assert_eq!(
            config_dtype(br#"{"dtype":"float32"}"#).as_deref(),
            Some("float32")
        );
        assert_eq!(
            config_dtype(br#"{"text_config":{"torch_dtype":"bfloat16"}}"#).as_deref(),
            Some("bfloat16")
        );
        assert_eq!(config_dtype(b"{}"), None);
    }

    /// A listing keeps the repo's files, by path, and drops its directories.
    #[test]
    fn test_hub_listing_keeps_the_files() {
        let repo = HubRepo::new("o/m", "main");
        let remote = FakeRemote::default().with_repo(&repo, &[("config.json", b"{}")], &[]);
        let files = hub_listing(&remote, &repo, crate::data::resources::hub::HUB_ORIGIN).unwrap();
        assert_eq!(files.keys().collect::<Vec<_>>(), ["config.json"]);
    }
}
