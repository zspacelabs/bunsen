//! A Hub tree listing through the cache: [`ResourceCache::hub_listing`].

use alloc::{
    format,
    vec::Vec,
};

use crate::{
    data::resources::{
        Resource,
        ResourceCache,
        hub::HubEntry,
    },
    errors::{
        BunsenError,
        BunsenErrorKind,
        BunsenResult,
        ParseError,
        sys_at,
    },
};

impl ResourceCache {
    /// The Hub tree listing `listing` names (the tree API's JSON, unpinned,
    /// a URL per Hub origin as its sources), fetched once and read from the
    /// cache after: what pins a Hub repo's files at a revision, for an `hf:`
    /// ref and for a catalog row at one of its revisions.
    ///
    /// # Errors
    /// As [`resolve`](Self::resolve) (a [`LookupError`](crate::errors::LookupError)
    /// cause of [`Unauthorized`](crate::errors::LookupProblem::Unauthorized)
    /// for a repo the Hub refuses an anonymous caller); a
    /// [`Sys`](BunsenErrorKind::Sys) error for a cached copy that cannot be
    /// opened; [`InvalidResource`](BunsenErrorKind::InvalidResource), with a
    /// [`ParseError`] cause, for one that is not a listing.
    pub fn hub_listing(
        &self,
        listing: &Resource,
    ) -> BunsenResult<Vec<HubEntry>> {
        let resolved = self.resolve(listing)?;
        let path = &resolved.path;
        let file = std::fs::File::open(path).map_err(sys_at("open", path))?;
        serde_json::from_reader(std::io::BufReader::new(file)).map_err(|e| {
            BunsenError::from_cause(
                BunsenErrorKind::InvalidResource,
                ParseError::new("Hugging Face file listing")
                    .at(path.display())
                    .with_source(e),
            )
            .with_details(format!(
                "the listing is cached unpinned; remove {} to fetch it again",
                path.display()
            ))
        })
    }
}
