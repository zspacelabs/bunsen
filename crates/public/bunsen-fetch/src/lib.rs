#![cfg_attr(docsrs, feature(doc_cfg))]
//! # bunsen-fetch
//!
//! Bunsen's file fetching, without the rest of bunsen: bunsen's disk cache
//! fetches through it at run time, and the `bind-*-onnx` crates' build
//! scripts at build time, so both share one implementation and one cache
//! layout.
//!
//! - `fetch_file` / `fetch_verified` (feature `fetch`): a URL streamed to disk,
//!   hashed as it lands ([`HashingReader`]), renamed into place only once it
//!   checks out, and reported to [`TransferObserver`]s. A request to the
//!   Hugging Face Hub carries the user's token ([`hub_authorization`]:
//!   `HF_TOKEN`, else `huggingface_hub`'s token file), so gated repos load; the
//!   token goes to the Hub alone.
//! - `fetch_page` / `fetch_pages` (feature `fetch`): a paged API's pages, such
//!   as the Hub's tree listing, each following the last's `rel="next"` link
//!   (`next_link`); in memory, not on disk.
//! - `fetch_size` / `fetch_sha256` (feature `fetch`): a file's size from a
//!   `HEAD`, and its digest streamed from a `GET`, neither kept.
//! - [`sha256_of`]: a file's digest; [`sha256_of_bytes`], a slice's.
//! - [`link_or_copy`], [`place_file`] and [`replace_with_link`]: putting a
//!   verified file where it belongs.
//! - [`resource_cache_path`]: where bunsen's resource cache keeps a pinned
//!   file.
//! - `Asset` (feature `fetch`): a pinned file a build script needs, fetched
//!   into `OUT_DIR` or taken from a local override, and kept by digest in
//!   `BUNSEN_ASSET_CACHE` when that names a directory.
//!
//! Errors are plain: an [`IoAt`] names the local operation and path, and a
//! `FetchError` the network side. bunsen sorts both into its own error
//! kinds.
//!
//! ## Crate Features
#![doc = document_features::document_features!()]

mod digest;
mod files;
mod hub;
mod layout;
mod transfer;

#[cfg(feature = "fetch")]
mod asset;
#[cfg(feature = "fetch")]
mod fetch;

#[cfg(feature = "fetch")]
pub use asset::*;
pub use digest::*;
#[cfg(feature = "fetch")]
pub use fetch::*;
pub use files::*;
pub use hub::*;
pub use layout::*;
pub use transfer::*;
