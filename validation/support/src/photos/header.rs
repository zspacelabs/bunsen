//! The photos every dense fixture covers, and what a fixture states of each.

use std::collections::BTreeMap;

use bunsen::errors::{
    BunsenError,
    BunsenResult,
    WithOkOrPanic,
};
use bunsen_test_images::ImageFixture;

use super::SafetensorsFixture;

/// The photos every dense fixture covers, in its order: the workspace's
/// committed ones ([`bunsen_test_images::ALL`]).
pub const PHOTOS: [ImageFixture; 6] = bunsen_test_images::ALL;

/// What a dense fixture states of one of [`PHOTOS`]: its name, its size, and
/// the reference's input of it. A crate's photo fixture holds it beside the
/// reference's answers on the photo.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhotoHeader {
    /// The photo's name ([`ImageFixture::stem`]).
    pub stem: String,
    /// The photo's `[height, width]`, as the reference read it.
    pub source_hw: [usize; 2],
    /// The reference's input's `[height, width]`.
    pub input_hw: [usize; 2],
    /// The SHA-256 of the reference's input's float32 bytes.
    pub input_sha256: String,
}

impl AsRef<PhotoHeader> for PhotoHeader {
    fn as_ref(&self) -> &PhotoHeader {
        self
    }
}

/// What a fixture's `photos` metadata states of one photo.
#[derive(serde::Deserialize)]
struct PhotoMeta {
    stem: String,
    sha256: String,
    source_hw: [usize; 2],
}

/// The header of each of [`PHOTOS`] a dense fixture states, in their order:
/// from its `photos`, `input_hw` and `input_sha256` metadata.
///
/// # Errors
/// - [`Malformed`](bunsen::errors::BunsenErrorCategory::Malformed) when an
///   entry is missing or malformed, or `input_hw` or `input_sha256` has no
///   value for a photo.
/// - [`Mismatch`](bunsen::errors::BunsenErrorCategory::Mismatch) when its
///   photos are not [`PHOTOS`]: another count, another name, or another file's
///   digest.
pub fn try_read_photo_headers(fixture: &SafetensorsFixture) -> BunsenResult<Vec<PhotoHeader>> {
    let path = fixture.path().display();
    let shas: BTreeMap<String, String> = fixture.try_metadata("input_sha256")?;
    let input_hw: BTreeMap<String, [usize; 2]> = fixture.try_metadata("input_hw")?;
    let metas: Vec<PhotoMeta> = fixture.try_metadata("photos")?;
    if metas.len() != PHOTOS.len() {
        return Err(BunsenError::mismatch(format!(
            "{path}: {} photos, not {}",
            metas.len(),
            PHOTOS.len()
        )));
    }
    metas
        .into_iter()
        .zip(PHOTOS)
        .map(|(meta, photo)| {
            if meta.stem != photo.stem() || meta.sha256 != photo.sha256 {
                return Err(BunsenError::mismatch(format!(
                    "{path}: photo {} ({}), not {} ({})",
                    meta.stem,
                    meta.sha256,
                    photo.stem(),
                    photo.sha256
                )));
            }
            let missing =
                |key: &str| BunsenError::malformed(format!("{path}: {key} has no {}", meta.stem));
            Ok(PhotoHeader {
                input_hw: *input_hw
                    .get(&meta.stem)
                    .ok_or_else(|| missing("input_hw"))?,
                input_sha256: shas
                    .get(&meta.stem)
                    .ok_or_else(|| missing("input_sha256"))?
                    .clone(),
                source_hw: meta.source_hw,
                stem: meta.stem,
            })
        })
        .collect()
}

/// [`try_read_photo_headers`], panicking on its errors.
///
/// # Panics
/// As [`try_read_photo_headers`] errs.
#[track_caller]
pub fn read_photo_headers(fixture: &SafetensorsFixture) -> Vec<PhotoHeader> {
    try_read_photo_headers(fixture).ok_or_panic()
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use bunsen::errors::BunsenErrorCategory;

    use super::*;

    /// A fixture of no tensors and `metadata`.
    fn fixture(metadata: &[(&str, String)]) -> SafetensorsFixture {
        let bytes = safetensors::serialize(
            Vec::<(&str, safetensors::tensor::TensorView<'_>)>::new(),
            Some(
                metadata
                    .iter()
                    .map(|(k, v)| (k.to_string(), v.clone()))
                    .collect::<HashMap<_, _>>(),
            ),
        )
        .unwrap();
        SafetensorsFixture::try_from_bytes("row.safetensors", bytes).unwrap()
    }

    /// The metadata a generator writes for `photos`, each input `[h, w]`
    /// its index times 32 square, and digested as its stem.
    fn metadata(photos: &[ImageFixture]) -> Vec<(&'static str, String)> {
        let stems = photos.iter().map(|p| p.stem());
        vec![
            (
                "photos",
                serde_json::to_string(
                    &photos
                        .iter()
                        .map(|p| {
                            serde_json::json!({
                                "stem": p.stem(),
                                "sha256": p.sha256,
                                "source_hw": [p.height, p.width],
                            })
                        })
                        .collect::<Vec<_>>(),
                )
                .unwrap(),
            ),
            (
                "input_hw",
                serde_json::to_string(
                    &stems
                        .clone()
                        .enumerate()
                        .map(|(i, s)| (s, [32 * i; 2]))
                        .collect::<BTreeMap<_, _>>(),
                )
                .unwrap(),
            ),
            (
                "input_sha256",
                serde_json::to_string(&stems.map(|s| (s, s)).collect::<BTreeMap<_, _>>()).unwrap(),
            ),
        ]
    }

    /// The headers are [`PHOTOS`]', in order, with the inputs' sizes and
    /// digests.
    #[test]
    fn test_reads_photo_headers() {
        let headers = read_photo_headers(&fixture(&metadata(&PHOTOS)));
        assert_eq!(headers.len(), PHOTOS.len());
        for (i, (header, photo)) in headers.iter().zip(PHOTOS).enumerate() {
            assert_eq!(
                header,
                &PhotoHeader {
                    stem: photo.stem().to_string(),
                    source_hw: [photo.height, photo.width],
                    input_hw: [32 * i; 2],
                    input_sha256: photo.stem().to_string(),
                }
            );
        }
    }

    /// Photos other than [`PHOTOS`] mismatch; a missing entry is malformed.
    #[test]
    fn test_photo_header_errors() {
        let fewer = try_read_photo_headers(&fixture(&metadata(&PHOTOS[1..]))).unwrap_err();
        assert_eq!(fewer.category(), BunsenErrorCategory::Mismatch, "{fewer}");
        let mut swapped = PHOTOS;
        swapped.swap(0, 1);
        let swapped = try_read_photo_headers(&fixture(&metadata(&swapped))).unwrap_err();
        assert_eq!(
            swapped.category(),
            BunsenErrorCategory::Mismatch,
            "{swapped}"
        );
        let mut partial = metadata(&PHOTOS);
        partial.retain(|(k, _)| *k != "input_hw");
        let partial = try_read_photo_headers(&fixture(&partial)).unwrap_err();
        assert_eq!(
            partial.category(),
            BunsenErrorCategory::Malformed,
            "{partial}"
        );
    }
}
