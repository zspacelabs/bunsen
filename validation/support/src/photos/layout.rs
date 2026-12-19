//! An image crate's fixture layout, and the plan that makes its fixtures.

use std::path::PathBuf;

use bunsen::{
    data::{
        builds::BuildRef,
        resources::{
            LoadedResourceSet,
            ResourceCache,
        },
    },
    errors::{
        BunsenError,
        BunsenResult,
        DigestMismatch,
        DigestOrigin,
        ResultContext,
        WithOkOrPanic,
    },
    kits::images::support::{
        card::ImageModelCard,
        transform::ImageEvalTransformConfig,
    },
};
use burn::{
    Tensor,
    tensor::Device,
};

use super::{
    PHOTOS,
    PhotoHeader,
    ReferenceInput,
    SafetensorsFixture,
};
use crate::{
    config_key,
    segment,
};

/// The key of an eval transform's preprocessed inputs: the first 16 hex
/// digits of the SHA-256 of its JSON, its unset fields left out
/// ([`config_key`]). Rows of one transform share inputs.
pub fn input_key(transform: &ImageEvalTransformConfig) -> String {
    config_key(transform)
}

/// Where an image validation family's fixtures are, and what makes them:
/// each row's committed fixture, under the family's `testdata/` directory;
/// the reference's preprocessed inputs, local, under the cache's data
/// directory; and the plan binary and generator that write both.
///
/// A family states its layout once, as a const:
///
/// ```
/// use validation_support::photos::PhotoFixtureLayout;
///
/// pub const FIXTURES: PhotoFixtureLayout = PhotoFixtureLayout {
///     testdata: concat!(
///         env!("CARGO_MANIFEST_DIR"),
///         "/testdata/dense_prediction/yolo_det"
///     ),
///     area: "detection",
///     plan_bin: "detection-fixture-plan",
///     generator: "validation/tools/agpl/gen_ultralytics_det_fixtures.py",
/// };
/// assert!(
///     FIXTURES.fixture_path("ultralytics/yolo26n").ends_with(
///         "testdata/dense_prediction/yolo_det/yolo26n.safetensors"
///     )
/// );
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhotoFixtureLayout {
    /// The directory of the family's fixtures, under its crate's
    /// `testdata/` (`concat!(env!("CARGO_MANIFEST_DIR"),
    /// "/testdata/dense_prediction/yolo_det")`).
    pub testdata: &'static str,
    /// The inputs' directory under the cache's `validation` data directory
    /// (`detection`): the reference's, shared by the families that run it on
    /// the same images (`timm` for every image classification family). A
    /// local cache's key: renaming it strands the inputs made under it.
    pub area: &'static str,
    /// The crate's plan binary (`detection-fixture-plan`).
    pub plan_bin: &'static str,
    /// The generator that reads the plan, from the repository's root
    /// (`validation/tools/agpl/gen_ultralytics_det_fixtures.py`).
    pub generator: &'static str,
}

/// A row's entry in a fixture plan, and its build's files, fetched.
#[derive(Debug)]
pub struct FixturePlanRow {
    /// The entry: the row, its checkpoint's path, its card's eval
    /// transform, its inputs' key and path, and its fixture's path.
    pub entry: serde_json::Map<String, serde_json::Value>,
    /// The row's build's files, in the cache.
    pub loaded: LoadedResourceSet,
}

impl PhotoFixtureLayout {
    /// The layout with its fixtures in `testdata` instead: a family's, of a
    /// crate's layout whose inputs, plan and generator its families share.
    pub const fn in_testdata(
        self,
        testdata: &'static str,
    ) -> Self {
        Self { testdata, ..self }
    }

    /// `row`'s committed fixture: `<testdata>/<segment>.safetensors`
    /// ([`segment`]).
    pub fn fixture_path(
        &self,
        row: &str,
    ) -> PathBuf {
        PathBuf::from(self.testdata).join(format!("{}.safetensors", segment(row)))
    }

    /// Where the preprocessed inputs of `key` ([`input_key`]) are kept, in
    /// `cache`'s data directory: local, never committed.
    pub fn inputs_path(
        &self,
        cache: &ResourceCache,
        key: &str,
    ) -> PathBuf {
        cache.disk().data_path(
            &["validation", self.area],
            format!("inputs-{key}.safetensors"),
        )
    }

    /// What makes the inputs, for whoever finds them missing.
    pub fn how_to_make(&self) -> String {
        format!(
            "the preprocessed inputs are made locally: run `{}`, then `{}` (the crate's docs)",
            self.plan_bin, self.generator
        )
    }

    /// The file of the preprocessed inputs of `key`, read.
    ///
    /// # Errors
    /// As [`SafetensorsFixture::try_open`], with [`how_to_make`](Self::how_to_make)
    /// as help.
    pub fn try_open_inputs(
        &self,
        cache: &ResourceCache,
        key: &str,
    ) -> BunsenResult<SafetensorsFixture> {
        SafetensorsFixture::try_open(self.inputs_path(cache, key))
            .map_err(|e| e.with_help(self.how_to_make()))
    }

    /// [`try_open_inputs`](Self::try_open_inputs), panicking on its errors.
    ///
    /// # Panics
    /// As [`try_open_inputs`](Self::try_open_inputs) errs.
    #[track_caller]
    pub fn open_inputs(
        &self,
        cache: &ResourceCache,
        key: &str,
    ) -> SafetensorsFixture {
        self.try_open_inputs(cache, key).ok_or_panic()
    }

    /// The reference's preprocessed input of each of [`PHOTOS`], in their
    /// order, from the inputs of `key`: its tensor `input_<stem>`.
    ///
    /// # Errors
    /// As [`try_open_inputs`](Self::try_open_inputs) and
    /// [`SafetensorsFixture::try_input`].
    pub fn try_read_photo_inputs(
        &self,
        cache: &ResourceCache,
        key: &str,
    ) -> BunsenResult<Vec<ReferenceInput>> {
        let file = self.try_open_inputs(cache, key)?;
        PHOTOS
            .iter()
            .map(|photo| file.try_input(&format!("input_{}", photo.stem())))
            .collect()
    }

    /// [`try_read_photo_inputs`](Self::try_read_photo_inputs), panicking on
    /// its errors.
    ///
    /// # Panics
    /// As [`try_read_photo_inputs`](Self::try_read_photo_inputs) errs.
    #[track_caller]
    pub fn read_photo_inputs(
        &self,
        cache: &ResourceCache,
        key: &str,
    ) -> Vec<ReferenceInput> {
        self.try_read_photo_inputs(cache, key).ok_or_panic()
    }

    /// `row`'s reference input of each photo on `device`, from the inputs of
    /// `key` ([`try_read_photo_inputs`](Self::try_read_photo_inputs)), each
    /// checked against its header in `photos` (a fixture's, in [`PHOTOS`]'
    /// order): its digest and its size.
    ///
    /// # Errors
    /// - As [`try_read_photo_inputs`](Self::try_read_photo_inputs).
    /// - [`Mismatch`](bunsen::errors::BunsenErrorCategory::Mismatch), with a
    ///   [`DigestMismatch`] cause, when a local input is not the fixture's; and
    ///   when its size is not the header's.
    pub fn try_photo_inputs<P: AsRef<PhotoHeader>>(
        &self,
        row: &str,
        cache: &ResourceCache,
        key: &str,
        photos: &[P],
        device: &Device,
    ) -> BunsenResult<Vec<Tensor<4>>> {
        self.try_read_photo_inputs(cache, key)?
            .into_iter()
            .zip(photos)
            .map(|(input, photo)| {
                let header = photo.as_ref();
                let what = format!("{row} {}", header.stem);
                if input.sha256 != header.input_sha256 {
                    return Err(BunsenError::from(DigestMismatch::new(
                        format!("{what}: the local input"),
                        DigestOrigin::AtRest,
                        &header.input_sha256,
                        &input.sha256,
                    ))
                    .with_help(self.how_to_make()));
                }
                if input.hw() != header.input_hw {
                    return Err(BunsenError::mismatch(format!(
                        "{what}: the local input is {:?}, the fixture's {:?}",
                        input.hw(),
                        header.input_hw
                    )));
                }
                Ok(input.to_tensor(device))
            })
            .collect()
    }

    /// [`try_photo_inputs`](Self::try_photo_inputs), panicking on its errors.
    ///
    /// # Panics
    /// As [`try_photo_inputs`](Self::try_photo_inputs) errs.
    #[track_caller]
    pub fn photo_inputs<P: AsRef<PhotoHeader>>(
        &self,
        row: &str,
        cache: &ResourceCache,
        key: &str,
        photos: &[P],
        device: &Device,
    ) -> Vec<Tensor<4>> {
        self.try_photo_inputs(row, cache, key, photos, device)
            .ok_or_panic()
    }

    /// `row`'s entry in the crate's fixture plan: its build (`resolve`'s),
    /// its files fetched into `cache`, its card read from them.
    ///
    /// # Errors
    /// As [`ResourceCache::load`] and [`ImageModelCard::try_from_build`],
    /// under a frame naming `row`; and
    /// [`Absent`](bunsen::errors::BunsenErrorCategory::Absent) when the
    /// build has no `checkpoint` file.
    pub fn try_plan_row(
        &self,
        row: &str,
        cache: &ResourceCache,
        resolve: impl FnOnce(&str, &ResourceCache) -> BuildRef,
    ) -> BunsenResult<FixturePlanRow> {
        let model = resolve(row, cache);
        let loaded = cache
            .load(&model.to_resource_set())
            .context(format!("fetch {row}"))?;
        let card =
            ImageModelCard::try_from_build(&model, &loaded).context(format!("{row}'s card"))?;
        let key = input_key(&card.transform);
        let serde_json::Value::Object(entry) = serde_json::json!({
            "row": row,
            "checkpoint": loaded.try_path("checkpoint").context(row.to_string())?,
            "transform": card.transform,
            "input_key": key,
            "inputs": self.inputs_path(cache, &key),
            "fixture": self.fixture_path(row),
        }) else {
            unreachable!("a JSON object literal")
        };
        Ok(FixturePlanRow { entry, loaded })
    }

    /// [`try_plan_row`](Self::try_plan_row), panicking on its errors.
    ///
    /// # Panics
    /// As [`try_plan_row`](Self::try_plan_row) errs.
    #[track_caller]
    pub fn plan_row(
        &self,
        row: &str,
        cache: &ResourceCache,
        resolve: impl FnOnce(&str, &ResourceCache) -> BuildRef,
    ) -> FixturePlanRow {
        self.try_plan_row(row, cache, resolve).ok_or_panic()
    }

    /// A dense crate's plan binary: each row named on the command line, or
    /// else each of `rows`, resolved by `resolve`
    /// ([`plan_row`](Self::plan_row)), its files fetched into `cache`;
    /// printed as JSON with [`PHOTOS`] for the crate's generator.
    ///
    /// # Panics
    /// As [`plan_row`](Self::plan_row) errs.
    pub fn fixture_plan_main(
        &self,
        rows: &[&str],
        cache: &ResourceCache,
        resolve: impl Fn(&str, &ResourceCache) -> BuildRef,
    ) {
        let rows: Vec<serde_json::Value> = plan_rows(rows)
            .iter()
            .map(|row| self.plan_row(row, cache, &resolve).entry.into())
            .collect();
        let plan = serde_json::json!({
            "images": plan_photos(),
            "rows": rows,
        });
        println!("{}", serde_json::to_string_pretty(&plan).expect("a plan"));
    }
}

/// [`PHOTOS`] as a fixture plan's `images` lists them: each one's stem, path
/// and SHA-256, for the generator to read and check.
pub fn plan_photos() -> Vec<serde_json::Value> {
    PHOTOS
        .iter()
        .map(|photo| {
            serde_json::json!({
                "stem": photo.stem(),
                "path": photo.path(),
                "sha256": photo.sha256,
            })
        })
        .collect()
}

/// The rows a plan binary covers: those its command line names, or else
/// `rows`, each with a committed fixture.
pub fn plan_rows(rows: &[&str]) -> Vec<String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        rows.iter().map(|r| r.to_string()).collect()
    } else {
        args
    }
}

#[cfg(test)]
mod tests {
    use bunsen::data::{
        cache::BunsenDiskCacheOptions,
        resources::ResourceCacheOptions,
    };

    use super::*;

    const FIXTURES: PhotoFixtureLayout = PhotoFixtureLayout {
        testdata: "/crate/testdata/dense_prediction/yolo_det",
        area: "detection",
        plan_bin: "detection-fixture-plan",
        generator: "validation/tools/agpl/gen_ultralytics_det_fixtures.py",
    };

    /// A row's fixture is its segment's, under the family's directory, or
    /// another's the layout is moved to.
    #[test]
    fn test_fixture_path() {
        assert_eq!(
            FIXTURES.fixture_path("ultralytics/yolo26n-seg"),
            PathBuf::from("/crate/testdata/dense_prediction/yolo_det/yolo26n_seg.safetensors")
        );
        assert_eq!(
            FIXTURES
                .in_testdata("/crate/testdata/x/y")
                .fixture_path("ultralytics/yolo26n"),
            PathBuf::from("/crate/testdata/x/y/yolo26n.safetensors")
        );
    }

    /// The inputs of a key are under the crate's area of the cache's
    /// `validation` data; missing, they say what makes them.
    #[test]
    fn test_inputs_path() {
        let root = tempfile::tempdir().unwrap();
        let cache = ResourceCache::try_new(
            ResourceCacheOptions::default()
                .with_disk(
                    BunsenDiskCacheOptions::default()
                        .with_cache_dir(Some(root.path().join("cache")))
                        .with_data_dir(Some(root.path().join("data")))
                        .without_transfer_observers(),
                )
                .with_offline(true),
        )
        .unwrap();
        let path = FIXTURES.inputs_path(&cache, "0123456789abcdef");
        assert!(
            path.ends_with("validation/detection/inputs-0123456789abcdef.safetensors"),
            "{}",
            path.display()
        );
        let e = FIXTURES
            .try_read_photo_inputs(&cache, "0123456789abcdef")
            .unwrap_err();
        assert_eq!(
            e.category(),
            bunsen::errors::BunsenErrorCategory::Absent,
            "{e:#}"
        );
        assert!(format!("{e:#}").contains("detection-fixture-plan"), "{e:#}");
    }
}
