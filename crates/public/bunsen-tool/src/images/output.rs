//! What the image run commands share: their flags beside `--model`
//! ([`ImagesModelArgs`], and with the image files [`ImagesRunArgs`]), and the
//! files they write (PNGs, f32 safetensors, an output directory of one file
//! per image).

use std::{
    collections::{
        BTreeSet,
        HashMap,
    },
    marker::PhantomData,
    path::{
        Path,
        PathBuf,
    },
};

use bunsen::errors::{
    BunsenBlame,
    BunsenError,
    BunsenErrorCategory,
    BunsenResult,
    ForeignResultExt,
    sys_at,
};
use bunsen_app::{
    logging::{
        LevelFilter,
        LogPolicy,
    },
    run::{
        ModelRun,
        ModelRunArgs,
    },
};
use safetensors::{
    Dtype,
    tensor::TensorView,
};

use crate::{
    images::ImagesTaskKind,
    support::{
        ChooseArgs,
        FamilyParser,
        ModelTask,
        hides_family,
    },
};

/// An image model's run flags, for `#[command(flatten)]`: the run's, and
/// the model's choice among task `T`'s kits. A run's inputs are its own
/// ([`ImagesRunArgs`]'s image files, `video depth run`'s frames).
#[derive(clap::Args, Debug)]
pub struct ImagesModelArgs<T: ImagesTaskKind> {
    /// Logging, the cache, the device and the load floor.
    #[clap(flatten)]
    pub run: ModelRunArgs,

    /// The checkpoint, chosen among the task's builds by `--model` and
    /// `--select`; the task's default when nothing is named.
    #[clap(flatten)]
    pub choose: ChooseArgs,

    /// The kit the checkpoint is chosen among; every kit's when omitted.
    ///
    /// Its default checkpoint when nothing is named.
    #[arg(long, value_parser = FamilyParser::<T>::new(), hide = hides_family::<T>())]
    pub family: Option<&'static str>,

    #[clap(skip)]
    task: PhantomData<T>,
}

/// An image run's flags, for `#[command(flatten)]`: the model's
/// ([`ImagesModelArgs`]), and the image files.
#[derive(clap::Args, Debug)]
pub struct ImagesRunArgs<T: ImagesTaskKind> {
    /// The run and the model's choice.
    #[clap(flatten)]
    pub model: ImagesModelArgs<T>,

    /// The image files (JPEG, PNG or GIF).
    pub images: Vec<PathBuf>,
}

/// What an image run loads with: the run, and the model chosen.
pub struct ImagesRun {
    /// The cache, the device and the load policy.
    pub run: ModelRun,

    /// The chosen checkpoint's lookup expression.
    pub model: String,
}

impl<T: ImagesTaskKind> ImagesModelArgs<T> {
    /// Starts the run: logging at `Warn`; `--select-help` and `--model list`
    /// answered over the task's menu ([`ModelTask::menu`]), `--family`'s kit's
    /// or every kit's, `None` when they were; else the cache and the device,
    /// and the model the flags choose, held to the device.
    ///
    /// # Errors
    /// [`Constraint`](bunsen::errors::BunsenErrorCategory::Constraint)/[`User`](bunsen::errors::BunsenBlame::User)
    /// for a run with no `inputs`, its message `none`; as
    /// [`ImagesModelArgs::start_checked`].
    pub fn start(
        &self,
        inputs: &[PathBuf],
        none: &'static str,
    ) -> BunsenResult<Option<ImagesRun>> {
        self.start_checked(|| {
            if inputs.is_empty() {
                return Err(BunsenError::constraint(none).with_blame(BunsenBlame::User));
            }
            Ok(())
        })
    }

    /// Starts the run as [`start`](Self::start) does, the run's own `check`
    /// of its flags and inputs in place of its inputs': after `--select-help`
    /// and `--model list` are answered, before the device opens.
    ///
    /// # Errors
    /// `check`'s; as [`ModelRunArgs::open`] and [`ChooseArgs::choose`].
    pub fn start_checked(
        &self,
        check: impl FnOnce() -> BunsenResult<()>,
    ) -> BunsenResult<Option<ImagesRun>> {
        self.run
            .try_init_logging(LogPolicy::new(LevelFilter::Warn, LevelFilter::Warn))?;
        if self.choose.answer_early_on(
            || T::menu(self.family),
            &self.run.device,
            self.run.load_policy(),
            &[],
        )? {
            return Ok(None);
        }
        check()?;
        let run = self.run.open()?;
        let fit = self.choose.fit(&run.device, run.policy);
        let model = self.choose.choose(T::menu(self.family)?, &[], fit)?.spec;
        Ok(Some(ImagesRun { run, model }))
    }
}

impl<T: ImagesTaskKind> ImagesRunArgs<T> {
    /// Starts the run on the image files ([`ImagesModelArgs::start`]).
    ///
    /// # Errors
    /// As [`ImagesModelArgs::start`]: a run with no image file is a
    /// [`Constraint`](bunsen::errors::BunsenErrorCategory::Constraint)/[`User`](bunsen::errors::BunsenBlame::User).
    pub fn start(&self) -> BunsenResult<Option<ImagesRun>> {
        self.model.start(&self.images, "no image file to run on")
    }
}

/// An image's name in the files written for it: its file stem (`image`
/// without one).
pub fn image_stem(image: &Path) -> String {
    image
        .file_stem()
        .map_or_else(|| "image".to_string(), |s| s.to_string_lossy().into_owned())
}

/// The directory a run writes each image's files in, as
/// `{image stem}{suffix}`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutputDir {
    /// The directory.
    pub dir: PathBuf,
}

impl OutputDir {
    /// `dir`, made if missing, for `images`' `what` (`map files`); `None`
    /// without a `dir`.
    ///
    /// # Errors
    /// [`Constraint`](bunsen::errors::BunsenErrorCategory::Constraint)/[`User`](bunsen::errors::BunsenBlame::User)
    /// for two images of one file stem, whose files would collide; the
    /// directory's creation.
    pub fn try_open(
        dir: Option<&Path>,
        images: &[PathBuf],
        what: &str,
    ) -> BunsenResult<Option<OutputDir>> {
        let Some(dir) = dir else {
            return Ok(None);
        };
        let mut stems = BTreeSet::new();
        for image in images {
            let stem = image_stem(image);
            if !stems.insert(stem.clone()) {
                return Err(BunsenError::constraint(format!(
                    "two images are named {stem:?}: their {what} in {} would collide",
                    dir.display()
                ))
                .with_blame(BunsenBlame::User));
            }
        }
        std::fs::create_dir_all(dir).map_err(sys_at("create", dir))?;
        Ok(Some(OutputDir {
            dir: dir.to_path_buf(),
        }))
    }

    /// The file `{image stem}{suffix}` in the directory.
    pub fn file(
        &self,
        image: &Path,
        suffix: &str,
    ) -> PathBuf {
        self.dir.join(format!("{}{suffix}", image_stem(image)))
    }
}

/// Encodes `image` as a PNG and writes it at `path`.
///
/// # Errors
/// [`Invariant`](bunsen::errors::BunsenErrorCategory::Invariant) when the image
/// doesn't encode; the write's failure.
pub fn write_png(
    image: impl Into<image::DynamicImage>,
    path: &Path,
) -> BunsenResult<()> {
    let mut png = Vec::new();
    image
        .into()
        .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
        .or_category_with(BunsenErrorCategory::Invariant, || {
            format!("encoding {}", path.display())
        })?;
    std::fs::write(path, png).map_err(sys_at("write", path))
}

/// Writes one f32 tensor, `name` of `shape`, at `path` as safetensors, with
/// `metadata`.
///
/// # Errors
/// [`Invariant`](bunsen::errors::BunsenErrorCategory::Invariant) when `values`
/// is not `shape`'s; the write's failure.
pub fn write_f32_safetensors(
    path: &Path,
    name: &str,
    shape: Vec<usize>,
    values: &[f32],
    metadata: &[(&str, String)],
) -> BunsenResult<()> {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let view = TensorView::new(Dtype::F32, shape, &bytes)
        .or_category_with(BunsenErrorCategory::Invariant, || {
            format!("{name}: a safetensors tensor view")
        })?;
    let metadata: HashMap<String, String> = metadata
        .iter()
        .map(|(key, value)| (key.to_string(), value.clone()))
        .collect();
    let file = safetensors::serialize([(name, view)], Some(metadata))
        .or_category_with(BunsenErrorCategory::Invariant, || {
            format!("{name}: serializing as safetensors")
        })?;
    std::fs::write(path, file).map_err(sys_at("write", path))
}

#[cfg(test)]
mod tests {
    use bunsen::errors::testing::ErrorMatcher;

    use super::*;

    /// The directory is made; each image's file is its stem and the suffix;
    /// two images of one stem are refused.
    #[test]
    fn test_output_dir() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("maps");
        let images = [PathBuf::from("a/cat.jpg"), PathBuf::from("b/dog.png")];
        assert_eq!(
            OutputDir::try_open(None, &images, "map files").unwrap(),
            None
        );
        let out = OutputDir::try_open(Some(&dir), &images, "map files")
            .unwrap()
            .unwrap();
        assert!(dir.is_dir());
        assert_eq!(
            out.file(&images[0], ".depth.png"),
            dir.join("cat.depth.png")
        );
        ErrorMatcher::constraint()
            .message_contains("their map files in")
            .assert_err(&OutputDir::try_open(
                Some(&dir),
                &[PathBuf::from("a/cat.jpg"), PathBuf::from("b/cat.png")],
                "map files",
            ));
    }

    /// The tensor reads back with its shape, values and metadata.
    #[test]
    fn test_write_f32_safetensors() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("t.safetensors");
        write_f32_safetensors(
            &path,
            "depth",
            vec![2, 2],
            &[1.0, 2.0, 3.0, 4.0],
            &[("unit", "m".into())],
        )
        .unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let (_, header) = safetensors::SafeTensors::read_metadata(&bytes).unwrap();
        assert_eq!(header.metadata().as_ref().unwrap()["unit"], "m");
        let tensors = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        let depth = tensors.tensor("depth").unwrap();
        assert_eq!(depth.shape(), [2, 2]);
        assert_eq!(depth.dtype(), Dtype::F32);
        assert_eq!(depth.data().len(), 16);
        assert!(write_f32_safetensors(&path, "depth", vec![3], &[1.0], &[]).is_err());
    }
}
