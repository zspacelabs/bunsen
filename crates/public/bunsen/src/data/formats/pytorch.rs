//! `PyTorch` checkpoints, read through the burn-store's `PyTorch` reader.

use std::path::Path;

use burn::store::{
    ModuleStore,
    PytorchStore,
    PytorchStoreError,
    StoreTensor,
    burn_pack::Tensor as PackTensor,
    pytorch::PytorchError,
};

use crate::errors::{
    BunsenError,
    BunsenErrorKind,
    BunsenResult,
    LookupError,
    LookupProblem,
    io_error_kind,
};

/// Sorts a [`PytorchStoreError`] from reading the checkpoint at `path` by
/// what it means: a missing or forbidden file is a
/// [`Lookup`](BunsenErrorKind::Lookup), another failure to read it is by
/// its `io::ErrorKind`, and the rest is a file that is not the checkpoint
/// it should be, [`InvalidResource`](BunsenErrorKind::InvalidResource).
pub fn pytorch_store_error(path: &Path) -> impl FnOnce(PytorchStoreError) -> BunsenError + '_ {
    move |error| {
        let kind = match &error {
            PytorchStoreError::Io(io) | PytorchStoreError::Reader(PytorchError::Io(io)) => {
                io_error_kind(io)
            }
            _ => BunsenErrorKind::InvalidResource,
        };
        if kind == BunsenErrorKind::Lookup {
            let problem = match &error {
                PytorchStoreError::Io(io) | PytorchStoreError::Reader(PytorchError::Io(io))
                    if io.kind() == std::io::ErrorKind::PermissionDenied =>
                {
                    LookupProblem::Denied
                }
                _ => LookupProblem::Missing,
            };
            BunsenError::lookup(LookupError::path(path, problem).with_source(error))
        } else {
            BunsenError::from_cause(kind, error).context(path.display())
        }
    }
}

/// Every tensor of the `PyTorch` state dict at `path`, under its own name:
/// a stack's indices as the checkpoint numbers them, never renumbered. Each
/// tensor keeps the dtype the file stores it in.
///
/// # Errors
/// As [`pytorch_store_error`] sorts them: a missing or forbidden file is a
/// [`Lookup`](BunsenErrorKind::Lookup); a file that is not a `PyTorch`
/// checkpoint, an [`InvalidResource`](BunsenErrorKind::InvalidResource) with
/// the [`PytorchStoreError`] as its cause.
pub fn read_pytorch_tensors(path: &Path) -> BunsenResult<Vec<PackTensor>> {
    read_tensors(PytorchStore::from_file(path.to_path_buf()), path)
}

/// Every tensor of the `PyTorch` state dict under the top-level `key` of
/// the pickle at `path` (a training checkpoint's `"model"` or
/// `"state_dict"`), under its own name, as [`read_pytorch_tensors`] reads
/// them. A pickled module under `key` reads as its state dict.
///
/// # Errors
/// As [`read_pytorch_tensors`]; a pickle with no `key`, or with something
/// other than tensors under it, is an
/// [`InvalidResource`](BunsenErrorKind::InvalidResource).
pub fn read_pytorch_tensors_under(
    path: &Path,
    key: &str,
) -> BunsenResult<Vec<PackTensor>> {
    read_tensors(
        PytorchStore::from_file(path.to_path_buf()).with_top_level_key(key),
        path,
    )
}

/// The tensors `store` reads from `path`, its indices as stored.
fn read_tensors(
    store: PytorchStore,
    path: &Path,
) -> BunsenResult<Vec<PackTensor>> {
    Ok(store
        .map_indices_contiguous(false)
        .get_all_tensors()
        .map_err(pytorch_store_error(path))?
        .values()
        .cloned()
        .map(StoreTensor::into_pack)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errors::testing::ErrorMatcher;

    /// Reading a checkpoint that is not there is a `Lookup`.
    #[test]
    fn test_missing_checkpoint_is_a_lookup() {
        let dir = tempfile::tempdir().unwrap();
        let err = read_pytorch_tensors(&dir.path().join("absent.pt")).unwrap_err();
        ErrorMatcher::lookup().assert(&err);
    }

    /// Reading a file that is neither a zip nor a pickle is an
    /// `InvalidResource`.
    #[test]
    fn test_not_a_checkpoint_is_an_invalid_resource() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("junk.pt");
        std::fs::write(&path, b"not a zip, not a pickle").unwrap();
        let err = read_pytorch_tensors(&path).unwrap_err();
        ErrorMatcher::invalid_resource().assert(&err);
    }
}
