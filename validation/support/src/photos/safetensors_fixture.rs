//! A safetensors file read whole, and the reference's input it holds.

use std::path::{
    Path,
    PathBuf,
};

use bunsen::errors::{
    BunsenError,
    BunsenErrorCategory,
    BunsenResult,
    WithOkOrPanic,
    sys_at,
};
use bunsen_fetch::sha256_of_bytes;
use burn::{
    Tensor,
    tensor::{
        Device,
        TensorData,
    },
};
use safetensors::{
    Dtype,
    SafeTensors,
    tensor::{
        Metadata,
        TensorInfo,
    },
};

/// The length of a safetensors file's header-length prefix.
const HEADER_LEN_BYTES: usize = 8;

/// A safetensors file, read whole: a validation crate's committed fixture,
/// or the reference's preprocessed inputs in the local cache.
///
/// Its tensors are read by name: as `f32` values with their shape
/// ([`f32`](Self::f32)), as indices ([`indices`](Self::indices)), as the
/// raw bytes of a dtype ([`raw`](Self::raw)), or as a reference's
/// preprocessed input ([`input`](Self::input)). Its `__metadata__` entries
/// are read by key ([`metadata`](Self::metadata)), each parsed as JSON, or
/// taken as a string where it is not JSON. Each read has a `try_` twin that
/// returns the error the other panics with: a tensor or an entry that is
/// not there, or not of its kind, is
/// [`Malformed`](BunsenErrorCategory::Malformed), as is a file that is not
/// safetensors.
#[derive(Clone)]
pub struct SafetensorsFixture {
    path: PathBuf,
    bytes: Vec<u8>,
    header_len: usize,
    header: Metadata,
}

impl core::fmt::Debug for SafetensorsFixture {
    fn fmt(
        &self,
        f: &mut core::fmt::Formatter<'_>,
    ) -> core::fmt::Result {
        f.debug_struct("SafetensorsFixture")
            .field("path", &self.path)
            .field("bytes", &self.bytes.len())
            .finish_non_exhaustive()
    }
}

impl SafetensorsFixture {
    /// Reads the file at `path`.
    ///
    /// # Errors
    /// - [`Absent`](BunsenErrorCategory::Absent) when there is no file, and
    ///   another category of [`sys_at`]'s when it does not read.
    /// - [`Malformed`](BunsenErrorCategory::Malformed) when it is not a
    ///   safetensors file.
    pub fn try_open(path: impl AsRef<Path>) -> BunsenResult<Self> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).map_err(sys_at("read", path))?;
        Self::try_from_bytes(path, bytes)
    }

    /// [`try_open`](Self::try_open), panicking on its errors.
    ///
    /// # Panics
    /// As [`try_open`](Self::try_open) errs.
    #[track_caller]
    pub fn open(path: impl AsRef<Path>) -> Self {
        Self::try_open(path).ok_or_panic()
    }

    /// A safetensors file's `bytes`, named by `path` in its errors.
    ///
    /// # Errors
    /// [`Malformed`](BunsenErrorCategory::Malformed) when `bytes` are not a
    /// safetensors file.
    pub fn try_from_bytes(
        path: impl Into<PathBuf>,
        bytes: Vec<u8>,
    ) -> BunsenResult<Self> {
        let path = path.into();
        let (header_len, header) = SafeTensors::read_metadata(&bytes).map_err(|e| {
            BunsenError::from_cause(BunsenErrorCategory::Malformed, e)
                .context(format!("read {}", path.display()))
        })?;
        Ok(Self {
            path,
            bytes,
            header_len,
            header,
        })
    }

    /// The file's path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// A [`Malformed`](BunsenErrorCategory::Malformed) error about the file:
    /// its path, then `message`.
    fn malformed(
        &self,
        message: impl core::fmt::Display,
    ) -> BunsenError {
        BunsenError::malformed(format!("{}: {message}", self.path.display()))
    }

    /// Whether the file has a tensor `name`.
    pub fn has(
        &self,
        name: &str,
    ) -> bool {
        self.header.info(name).is_some()
    }

    /// Tensor `name`'s header entry and bytes.
    fn try_tensor(
        &self,
        name: &str,
    ) -> BunsenResult<(&TensorInfo, &[u8])> {
        let info = self
            .header
            .info(name)
            .ok_or_else(|| self.malformed(format!("no tensor {name}")))?;
        let start = HEADER_LEN_BYTES + self.header_len;
        let (begin, end) = info.data_offsets;
        Ok((info, &self.bytes[start + begin..start + end]))
    }

    /// Tensor `name`'s raw bytes, which must be of `dtype`.
    ///
    /// # Errors
    /// [`Malformed`](BunsenErrorCategory::Malformed) when there is no tensor
    /// `name`, or it is not of `dtype`.
    pub fn try_raw(
        &self,
        name: &str,
        dtype: Dtype,
    ) -> BunsenResult<&[u8]> {
        let (info, data) = self.try_tensor(name)?;
        if info.dtype != dtype {
            return Err(self.malformed(format!("{name} is {:?}, not {dtype:?}", info.dtype)));
        }
        Ok(data)
    }

    /// [`try_raw`](Self::try_raw), panicking on its errors.
    ///
    /// # Panics
    /// As [`try_raw`](Self::try_raw) errs.
    #[track_caller]
    pub fn raw(
        &self,
        name: &str,
        dtype: Dtype,
    ) -> &[u8] {
        self.try_raw(name, dtype).ok_or_panic()
    }

    /// Float32 tensor `name`'s values, and its shape.
    ///
    /// # Errors
    /// As [`try_raw`](Self::try_raw), for [`Dtype::F32`].
    pub fn try_f32(
        &self,
        name: &str,
    ) -> BunsenResult<(Vec<f32>, Vec<usize>)> {
        let data = self.try_raw(name, Dtype::F32)?;
        let values = data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let (info, _) = self.try_tensor(name)?;
        Ok((values, info.shape.clone()))
    }

    /// [`try_f32`](Self::try_f32), panicking on its errors.
    ///
    /// # Panics
    /// As [`try_f32`](Self::try_f32) errs.
    #[track_caller]
    pub fn f32(
        &self,
        name: &str,
    ) -> (Vec<f32>, Vec<usize>) {
        self.try_f32(name).ok_or_panic()
    }

    /// Int64 tensor `name`'s values, as indices.
    ///
    /// # Errors
    /// As [`try_raw`](Self::try_raw), for [`Dtype::I64`]; and
    /// [`Malformed`](BunsenErrorCategory::Malformed) for a value that is not
    /// an index (a negative one).
    pub fn try_indices(
        &self,
        name: &str,
    ) -> BunsenResult<Vec<usize>> {
        self.try_raw(name, Dtype::I64)?
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| {
                let value = i64::from_le_bytes(*b);
                usize::try_from(value)
                    .map_err(|_| self.malformed(format!("{name}: {value} is not an index")))
            })
            .collect()
    }

    /// [`try_indices`](Self::try_indices), panicking on its errors.
    ///
    /// # Panics
    /// As [`try_indices`](Self::try_indices) errs.
    #[track_caller]
    pub fn indices(
        &self,
        name: &str,
    ) -> Vec<usize> {
        self.try_indices(name).ok_or_panic()
    }

    /// Tensor `name` as the reference's preprocessed input: a float32
    /// `[batch, channels, height, width]` tensor, and the SHA-256 of its
    /// bytes as the file holds them.
    ///
    /// # Errors
    /// As [`try_f32`](Self::try_f32); and
    /// [`Malformed`](BunsenErrorCategory::Malformed) for a tensor that is
    /// not 4D.
    pub fn try_input(
        &self,
        name: &str,
    ) -> BunsenResult<ReferenceInput> {
        let (values, shape) = self.try_f32(name)?;
        let shape: [usize; 4] = shape
            .try_into()
            .map_err(|shape| self.malformed(format!("{name} is {shape:?}, not a 4D input")))?;
        let (_, data) = self.try_tensor(name)?;
        Ok(ReferenceInput {
            values,
            shape,
            sha256: sha256_of_bytes(data),
        })
    }

    /// [`try_input`](Self::try_input), panicking on its errors.
    ///
    /// # Panics
    /// As [`try_input`](Self::try_input) errs.
    #[track_caller]
    pub fn input(
        &self,
        name: &str,
    ) -> ReferenceInput {
        self.try_input(name).ok_or_panic()
    }

    /// Whether the file's `__metadata__` has the entry `key`.
    pub fn has_metadata(
        &self,
        key: &str,
    ) -> bool {
        self.header
            .metadata()
            .as_ref()
            .is_some_and(|m| m.contains_key(key))
    }

    /// The file's `__metadata__` entry `key`, parsed as JSON; or, where the
    /// entry is not JSON, read as a JSON string (a row name, a digest).
    ///
    /// # Errors
    /// [`Malformed`](BunsenErrorCategory::Malformed) when there is no entry
    /// `key`, or it is not a `T`.
    pub fn try_metadata<T: serde::de::DeserializeOwned>(
        &self,
        key: &str,
    ) -> BunsenResult<T> {
        let value = self
            .header
            .metadata()
            .as_ref()
            .and_then(|m| m.get(key).cloned())
            .ok_or_else(|| self.malformed(format!("no metadata {key}")))?;
        serde_json::from_str(&value)
            .or_else(|_| serde_json::from_value(serde_json::Value::String(value)))
            .map_err(|e| self.malformed(format!("{key}: {e}")))
    }

    /// [`try_metadata`](Self::try_metadata), panicking on its errors.
    ///
    /// # Panics
    /// As [`try_metadata`](Self::try_metadata) errs.
    #[track_caller]
    pub fn metadata<T: serde::de::DeserializeOwned>(
        &self,
        key: &str,
    ) -> T {
        self.try_metadata(key).ok_or_panic()
    }

    /// Checks that the file is `row`'s fixture: its `row` entry is `row`.
    ///
    /// # Errors
    /// - As [`try_metadata`](Self::try_metadata), for the entry.
    /// - [`Mismatch`](BunsenErrorCategory::Mismatch) when it names another row.
    pub fn check_row(
        &self,
        row: &str,
    ) -> BunsenResult<()> {
        let stated: String = self.try_metadata("row")?;
        if stated != row {
            return Err(BunsenError::mismatch(format!(
                "{}: the fixture of {stated}, not {row}",
                self.path.display()
            )));
        }
        Ok(())
    }

    /// [`check_row`](Self::check_row), panicking on its errors.
    ///
    /// # Panics
    /// As [`check_row`](Self::check_row) errs.
    #[track_caller]
    pub fn assert_row(
        &self,
        row: &str,
    ) {
        self.check_row(row).ok_or_panic()
    }
}

/// The reference's preprocessed input of an image, or of a batch of them:
/// its `[batch, channels, height, width]` float32 values, and the SHA-256 of
/// their bytes as its file holds them, which a fixture pins.
#[derive(Debug, Clone, PartialEq)]
pub struct ReferenceInput {
    /// The values, row-major.
    pub values: Vec<f32>,
    /// The shape.
    pub shape: [usize; 4],
    /// The SHA-256 of the values' float32 bytes.
    pub sha256: String,
}

impl ReferenceInput {
    /// The input as a tensor on `device`.
    pub fn to_tensor(
        &self,
        device: &Device,
    ) -> Tensor<4> {
        Tensor::from_data(TensorData::new(self.values.clone(), self.shape), device)
    }

    /// The input's `[height, width]`.
    pub fn hw(&self) -> [usize; 2] {
        [self.shape[2], self.shape[3]]
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use bunsen::{
        errors::BunsenErrorCategory,
        support::testing::{
            cpu_device,
            tensor_to_vec_as,
        },
    };
    use safetensors::tensor::TensorView;

    use super::*;

    /// A fixture of an f32 tensor `x`, an i64 tensor `i`, a u8 tensor `b`
    /// and a 4D f32 tensor `input`, with the metadata entries `row` (a
    /// string, not JSON), `hw` (JSON) and `names` (a JSON list).
    fn fixture() -> SafetensorsFixture {
        let x: Vec<u8> = [1.5f32, -2.0, 0.25]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let i: Vec<u8> = [3i64, 0, 7].iter().flat_map(|v| v.to_le_bytes()).collect();
        let input: Vec<u8> = (0..12)
            .flat_map(|v| (v as f32 / 4.0).to_le_bytes())
            .collect();
        let b = [0x80u8, 0x01];
        let bytes = safetensors::serialize(
            [
                ("x", TensorView::new(Dtype::F32, vec![3], &x).unwrap()),
                ("i", TensorView::new(Dtype::I64, vec![3], &i).unwrap()),
                ("b", TensorView::new(Dtype::U8, vec![2], &b).unwrap()),
                (
                    "input",
                    TensorView::new(Dtype::F32, vec![1, 3, 2, 2], &input).unwrap(),
                ),
            ],
            Some(HashMap::from([
                ("row".to_string(), "org/model-1.0".to_string()),
                ("hw".to_string(), "[2, 3]".to_string()),
                ("names".to_string(), r#"["a", "b"]"#.to_string()),
            ])),
        )
        .unwrap();
        SafetensorsFixture::try_from_bytes("fixture.safetensors", bytes).unwrap()
    }

    /// Each kind of tensor reads back as written.
    #[test]
    fn test_reads_tensors() {
        let f = fixture();
        assert_eq!(f.f32("x"), (vec![1.5, -2.0, 0.25], vec![3]));
        assert_eq!(f.indices("i"), [3, 0, 7]);
        assert_eq!(f.raw("b", Dtype::U8), [0x80, 0x01]);
        assert!(f.has("x"));
        assert!(!f.has("y"));
    }

    /// An input is its values, its shape and the digest of its bytes; as a
    /// tensor, the same values.
    #[test]
    fn test_reads_an_input() {
        let f = fixture();
        let input = f.input("input");
        assert_eq!(input.shape, [1, 3, 2, 2]);
        assert_eq!(input.hw(), [2, 2]);
        assert_eq!(
            input.sha256,
            sha256_of_bytes(f.raw("input", Dtype::F32)),
            "the digest of the bytes as held"
        );
        let tensor = input.to_tensor(&cpu_device());
        assert_eq!(tensor.dims(), [1, 3, 2, 2]);
        assert_eq!(
            tensor_to_vec_as::<f32, _>(&tensor),
            input.values,
            "the tensor holds the values"
        );
        assert_eq!(
            f.try_input("x").unwrap_err().category(),
            BunsenErrorCategory::Malformed,
            "a 1D tensor is not an input"
        );
    }

    /// A metadata entry parses as JSON, or reads as a string where it is
    /// not JSON.
    #[test]
    fn test_reads_metadata() {
        let f = fixture();
        assert_eq!(f.metadata::<String>("row"), "org/model-1.0");
        assert_eq!(f.metadata::<[usize; 2]>("hw"), [2, 3]);
        assert_eq!(f.metadata::<Vec<String>>("names"), ["a", "b"]);
        assert!(f.has_metadata("hw"));
        assert!(!f.has_metadata("modes"));
        f.assert_row("org/model-1.0");
        assert_eq!(
            f.check_row("org/model-2.0").unwrap_err().category(),
            BunsenErrorCategory::Mismatch
        );
    }

    /// A tensor or entry that is not there, or not of its kind, is
    /// malformed; a missing file is absent.
    #[test]
    fn test_errors() {
        let f = fixture();
        for e in [
            f.try_f32("y").unwrap_err(),
            f.try_f32("i").unwrap_err(),
            f.try_indices("x").unwrap_err(),
            f.try_raw("b", Dtype::I8).unwrap_err(),
            f.try_metadata::<String>("modes").unwrap_err(),
            f.try_metadata::<usize>("names").unwrap_err(),
            SafetensorsFixture::try_from_bytes("x", vec![1, 2, 3]).unwrap_err(),
        ] {
            assert_eq!(e.category(), BunsenErrorCategory::Malformed, "{e}");
        }
        assert!(
            f.try_f32("y")
                .unwrap_err()
                .to_string()
                .contains("fixture.safetensors")
        );
        assert_eq!(
            SafetensorsFixture::try_open("/no/such/fixture.safetensors")
                .unwrap_err()
                .category(),
            BunsenErrorCategory::Absent
        );
    }
}
