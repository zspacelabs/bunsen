//! Named changes to a checkpoint's tensors as they load.

use alloc::{
    fmt,
    string::{
        String,
        ToString,
    },
    sync::Arc,
    vec::Vec,
};

#[cfg(feature = "store")]
use burn::store::{
    bridge,
    burn_pack::Tensor as PackTensor,
};
use burn::tensor::{
    DType,
    TensorData,
};

use crate::burner::tensor::{
    permute_data,
    reshape_data,
    split_rows_data,
};

/// A change to a tensor's data as it loads: a permute or reshape on the
/// host, applied before the store's own adapter (burn-store's
/// `PyTorchToBurnAdapter`).
pub type TensorTransform = Arc<dyn Fn(TensorData) -> TensorData + Send + Sync>;

/// What a [`TensorTransform`] makes of a tensor's dtype and shape: the
/// change declared, so a tensor can be changed without being read (a
/// deferred load, a check of a checkpoint's header alone).
pub type TensorMetaTransform = Arc<dyn Fn(DType, Vec<usize>) -> (DType, Vec<usize>) + Send + Sync>;

/// A named change to a checkpoint tensor's data as it loads, which a
/// [`Rekey`](super::Rekey) applies to the paths it
/// [`transform`](super::Rekey::transform)s.
///
/// The named constructors are what checkpoints ask for; each says what it
/// does to the data, and a [`RekeyPlan`](super::RekeyPlan) reports it by
/// that name. [`new`](Self::new) names a change of a block's own.
///
/// Each also declares what it makes of a tensor's dtype and shape
/// ([`meta`](Self::meta)), so a load defers it ([`defer`](Self::defer)) and a
/// checkpoint's header alone can be checked against a module. A tensor whose
/// change does not give what it declared fails as its data is drawn.
#[derive(Clone)]
pub struct TensorLoadTransform {
    name: String,
    f: TensorTransform,
    meta: TensorMetaTransform,
}

impl fmt::Debug for TensorLoadTransform {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        f.debug_tuple("TensorLoadTransform")
            .field(&self.name)
            .finish()
    }
}

/// `data`'s values as f32, with its shape.
fn f32_values(data: TensorData) -> (Vec<f32>, Vec<usize>) {
    let shape = data.shape().as_slice().to_vec();
    let values = data
        .convert::<f32>()
        .try_into_vec::<f32>()
        .expect("float values");
    (values, shape)
}

impl TensorLoadTransform {
    /// A load transform named `name` that changes the data by `f`, keeping
    /// its dtype and shape; [`with_meta`](Self::with_meta) declares a change
    /// to either.
    pub fn new(
        name: impl Into<String>,
        f: impl Fn(TensorData) -> TensorData + Send + Sync + 'static,
    ) -> Self {
        Self {
            name: name.into(),
            f: Arc::new(f),
            meta: Arc::new(|dtype, shape| (dtype, shape)),
        }
    }

    /// This change, declared to make `meta` of a tensor's dtype and shape.
    pub fn with_meta(
        self,
        meta: impl Fn(DType, Vec<usize>) -> (DType, Vec<usize>) + Send + Sync + 'static,
    ) -> Self {
        Self {
            meta: Arc::new(meta),
            ..self
        }
    }

    /// The dtype and shape this change makes of a tensor's `dtype` and
    /// `shape`.
    pub fn meta(
        &self,
        dtype: DType,
        shape: Vec<usize>,
    ) -> (DType, Vec<usize>) {
        (self.meta)(dtype, shape)
    }

    /// `tensor`, named `name` and changed, its data still unread: read and
    /// changed as it is drawn, its dtype and shape the declared
    /// [`meta`](Self::meta).
    #[cfg(feature = "store")]
    pub fn defer(
        &self,
        tensor: PackTensor,
        name: String,
    ) -> PackTensor {
        let (dtype, shape) = self.meta(tensor.dtype, tensor.shape.iter().copied().collect());
        let f = self.f.clone();
        bridge::map_data(
            tensor,
            name,
            dtype,
            burn::tensor::Shape::from(shape),
            move |data| f(data),
        )
    }

    /// What it is called in a report.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The change, as a function.
    pub fn transform(&self) -> TensorTransform {
        self.f.clone()
    }

    /// `data`, changed.
    pub fn apply(
        &self,
        data: TensorData,
    ) -> TensorData {
        (self.f)(data)
    }

    /// This change, then `next`'s.
    pub fn then(
        self,
        next: TensorLoadTransform,
    ) -> Self {
        let (a, b) = (self.f, next.f);
        let (ma, mb) = (self.meta, next.meta);
        Self {
            name: format!("{} then {}", self.name, next.name),
            f: Arc::new(move |data| b(a(data))),
            meta: Arc::new(move |dtype, shape| {
                let (dtype, shape) = ma(dtype, shape);
                mb(dtype, shape)
            }),
        }
    }

    /// `w → 1 + w`, in f32: a norm gain stored about zero and applied as
    /// `1 + w` (Gemma's, Qwen3.5's), for a norm that applies its gain as
    /// stored. The result is f32 whatever the stored dtype, so a bf16 `w`
    /// folds exactly; the loader then casts it to the parameter's dtype.
    pub fn zero_centered_gain() -> Self {
        Self::new("zero_centered_gain", |data| {
            let (values, shape) = f32_values(data);
            TensorData::new(values.into_iter().map(|w| 1.0 + w).collect(), shape)
        })
        .with_meta(|_, shape| (DType::F32, shape))
    }

    /// `w → k · w`, in f32.
    pub fn scale(k: f64) -> Self {
        Self::new(format!("scale({k})"), move |data| {
            let (values, shape) = f32_values(data);
            TensorData::new(
                values
                    .into_iter()
                    .map(|w| (f64::from(w) * k) as f32)
                    .collect(),
                shape,
            )
        })
        .with_meta(|_, shape| (DType::F32, shape))
    }

    /// The same values in `shape`: a tensor stored with unit axes a module
    /// does without (`[1, H, 1]` for `[H]`), or one part of a stacked tensor
    /// (`[1, R, C]` for `[R, C]`).
    ///
    /// # Panics
    /// When loading a tensor whose element count is not `shape`'s.
    pub fn reshape(shape: impl Into<Vec<usize>>) -> Self {
        let shape = shape.into();
        let declared = shape.clone();
        Self::new(format!("reshape({shape:?})"), move |data| {
            assert_eq!(
                data.shape().num_elements(),
                shape.iter().product::<usize>(),
                "{:?} does not reshape to {shape:?}",
                data.shape().as_slice()
            );
            reshape_data(data, shape.clone())
        })
        .with_meta(move |dtype, _| (dtype, declared.clone()))
    }

    /// A matrix's transpose: `[a, b]` to `[b, a]`.
    pub fn transpose() -> Self {
        Self::new("transpose", |data| permute_data(data, &[1, 0]))
            .with_meta(|dtype, shape| (dtype, shape.into_iter().rev().collect()))
    }

    /// The axes reordered: axis `i` of the result is axis `order[i]` of the
    /// stored tensor. A convolution stored channels-last (MLX's `[O, K, I]`)
    /// loads as burn's `[O, I, K]` by `permute([0, 2, 1])`.
    ///
    /// # Panics
    /// When loading a tensor whose rank is not `order`'s length, or when
    /// `order` is not a permutation of its axes.
    pub fn permute(order: impl Into<Vec<usize>>) -> Self {
        let order = order.into();
        let declared = order.clone();
        Self::new(format!("permute({order:?})"), move |data| {
            permute_data(data, &order)
        })
        .with_meta(move |dtype, shape| {
            let permuted = declared
                .iter()
                .map(|&axis| shape.get(axis).copied().unwrap_or(0))
                .collect();
            (dtype, permuted)
        })
    }

    /// The same values in one axis: a vector stored with unit axes a module
    /// does without (`[1, 1, C]` for `[C]`), whatever its length.
    pub fn flatten() -> Self {
        Self::new("flatten", |data| {
            let n = data.shape().num_elements();
            reshape_data(data, vec![n])
        })
        .with_meta(|dtype, shape| (dtype, vec![shape.iter().product()]))
    }

    /// A `[rows, a · b]` matrix whose columns are in `(a, b)` order, with them
    /// in `(b, a)` order: a projection whose input a checkpoint flattens the
    /// other way round from the block (channels and frequencies, frames and
    /// features).
    pub fn regroup_columns(
        a: usize,
        b: usize,
    ) -> Self {
        Self::new(format!("regroup_columns({a}, {b})"), move |data| {
            let rows = data.shape().num_elements() / (a * b);
            let data = reshape_data(data, vec![rows, a, b]);
            reshape_data(permute_data(data, &[0, 2, 1]), vec![rows, b * a])
        })
    }

    /// Rows in interleaved rotary pairs, `(x0, y0, x1, y1, …)` within each
    /// block of `block` rows, as half-split pairs, `(x0, x1, …, y0, y1, …)`:
    /// a projection onto heads of `block` rows that a checkpoint rotates as
    /// interleaved pairs (`DeepSeek`'s rope rows), for the half-split rotation
    /// (`rotate_half`). The rows are the first axis; any further axes ride
    /// along.
    ///
    /// # Panics
    /// If `block` is odd, or does not divide the rows.
    pub fn interleaved_to_halves(block: usize) -> Self {
        assert!(block.is_multiple_of(2), "an even block: {block}");
        Self::new(format!("interleaved_to_halves({block})"), move |data| {
            let shape = data.shape().as_slice().to_vec();
            let rows = shape[0];
            assert!(
                rows.is_multiple_of(block),
                "{block} does not divide {rows} rows"
            );
            let rest: usize = shape[1..].iter().product();
            let data = reshape_data(data, vec![rows / block, block / 2, 2, rest]);
            reshape_data(permute_data(data, &[0, 2, 1, 3]), shape)
        })
    }
}

/// Which of a map's module paths an [`TensorLoadTransform`] applies to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Select {
    /// The one path.
    Exact(String),

    /// Every path that ends so: every norm's `norm.weight`, say, across all
    /// the layers a map reaches.
    Suffix(String),
}

impl Select {
    /// Every path ending in `suffix`.
    pub fn suffix(suffix: impl Into<String>) -> Self {
        Self::Suffix(suffix.into())
    }

    /// Whether `path` is selected.
    pub fn matches(
        &self,
        path: &str,
    ) -> bool {
        match self {
            Self::Exact(p) => p == path,
            Self::Suffix(s) => path.ends_with(s.as_str()),
        }
    }
}

impl fmt::Display for Select {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        match self {
            Self::Exact(p) => f.write_str(p),
            Self::Suffix(s) => write!(f, "*{s}"),
        }
    }
}

impl From<&str> for Select {
    fn from(path: &str) -> Self {
        Self::Exact(path.to_string())
    }
}

impl From<String> for Select {
    fn from(path: String) -> Self {
        Self::Exact(path)
    }
}

/// A checkpoint tensor that fuses several of a module's parameters along its
/// rows, split into them as it loads: every tensor whose name ends in
/// [`suffix`](Self::suffix) becomes one tensor per part, its rows in order,
/// named with the part's suffix in place of it. A [`Rekey`](super::Rekey)
/// then maps the parts' names as any others
/// ([`split_rows`](crate::data::formats::split_rows)).
///
/// A packed `qkv` projection's weight, `[3·d, d]`, and its bias, `[3·d]`,
/// split the same way: each part takes its run of the first axis.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorLoadRowSplit {
    suffix: String,
    parts: Vec<(String, Option<usize>)>,
}

impl TensorLoadRowSplit {
    /// A split of each tensor ending in `suffix` into equal runs of rows,
    /// one per part suffix, in order.
    pub fn equal<S: Into<String>>(
        suffix: impl Into<String>,
        parts: impl IntoIterator<Item = S>,
    ) -> Self {
        Self {
            suffix: suffix.into(),
            parts: parts.into_iter().map(|p| (p.into(), None)).collect(),
        }
    }

    /// A split of each tensor ending in `suffix` into runs of the rows each
    /// part names, in order (a grouped-query `qkv`: more query rows than key
    /// or value rows).
    pub fn sized<S: Into<String>>(
        suffix: impl Into<String>,
        parts: impl IntoIterator<Item = (S, usize)>,
    ) -> Self {
        Self {
            suffix: suffix.into(),
            parts: parts
                .into_iter()
                .map(|(p, r)| (p.into(), Some(r)))
                .collect(),
        }
    }

    /// The suffix of the fused tensors' names.
    pub fn suffix(&self) -> &str {
        &self.suffix
    }

    /// What it is called in a report: `split_rows(*suffix -> a, b, …)`.
    pub fn name(&self) -> String {
        let parts: Vec<&str> = self.parts.iter().map(|(p, _)| p.as_str()).collect();
        format!("split_rows(*{} -> {})", self.suffix, parts.join(", "))
    }

    /// The parts of `name`'s tensor, each with its name, when `name` is one
    /// this split takes; `None` when it is not.
    ///
    /// # Errors
    /// A message naming the tensor when its rows do not split as the parts
    /// say.
    pub fn split(
        &self,
        name: &str,
        data: TensorData,
    ) -> Option<Result<Vec<(String, TensorData)>, String>> {
        let stem = name.strip_suffix(self.suffix.as_str())?;
        let shape = data.shape().as_slice().to_vec();
        let Some(&total) = shape.first() else {
            return Some(Err(format!("{name}: {} of a scalar", self.name())));
        };
        let rows: Vec<usize> = if self.parts.iter().all(|(_, r)| r.is_none()) {
            let n = self.parts.len();
            if n == 0 || !total.is_multiple_of(n) {
                return Some(Err(format!(
                    "{name}: {total} rows do not split into {n} equal parts"
                )));
            }
            vec![total / n; n]
        } else {
            match self
                .parts
                .iter()
                .map(|(_, r)| *r)
                .collect::<Option<Vec<_>>>()
            {
                Some(rows) if rows.iter().sum::<usize>() == total => rows,
                _ => {
                    return Some(Err(format!(
                        "{name}: {total} rows do not split as {}",
                        self.name()
                    )));
                }
            }
        };
        Some(Ok(self
            .parts
            .iter()
            .zip(split_rows_data(data, &rows))
            .map(|((part, _), data)| (format!("{stem}{part}"), data))
            .collect()))
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "store")]
    use burn::store::bridge;

    use super::*;

    fn data(
        values: &[f32],
        shape: &[usize],
    ) -> TensorData {
        TensorData::new(values.to_vec(), shape.to_vec())
    }

    fn values(data: TensorData) -> Vec<f32> {
        data.convert::<f32>().try_into_vec().unwrap()
    }

    /// `zero_centered_gain` loads a stored `w` as `1 + w`, folding a bf16 `w`
    /// in f32 so no precision is lost.
    #[test]
    fn test_zero_centered_gain() {
        let a = TensorLoadTransform::zero_centered_gain();
        assert_eq!(a.name(), "zero_centered_gain");
        assert_eq!(
            values(a.apply(data(&[0.0, -0.25, 0.5], &[3]))),
            [1.0, 0.75, 1.5]
        );
        // A bf16 `w` folds in f32: `1 + 2^-9` is no bf16 value.
        let w = burn::tensor::bf16::from_f32(2f32.powi(-9));
        let folded = a.apply(TensorData::new(vec![w], [1]));
        assert_eq!(folded.dtype(), burn::tensor::DType::F32);
        assert_eq!(values(folded), [1.0 + 2f32.powi(-9)]);
    }

    /// The values keep their order; only the shape changes.
    #[test]
    fn test_reshape() {
        let a = TensorLoadTransform::reshape([3]);
        assert_eq!(a.name(), "reshape([3])");
        let out = a.apply(data(&[1.0, -2.0, 3.0], &[1, 3, 1]));
        assert_eq!(out.shape().as_slice(), [3]);
        assert_eq!(values(out), [1.0, -2.0, 3.0]);
        let out =
            TensorLoadTransform::reshape([2, 2]).apply(data(&[1.0, 2.0, 3.0, 4.0], &[1, 2, 2]));
        assert_eq!(out.shape().as_slice(), [2, 2]);
        assert_eq!(values(out), [1.0, 2.0, 3.0, 4.0]);
    }

    /// `reshape` panics when the new shape holds another number of values.
    #[test]
    #[should_panic(expected = "does not reshape")]
    fn test_reshape_refuses_another_count() {
        let _ = TensorLoadTransform::reshape([4]).apply(data(&[1.0, 2.0, 3.0], &[3]));
    }

    /// `scale` multiplies every value by its factor, and is named for it.
    #[test]
    fn test_scale() {
        let a = TensorLoadTransform::scale(0.5);
        assert_eq!(a.name(), "scale(0.5)");
        assert_eq!(values(a.apply(data(&[2.0, -4.0], &[2]))), [1.0, -2.0]);
    }

    /// A transpose, twice, is the identity.
    #[test]
    fn test_transpose() {
        let m = data(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        let t = TensorLoadTransform::transpose().apply(m.clone());
        assert_eq!(t.shape().as_slice(), [3, 2]);
        assert_eq!(values(t.clone()), [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
        assert_eq!(values(TensorLoadTransform::transpose().apply(t)), values(m));
    }

    /// A permute moves each axis where its order says, and declares the
    /// shape it gives; MLX's transposed convolution, `[O, K, I]`, loads as
    /// burn's `[I, O, K]`.
    #[test]
    fn test_permute() {
        // [O = 1, K = 2, I = 3]: w[0][k][i] = 10 k + i.
        let w = data(&[0.0, 1.0, 2.0, 10.0, 11.0, 12.0], &[1, 2, 3]);
        let p = TensorLoadTransform::permute([2, 0, 1]);
        assert_eq!(p.name(), "permute([2, 0, 1])");
        assert_eq!(
            p.meta(burn::tensor::DType::F32, vec![1, 2, 3]),
            (burn::tensor::DType::F32, vec![3, 1, 2])
        );
        let out = p.apply(w.clone());
        assert_eq!(out.shape().as_slice(), [3, 1, 2]);
        // [i][0][k] = 10 k + i.
        assert_eq!(values(out), [0.0, 10.0, 1.0, 11.0, 2.0, 12.0]);
        let out = TensorLoadTransform::permute([0, 2, 1]).apply(w);
        assert_eq!(out.shape().as_slice(), [1, 3, 2]);
        assert_eq!(values(out), [0.0, 10.0, 1.0, 11.0, 2.0, 12.0]);
    }

    /// A flatten keeps the values in order in one axis, and declares it.
    #[test]
    fn test_flatten() {
        let f = TensorLoadTransform::flatten();
        assert_eq!(f.name(), "flatten");
        assert_eq!(
            f.meta(burn::tensor::DType::BF16, vec![1, 1, 3]),
            (burn::tensor::DType::BF16, vec![3])
        );
        let out = f.apply(data(&[1.0, -2.0, 3.0], &[1, 1, 3]));
        assert_eq!(out.shape().as_slice(), [3]);
        assert_eq!(values(out), [1.0, -2.0, 3.0]);
    }

    /// Columns in `(a, b)` order are in `(b, a)` order after; regrouping back
    /// undoes it.
    #[test]
    fn test_regroup_columns() {
        // One row, a = 2 by b = 3: (a0b0, a0b1, a0b2, a1b0, a1b1, a1b2).
        let m = data(&[0.0, 1.0, 2.0, 10.0, 11.0, 12.0], &[1, 6]);
        let r = TensorLoadTransform::regroup_columns(2, 3).apply(m.clone());
        assert_eq!(values(r.clone()), [0.0, 10.0, 1.0, 11.0, 2.0, 12.0]);
        assert_eq!(
            values(TensorLoadTransform::regroup_columns(3, 2).apply(r)),
            values(m)
        );
    }

    /// Interleaved pairs become halves within each block, the further axes
    /// riding along.
    #[test]
    fn test_interleaved_to_halves() {
        // Two blocks of four rows, each row two wide: x0 y0 x1 y1.
        let rows: Vec<f32> = [0.0, 100.0, 1.0, 101.0, 2.0, 102.0, 3.0, 103.0]
            .iter()
            .flat_map(|&r| [r, r + 0.5])
            .collect();
        let m = data(&rows, &[8, 2]);
        let h = TensorLoadTransform::interleaved_to_halves(4).apply(m);
        assert_eq!(h.shape().as_slice(), [8, 2]);
        let firsts: Vec<f32> = values(h).chunks(2).map(|r| r[0]).collect();
        assert_eq!(firsts, [0.0, 1.0, 100.0, 101.0, 2.0, 3.0, 102.0, 103.0]);
    }

    /// `then` applies in order, and is named for both.
    #[test]
    fn test_then() {
        let a = TensorLoadTransform::zero_centered_gain().then(TensorLoadTransform::scale(2.0));
        assert_eq!(a.name(), "zero_centered_gain then scale(2)");
        assert_eq!(values(a.apply(data(&[0.5], &[1]))), [3.0]);
    }

    /// Each named change declares what it makes of a dtype and a shape, and
    /// `then` composes the declarations as it composes the changes.
    #[test]
    fn test_meta() {
        let bf16 = DType::BF16;
        let meta = |t: TensorLoadTransform, shape: &[usize]| t.meta(bf16, shape.to_vec());
        assert_eq!(
            meta(TensorLoadTransform::zero_centered_gain(), &[4]),
            (DType::F32, vec![4])
        );
        assert_eq!(
            meta(TensorLoadTransform::scale(2.0), &[4]),
            (DType::F32, vec![4])
        );
        assert_eq!(
            meta(TensorLoadTransform::reshape([1, 4, 1]), &[4]),
            (bf16, vec![1, 4, 1])
        );
        assert_eq!(
            meta(TensorLoadTransform::transpose(), &[2, 3]),
            (bf16, vec![3, 2])
        );
        assert_eq!(
            meta(TensorLoadTransform::regroup_columns(2, 3), &[4, 6]),
            (bf16, vec![4, 6])
        );
        assert_eq!(
            meta(TensorLoadTransform::interleaved_to_halves(2), &[4, 6]),
            (bf16, vec![4, 6])
        );
        let both = TensorLoadTransform::transpose().then(TensorLoadTransform::scale(2.0));
        assert_eq!(meta(both, &[2, 3]), (DType::F32, vec![3, 2]));
    }

    /// A deferred change renames the tensor and declares its new dtype and
    /// shape at once, and changes the data as it is drawn; a change that
    /// gives other than it declared fails then.
    #[test]
    #[cfg(feature = "store")]
    fn test_defer() {
        let source = || {
            bridge::from_data(
                data(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]),
                "w".into(),
                None,
            )
        };
        let both = TensorLoadTransform::transpose().then(TensorLoadTransform::scale(2.0));
        let deferred = both.defer(source(), "v".into());
        assert_eq!(deferred.name, "v");
        assert_eq!(deferred.dtype, DType::F32);
        assert_eq!(deferred.shape.to_vec(), [3, 2]);
        assert_eq!(
            values(bridge::into_data(deferred).unwrap()),
            [2.0, 8.0, 4.0, 10.0, 6.0, 12.0]
        );

        let liar = TensorLoadTransform::new("liar", |d| d).with_meta(|dtype, _| (dtype, vec![6]));
        assert!(bridge::into_data(liar.defer(source(), "w".into())).is_err());
    }

    /// A `Select` from a string matches that key exactly; `Select::suffix`
    /// matches any key ending in the suffix, and displays as a glob.
    #[test]
    fn test_select() {
        assert!(Select::from("a.norm.weight").matches("a.norm.weight"));
        assert!(!Select::from("a.norm.weight").matches("b.norm.weight"));
        let norms = Select::suffix("norm.weight");
        assert!(norms.matches("stack.layers.3.attn_post_norm.weight"));
        assert!(norms.matches("stack.norm.weight"));
        assert!(!norms.matches("stack.layers.3.attn.c_q.weight"));
        assert_eq!(norms.to_string(), "*norm.weight");
    }

    /// An equal split takes each part's run of rows, the bias's as the
    /// weight's, and names each part in place of the suffix; the parts
    /// stacked back are the fused tensor.
    #[test]
    fn test_row_split_equal() {
        let split =
            TensorLoadRowSplit::equal(".Wqkv.weight", [".Wq.weight", ".Wk.weight", ".Wv.weight"]);
        assert_eq!(
            split.name(),
            "split_rows(*.Wqkv.weight -> .Wq.weight, .Wk.weight, .Wv.weight)"
        );
        let fused = data(&(0..12).map(|v| v as f32).collect::<Vec<_>>(), &[6, 2]);
        let parts = split
            .split("layers.0.attn.Wqkv.weight", fused.clone())
            .unwrap()
            .unwrap();
        let names: Vec<&str> = parts.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(
            names,
            [
                "layers.0.attn.Wq.weight",
                "layers.0.attn.Wk.weight",
                "layers.0.attn.Wv.weight"
            ]
        );
        assert_eq!(values(parts[1].1.clone()), [4.0, 5.0, 6.0, 7.0]);
        let back =
            crate::burner::tensor::concat_rows_data(parts.into_iter().map(|(_, d)| d).collect());
        assert_eq!(values(back), values(fused.clone()));

        let bias = TensorLoadRowSplit::equal(".in_proj_bias", [".q.bias", ".k.bias", ".v.bias"]);
        let parts = bias
            .split("attn.in_proj_bias", data(&[1.0, 2.0, 3.0], &[3]))
            .unwrap()
            .unwrap();
        assert_eq!(values(parts[2].1.clone()), [3.0]);
        assert!(split.split("layers.0.attn.Wo.weight", fused).is_none());
    }

    /// A sized split takes the rows each part names; rows that do not split
    /// as the parts say are an error naming the tensor.
    #[test]
    fn test_row_split_sized() {
        let split = TensorLoadRowSplit::sized(
            ".qkv.weight",
            [(".q.weight", 4), (".k.weight", 1), (".v.weight", 1)],
        );
        let parts = split
            .split("a.qkv.weight", data(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], &[6]))
            .unwrap()
            .unwrap();
        assert_eq!(values(parts[0].1.clone()), [0.0, 1.0, 2.0, 3.0]);
        assert_eq!(values(parts[2].1.clone()), [5.0]);

        let err = split
            .split("a.qkv.weight", data(&[0.0; 5], &[5]))
            .unwrap()
            .unwrap_err();
        assert!(err.starts_with("a.qkv.weight: 5 rows"), "{err}");
        let err = TensorLoadRowSplit::equal(".w", [".a", ".b"])
            .split("x.w", data(&[0.0; 3], &[3]))
            .unwrap()
            .unwrap_err();
        assert_eq!(err, "x.w: 3 rows do not split into 2 equal parts");
    }
}
