use alloc::{
    boxed::Box,
    string::ToString,
    vec::Vec,
};

use burn::{
    Tensor,
    prelude::{
        Bool,
        Float,
        Int,
        Shape,
        SliceArg,
        TensorData,
    },
    tensor::{
        DType,
        Device,
        Slice,
        kind::Basic,
    },
};

use crate::{
    burner::{
        descriptors::{
            TensorDesc,
            TensorKindDesc,
            TensorRankType,
        },
        module::HasDType,
        tensor::dynamic::RankHandler,
    },
    errors::{
        BunsenError,
        BunsenResult,
        ConstraintError,
        Rule,
        SlicingError,
        WithOkOrPanic,
    },
    rust_ext::CloneBox,
    zspace::check_slices_bounds,
};

/// Provides a dynamic version of [`Tensor::slice`].
pub fn slice_dyn<const R: usize, K: Basic>(
    tensor: Tensor<R, K>,
    slices: &[Slice],
) -> Tensor<R, K> {
    let mut tensor = tensor;
    for (dim, slice) in slices.iter().enumerate() {
        tensor = tensor.slice_dim(dim, *slice);
    }
    tensor
}

/// Values conversion trait for [`DynTensor::slice_assign`].
pub trait ValuesArg: Sized {
    /// Convert to a [`DynTensor`] on a given device.
    fn into_values(
        self,
        device: &Device,
    ) -> BunsenResult<DynTensor>;
}

impl<T: Into<DynTensor>> ValuesArg for T {
    fn into_values(
        self,
        device: &Device,
    ) -> BunsenResult<DynTensor> {
        Ok(self.into().to_device(device))
    }
}

impl ValuesArg for TensorData {
    fn into_values(
        self,
        device: &Device,
    ) -> BunsenResult<DynTensor> {
        DynTensor::try_from_data(self, device)
    }
}

/// The ranks a [`DynTensor`] holds: `1..=12`, the ranks [`RankHandler`]
/// dispatches.
const DYN_TENSOR_MAX_RANK: usize = 12;

/// [`RankHandler::dyn_call`] at a [`DynTensor`]'s rank, for a handler whose
/// [`call`](RankHandler::call) does not fail.
///
/// # Panics
/// Never for a `DynTensor`'s rank, which [`DynTensor::new`] bounds to
/// `1..=12` at compile time, when the tensor is wrapped.
fn call_at_wrapped_rank<H: RankHandler>(
    rank: usize,
    handler: H,
) -> H::Output {
    handler.dyn_call(rank).unwrap_or_else(|err| {
        unreachable!(
            "a DynTensor's rank is in 1..={DYN_TENSOR_MAX_RANK}, bounded when the tensor is \
             wrapped (`DynTensor::new`), and the handler does not fail: {err}"
        )
    })
}

/// A dynamic [`Tensor`] wrapper that can be sliced.
///
/// It holds a tensor of rank `1..=12`: [`new`](Self::new) (and so `From`)
/// refuses any other rank at compile time, so the operations that only
/// dispatch on the rank ([`flatten`](Self::flatten), [`cast`](Self::cast),
/// [`to_device`](Self::to_device), [`into_data`](Self::into_data)) do not
/// fail. Slicing and [`try_from_data`](Self::try_from_data) can: each is a
/// `try_x` / `x` pair of the
/// [errors convention](crate::errors#convention-try_x-and-x).
///
/// ```compile_fail,E0080
/// use bunsen::burner::tensor::dynamic::DynTensor;
/// use burn::Tensor;
///
/// // Rank 13 is past the ranks a `DynTensor` dispatches.
/// let _wrap: fn(Tensor<13>) -> DynTensor = DynTensor::new;
/// ```
#[derive(Debug, Clone)]
pub struct DynTensor {
    shape: Shape,
    dtype: DType,
    kind: TensorKindDesc,
    device: Device,
    tensor: Box<dyn CloneBox>,
}

/// Wraps the tensor, as [`DynTensor::new`]: a rank outside `1..=12` does not
/// compile.
impl<const R: usize, K> From<Tensor<R, K>> for DynTensor
where
    K: 'static + Basic,
{
    fn from(val: Tensor<R, K>) -> Self {
        DynTensor::new(val)
    }
}

impl From<&DynTensor> for TensorDesc {
    fn from(val: &DynTensor) -> Self {
        TensorDesc::new(val.dtype, val.shape())
    }
}

impl From<&DynTensor> for TensorRankType {
    fn from(val: &DynTensor) -> Self {
        TensorRankType::new(val.dtype, val.shape.rank())
    }
}

impl HasDType for DynTensor {
    fn dtype(&self) -> DType {
        self.dtype
    }
}

impl DynTensor {
    /// Wraps `tensor`.
    ///
    /// Its rank `R` must be in `1..=12`, the ranks a `DynTensor` dispatches;
    /// any other rank is refused at compile time (`E0080`, when the call is
    /// built).
    pub fn new<const R: usize, K>(tensor: Tensor<R, K>) -> Self
    where
        K: Basic + 'static,
    {
        const {
            assert!(
                1 <= R && R <= DYN_TENSOR_MAX_RANK,
                "a DynTensor's rank must be in 1..=12, the ranks its dispatch handles"
            )
        }
        Self {
            shape: tensor.shape(),
            dtype: tensor.dtype(),
            kind: tensor.dtype().into(),
            device: tensor.device(),
            tensor: Box::new(tensor),
        }
    }

    /// Get the tensor rank.
    pub fn rank(&self) -> usize {
        self.shape.rank()
    }

    /// Get the tensor shape.
    pub fn shape(&self) -> Shape {
        self.shape.clone()
    }

    /// Get the number of elements in the tensor.
    pub fn num_elements(&self) -> usize {
        self.shape.num_elements()
    }

    /// Returns the size estimate of the tensor in bytes.
    ///
    /// This is `self.dtype().size() * self.num_elements()`.
    pub fn size_estimate(&self) -> usize {
        self.dtype.size() * self.num_elements()
    }

    /// Get the tensor data type.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Get the tensor kind.
    pub fn kind(&self) -> TensorKindDesc {
        self.kind
    }

    /// Get the tensor device.
    pub fn device(&self) -> Device {
        self.device.clone()
    }

    /// Downcasts the tensor to a specific rank and kind.
    ///
    /// # Returns
    /// - `Some(&Tensor<R, K>)`: if the params are correct,
    /// - `None`: otherwise.
    pub fn downcast_ref<const R: usize, K>(&self) -> Option<&Tensor<R, K>>
    where
        K: 'static + Basic,
    {
        self.tensor.downcast_ref::<Tensor<R, K>>()
    }

    /// Downcasts the tensor to a specific rank and kind.
    ///
    /// # Returns
    /// - `Some(Tensor<R, K>)`: if the params are correct,
    /// - `None`: otherwise.
    pub fn downcast_clone<const R: usize, K>(&self) -> Option<Tensor<R, K>>
    where
        K: 'static + Basic,
    {
        self.downcast_ref::<R, K>().cloned()
    }

    /// Downcasts to a static tensor.
    ///
    /// # Returns
    /// - the static tensor: if the params are correct,
    ///
    /// # Panics
    /// If the types are incorrect.
    pub fn unwrap<const R: usize, K>(self) -> Tensor<R, K>
    where
        K: 'static + Basic,
    {
        self.unwrap_clone()
    }

    /// Downcasts to a static tensor.
    ///
    /// # Returns
    /// - the static tensor: if the params are correct,
    ///
    /// # Panics
    /// If the types are incorrect.
    pub fn unwrap_clone<const R: usize, K>(&self) -> Tensor<R, K>
    where
        K: 'static + Basic,
    {
        self.downcast_clone::<R, K>()
            .expect("downcast_clone failed")
    }

    /// Slices the tensor.
    ///
    /// # Arguments
    /// - `slices`: a `SliceArg<R>`.
    ///
    /// # Returns
    /// - `Ok(DynTensor)`: the sliced tensor.
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`SlicingError`] cause, if the slices do not fit the shape.
    pub fn try_slice<S>(
        self,
        slices: S,
    ) -> BunsenResult<Self>
    where
        S: SliceArg,
    {
        let rank = self.rank();
        let slices: Vec<Slice> = slices.into_slices(&self.shape);

        check_slices_bounds(&self.shape(), &slices)?;

        struct SliceHandler {
            this: DynTensor,
            slices: Vec<Slice>,
        }
        impl RankHandler for SliceHandler {
            type Output = DynTensor;

            fn call<const R: usize>(self) -> BunsenResult<Self::Output> {
                Ok(match self.this.kind {
                    TensorKindDesc::Float => self
                        .this
                        .unwrap_clone::<R, Float>()
                        .slice(&self.slices)
                        .into(),
                    TensorKindDesc::Int => self
                        .this
                        .unwrap_clone::<R, Int>()
                        .slice(&self.slices)
                        .into(),
                    TensorKindDesc::Bool => self
                        .this
                        .unwrap_clone::<R, Bool>()
                        .slice(&self.slices)
                        .into(),
                })
            }
        }
        SliceHandler { this: self, slices }.dyn_call(rank)
    }

    /// Slices the tensor, or panics: [`try_slice`](Self::try_slice)'s
    /// panicking twin.
    ///
    /// # Panics
    /// If the slices do not fit the shape.
    pub fn slice<S>(
        self,
        slices: S,
    ) -> Self
    where
        S: SliceArg,
    {
        self.try_slice(slices).ok_or_panic()
    }

    /// A dynamic version of [`DynTensor::try_slice`].
    ///
    /// # Arguments
    /// - `slices`: a dynamic slice of `Slice`.
    ///
    /// # Returns
    /// - `Ok(DynTensor)`: the sliced tensor.
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`SlicingError`] cause, if the slices do not fit the shape.
    pub fn try_slice_dyn(
        self,
        slices: &[Slice],
    ) -> BunsenResult<Self> {
        let rank = self.rank();

        check_slices_bounds(&self.shape(), slices)?;

        struct SliceDynHandler<'a> {
            this: DynTensor,
            slices: &'a [Slice],
        }
        impl<'a> RankHandler for SliceDynHandler<'a> {
            type Output = DynTensor;

            fn call<const R: usize>(self) -> BunsenResult<Self::Output> {
                Ok(match self.this.kind {
                    TensorKindDesc::Float => {
                        slice_dyn(self.this.unwrap_clone::<R, Float>(), self.slices).into()
                    }
                    TensorKindDesc::Int => {
                        slice_dyn(self.this.unwrap_clone::<R, Int>(), self.slices).into()
                    }
                    TensorKindDesc::Bool => {
                        slice_dyn(self.this.unwrap_clone::<R, Bool>(), self.slices).into()
                    }
                })
            }
        }
        SliceDynHandler { this: self, slices }.dyn_call(rank)
    }

    /// Slices the tensor by runtime `Slice`s, or panics:
    /// [`try_slice_dyn`](Self::try_slice_dyn)'s panicking twin.
    ///
    /// # Panics
    /// If the slices do not fit the shape.
    pub fn slice_dyn(
        self,
        slices: &[Slice],
    ) -> Self {
        self.try_slice_dyn(slices).ok_or_panic()
    }

    /// Assign values to a slice.
    ///
    /// # Arguments
    /// - `slices`: a `SlicesArg<R2>`.
    /// - `values`: a coercible value; see [`ValuesArg`].
    ///
    /// # Returns
    /// - `Ok(DynTensor)`: a converted tensor.
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`SlicingError`] cause, if the slices do not fit the shape or `R2` is
    /// not the tensor's rank; with a [`ConstraintError`] cause, if `values` has
    /// a different rank than the tensor; as [`ValuesArg::into_values`], for
    /// `TensorData` values of a rank outside `1..=12`.
    pub fn try_slice_assign<const R2: usize, S, V>(
        self,
        slices: S,
        values: V,
    ) -> BunsenResult<Self>
    where
        S: SliceArg,
        V: ValuesArg,
    {
        let rank = self.rank();
        let slices: [Slice; R2] =
            slices
                .into_slices(&self.shape)
                .try_into()
                .map_err(|slices: Vec<Slice>| SlicingError::InvalidRank {
                    msg: format!("slice_assign rank ({R2}) does not match tensor rank ({rank})"),
                    shape: self.shape(),
                    slices,
                })?;
        let values: DynTensor = values.into_values(&self.device())?;

        check_slices_bounds(&self.shape(), &slices)?;

        if rank != values.rank() {
            return Err(ConstraintError::new(
                "DynTensor::slice_assign",
                "values",
                Rule::Relation {
                    lhs: ("values rank".into(), values.rank().to_string()),
                    op: "==",
                    rhs: ("tensor rank".into(), rank.to_string()),
                },
            )
            .into());
        }

        let values = values.cast(self.dtype());

        // TODO: check that slices shape == source.shape

        struct SliceAssignHandler<const R2: usize> {
            this: DynTensor,
            slices: [Slice; R2],
            values: DynTensor,
        }
        impl<const R2: usize> RankHandler for SliceAssignHandler<R2> {
            type Output = DynTensor;

            fn call<const R: usize>(self) -> BunsenResult<Self::Output> {
                Ok(match (self.this.kind, self.values.kind) {
                    (TensorKindDesc::Float, TensorKindDesc::Float) => {
                        let target = self.this.unwrap_clone::<R, Float>();
                        let source = self.values.unwrap_clone::<R, Float>();
                        let source = source.cast(target.dtype());
                        target.slice_assign(self.slices, source).into()
                    }
                    (TensorKindDesc::Int, TensorKindDesc::Int) => {
                        let target = self.this.unwrap_clone::<R, Int>();
                        let source = self.values.unwrap_clone::<R, Int>();
                        let source = source.cast(target.dtype());
                        target.slice_assign(self.slices, source).into()
                    }
                    (TensorKindDesc::Bool, TensorKindDesc::Bool) => {
                        let target = self.this.unwrap_clone::<R, Bool>();
                        let source = self.values.unwrap_clone::<R, Bool>();
                        // let source = source.cast(target.dtype());
                        target.slice_assign(self.slices, source).into()
                    }
                    // `slice_assign` casts the values to the target's dtype.
                    _ => Err(BunsenError::invariant(format!(
                        "target kind ({:?}) != value kind ({:?}) after the cast",
                        self.this.kind, self.values.kind
                    )))?,
                })
            }
        }
        SliceAssignHandler {
            this: self.clone(),
            slices,
            values,
        }
        .dyn_call(rank)
    }

    /// Assigns values to a slice, or panics:
    /// [`try_slice_assign`](Self::try_slice_assign)'s panicking twin.
    ///
    /// # Panics
    /// If the slices do not fit the shape, `R2` is not the tensor's rank, or
    /// `values` has a different rank than the tensor.
    pub fn slice_assign<const R2: usize, S, V>(
        self,
        slices: S,
        values: V,
    ) -> Self
    where
        S: SliceArg,
        V: ValuesArg,
    {
        self.try_slice_assign::<R2, S, V>(slices, values)
            .ok_or_panic()
    }

    /// Dynamic slice rank version of [`DynTensor::try_slice_assign`].
    ///
    /// # Arguments
    /// - `slices`: a dynamic slice of `Slice`; missing trailing dimensions are
    ///   taken in full, as in [`DynTensor::try_slice_dyn`].
    /// - `values`: a coercible value; see [`ValuesArg`].
    ///
    /// # Returns
    /// - `Ok(DynTensor)`: a converted tensor.
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`SlicingError`] cause, if the slices do not fit the shape; with a
    /// [`ConstraintError`] cause, if `values` has a different rank than the
    /// tensor; as [`ValuesArg::into_values`], for `TensorData` values of a
    /// rank outside `1..=12`.
    pub fn try_slice_assign_dyn<V>(
        self,
        slices: &[Slice],
        values: V,
    ) -> BunsenResult<Self>
    where
        V: ValuesArg,
    {
        struct SliceAssignDynHandler {
            this: DynTensor,
            slices: Vec<Slice>,
            values: DynTensor,
        }
        impl RankHandler for SliceAssignDynHandler {
            type Output = DynTensor;

            fn call<const R: usize>(self) -> BunsenResult<Self::Output> {
                self.this
                    .try_slice_assign::<R, _, _>(self.slices.as_slice(), self.values)
            }
        }
        let rank = self.rank();

        check_slices_bounds(&self.shape(), slices)?;
        let mut slices = slices.to_vec();
        slices.resize(rank, Slice::full());

        let values = values.into_values(&self.device())?;
        SliceAssignDynHandler {
            this: self,
            slices,
            values,
        }
        .dyn_call(rank)
    }

    /// Assigns values to the slice runtime `Slice`s name, or panics:
    /// [`try_slice_assign_dyn`](Self::try_slice_assign_dyn)'s panicking twin.
    ///
    /// # Panics
    /// If the slices do not fit the shape, or `values` has a different rank
    /// than the tensor.
    pub fn slice_assign_dyn<V>(
        self,
        slices: &[Slice],
        values: V,
    ) -> Self
    where
        V: ValuesArg,
    {
        self.try_slice_assign_dyn(slices, values).ok_or_panic()
    }

    /// Flatten the tensor.
    ///
    /// # Returns
    /// - a flattened (rank=1) tensor.
    pub fn flatten(self) -> Self {
        struct FlattenHandler {
            tensor: DynTensor,
        }
        impl RankHandler for FlattenHandler {
            type Output = DynTensor;

            fn call<const R: usize>(self) -> BunsenResult<Self::Output> {
                Ok(match self.tensor.kind {
                    TensorKindDesc::Float => self
                        .tensor
                        .unwrap_clone::<R, Float>()
                        .flatten::<1>(0, self.tensor.rank() - 1)
                        .into(),
                    TensorKindDesc::Int => self
                        .tensor
                        .unwrap_clone::<R, Int>()
                        .flatten::<1>(0, self.tensor.rank() - 1)
                        .into(),
                    TensorKindDesc::Bool => self
                        .tensor
                        .unwrap_clone::<R, Bool>()
                        .flatten::<1>(0, self.tensor.rank() - 1)
                        .into(),
                })
            }
        }
        let rank = self.rank();
        call_at_wrapped_rank(rank, FlattenHandler { tensor: self })
    }

    /// Cast the tensor.
    ///
    /// Auto-converts kind if necessary.
    ///
    /// # Arguments
    /// - `dtype`: the target data type.
    ///
    /// # Returns
    /// - a converted tensor.
    pub fn cast(
        self,
        dtype: DType,
    ) -> Self {
        struct CastHandler {
            this: DynTensor,
            dtype: DType,
        }
        impl RankHandler for CastHandler {
            type Output = DynTensor;

            fn call<const R: usize>(self) -> BunsenResult<Self::Output> {
                let target_kind: TensorKindDesc = self.dtype.into();
                Ok(match self.this.kind {
                    TensorKindDesc::Float => {
                        let tensor: Tensor<R, Float> = self.this.unwrap_clone();
                        match target_kind {
                            TensorKindDesc::Float => tensor.cast(self.dtype).into(),
                            TensorKindDesc::Int => tensor.int().cast(self.dtype).into(),
                            TensorKindDesc::Bool => tensor.bool().into(),
                        }
                    }
                    TensorKindDesc::Int => {
                        let tensor: Tensor<R, Int> = self.this.unwrap_clone();
                        match target_kind {
                            TensorKindDesc::Float => tensor.float().cast(self.dtype).into(),
                            TensorKindDesc::Int => tensor.cast(self.dtype).into(),
                            TensorKindDesc::Bool => tensor.bool().into(),
                        }
                    }
                    TensorKindDesc::Bool => {
                        let tensor: Tensor<R, Bool> = self.this.unwrap_clone();
                        match target_kind {
                            TensorKindDesc::Float => tensor.float().cast(self.dtype).into(),
                            TensorKindDesc::Int => tensor.int().cast(self.dtype).into(),
                            TensorKindDesc::Bool => self.this,
                        }
                    }
                })
            }
        }
        let rank = self.rank();
        call_at_wrapped_rank(rank, CastHandler { this: self, dtype })
    }

    /// Move the tensor to the given device.
    ///
    /// Moving to the same device is an inexpensive no-op.
    ///
    /// # Arguments
    /// - `device`: the target device.
    ///
    /// # Returns
    /// - the moved tensor.
    pub fn to_device(
        self,
        device: &Device,
    ) -> Self {
        if &self.device() == device {
            return self;
        }

        struct ToDeviceHandler<'a> {
            this: DynTensor,
            device: &'a Device,
        }
        impl<'a> RankHandler for ToDeviceHandler<'a> {
            type Output = DynTensor;

            fn call<const R: usize>(self) -> BunsenResult<Self::Output> {
                Ok(match self.this.kind {
                    TensorKindDesc::Float => self
                        .this
                        .unwrap_clone::<R, Float>()
                        .to_device(self.device)
                        .into(),
                    TensorKindDesc::Int => self
                        .this
                        .unwrap_clone::<R, Int>()
                        .to_device(self.device)
                        .into(),
                    TensorKindDesc::Bool => self
                        .this
                        .unwrap_clone::<R, Bool>()
                        .to_device(self.device)
                        .into(),
                })
            }
        }
        let rank = self.rank();
        call_at_wrapped_rank(rank, ToDeviceHandler { this: self, device })
    }

    /// Convert a [`TensorData`] to a [`DynTensor`].
    ///
    /// A float or int tensor keeps `data`'s dtype (`F16` data makes an `F16`
    /// tensor), not the device's default. A bool tensor takes the device's
    /// bool storage, as burn's `Tensor::from_data` does: bool layouts are the
    /// backend's.
    ///
    /// # Arguments
    /// - `data`: source [`TensorData`].
    /// - `device`: the target device.
    ///
    /// # Returns
    /// - `Ok(DynTensor)`: the converted tensor.
    ///
    /// # Errors
    /// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for a rank
    /// outside `1..=12`.
    pub fn try_from_data(
        data: TensorData,
        device: &Device,
    ) -> BunsenResult<Self> {
        struct FromDataHandler<'a> {
            data: TensorData,
            device: &'a Device,
        }
        impl<'a> RankHandler for FromDataHandler<'a> {
            type Output = DynTensor;

            fn call<const R: usize>(self) -> BunsenResult<Self::Output> {
                let dtype = self.data.dtype();
                let kind: TensorKindDesc = dtype.into();
                Ok(match kind {
                    TensorKindDesc::Float => {
                        Tensor::<R, Float>::from_data(self.data, (self.device, dtype)).into()
                    }
                    TensorKindDesc::Int => {
                        Tensor::<R, Int>::from_data(self.data, (self.device, dtype)).into()
                    }
                    TensorKindDesc::Bool => {
                        Tensor::<R, Bool>::from_data(self.data, self.device).into()
                    }
                })
            }
        }
        let rank = data.rank();
        FromDataHandler { data, device }.dyn_call(rank)
    }

    /// Converts a [`TensorData`] to a [`DynTensor`], or panics:
    /// [`try_from_data`](Self::try_from_data)'s panicking twin.
    ///
    /// # Panics
    /// For `data` of a rank outside `1..=12`.
    pub fn from_data(
        data: TensorData,
        device: &Device,
    ) -> Self {
        Self::try_from_data(data, device).ok_or_panic()
    }

    /// Convert the tensor to a [`TensorData`].
    ///
    /// # Returns
    /// - the converted data.
    pub fn into_data(self) -> TensorData {
        struct ToDataHandler {
            this: DynTensor,
        }
        impl RankHandler for ToDataHandler {
            type Output = TensorData;

            fn call<const R: usize>(self) -> BunsenResult<Self::Output> {
                Ok(match self.this.kind {
                    TensorKindDesc::Float => self.this.unwrap_clone::<R, Float>().into_data(),
                    TensorKindDesc::Int => self.this.unwrap_clone::<R, Int>().into_data(),
                    TensorKindDesc::Bool => self.this.unwrap_clone::<R, Bool>().into_data(),
                })
            }
        }
        let rank = self.rank();
        call_at_wrapped_rank(rank, ToDataHandler { this: self })
    }

    /// Convert the tensor to a [`TensorData`].
    ///
    /// # Returns
    /// - the converted data.
    pub fn to_data(&self) -> TensorData {
        self.clone().into_data()
    }
}

#[cfg(test)]
mod tests {
    use burn::{
        prelude::{
            Shape,
            s,
        },
        tensor::{
            Bool,
            Device,
            Distribution,
            Float,
            Int,
            Slice,
            Tensor,
            TensorData,
            f16,
        },
    };
    use serial_test::serial;

    use crate::{
        burner::{
            descriptors::{
                TensorKindDesc,
                TensorRankType,
            },
            tensor::dynamic::*,
        },
        errors::{
            ConstraintError,
            SlicingError,
            testing::{
                ErrorMatcher,
                predicate,
            },
        },
        support::testing::{
            cpu_device,
            guarded_performance_device,
            seeded_tensor,
        },
    };

    /// `DynTensor` is `Send`.
    #[test]
    fn test_is_send() {
        fn assert_send<T: Send>() {}

        assert_send::<DynTensor>();
    }

    /// A float `DynTensor` reports its source's rank, shape, dtype, size and
    /// kind; it downcasts only to its own rank and kind, and its data and
    /// flattening are the source's.
    #[test]
    #[serial]
    fn test_stub_float() {
        let (device, _memory) = guarded_performance_device();

        let source: Tensor<2> = seeded_tensor(101, [2, 3], Distribution::Default, &device);

        let stub = DynTensor::new(source.clone());

        assert_eq!(stub.rank(), 2);
        assert_eq!(stub.shape(), source.shape());
        assert_eq!(stub.num_elements(), 6);

        assert_eq!(stub.dtype(), source.dtype());
        assert_eq!(
            stub.size_estimate(),
            stub.num_elements() * source.dtype().size()
        );

        assert_eq!(stub.kind(), TensorKindDesc::Float);

        assert_eq!(stub.device(), device);

        assert!(stub.downcast_clone::<2, Int>().is_none());
        assert!(stub.downcast_clone::<2, Bool>().is_none());

        assert!(stub.downcast_clone::<3, Float>().is_none());

        let clone = stub.downcast_clone::<2, Float>().unwrap();
        clone.to_data().assert_eq(&source.clone().to_data(), true);

        stub.clone()
            .into_data()
            .assert_eq(&source.clone().to_data(), true);

        let flatten = stub.clone().flatten();
        assert_eq!(flatten.shape(), [6].into());
        flatten
            .into_data()
            .assert_eq(&source.clone().flatten::<1>(0, 1).to_data(), true);
    }

    /// An int `DynTensor` reports its source's rank, shape, dtype, size and
    /// kind; it downcasts only to its own rank and kind, and its data and
    /// flattening are the source's.
    #[test]
    #[serial]
    fn test_stub_int() {
        let (device, _memory) = guarded_performance_device();

        let source: Tensor<2> = seeded_tensor(102, [2, 3], Distribution::Default, &device);
        let source = source.int();

        let stub = DynTensor::new(source.clone());

        assert_eq!(stub.rank(), 2);
        assert_eq!(stub.shape(), source.shape());
        assert_eq!(stub.num_elements(), 6);

        assert_eq!(stub.dtype(), source.dtype());
        assert_eq!(
            stub.size_estimate(),
            stub.num_elements() * source.dtype().size()
        );

        assert_eq!(stub.kind(), TensorKindDesc::Int);

        assert_eq!(stub.device(), device);

        assert!(stub.downcast_clone::<2, Float>().is_none());
        assert!(stub.downcast_clone::<2, Bool>().is_none());

        assert!(stub.downcast_clone::<3, Int>().is_none());

        let clone = stub.downcast_clone::<2, Int>().unwrap();
        clone.to_data().assert_eq(&source.clone().to_data(), true);

        stub.clone()
            .into_data()
            .assert_eq(&source.clone().to_data(), true);

        let flatten = stub.clone().flatten();
        assert_eq!(flatten.shape(), [6].into());
        flatten
            .into_data()
            .assert_eq(&source.clone().flatten::<1>(0, 1).to_data(), true);
    }

    /// A bool `DynTensor` reports its source's rank, shape, dtype, size and
    /// kind; it downcasts only to its own rank and kind, and its data and
    /// flattening are the source's.
    #[test]
    #[serial]
    fn test_stub_bool() {
        let (device, _memory) = guarded_performance_device();

        let source: Tensor<2> = seeded_tensor(103, [2, 3], Distribution::Bernoulli(0.5), &device);
        let source = source.bool();

        let stub = DynTensor::new(source.clone());

        assert_eq!(stub.rank(), 2);
        assert_eq!(stub.shape(), source.shape());
        assert_eq!(stub.num_elements(), 6);

        assert_eq!(stub.dtype(), source.dtype());
        assert_eq!(
            stub.size_estimate(),
            stub.num_elements() * source.dtype().size()
        );

        assert_eq!(stub.kind(), TensorKindDesc::Bool);

        assert_eq!(stub.device(), device);

        assert!(stub.downcast_clone::<2, Int>().is_none());
        assert!(stub.downcast_clone::<2, Float>().is_none());

        assert!(stub.downcast_clone::<3, Bool>().is_none());

        let clone = stub.downcast_clone::<2, Bool>().unwrap();
        clone.to_data().assert_eq(&source.clone().to_data(), true);

        stub.clone()
            .into_data()
            .assert_eq(&source.clone().to_data(), true);

        let flatten = stub.clone().flatten();
        assert_eq!(flatten.shape(), [6].into());
        flatten
            .into_data()
            .assert_eq(&source.clone().flatten::<1>(0, 1).to_data(), true);
    }

    /// A cloned `DynTensor` downcasts as the original does, to the same data.
    #[test]
    #[serial]
    fn test_clone() {
        let (device, _memory) = guarded_performance_device();

        let source: Tensor<2> = seeded_tensor(104, [2, 3], Distribution::Default, &device);

        let stub = DynTensor::new(source.clone());

        let stub_clone = stub.clone();

        assert!(stub_clone.downcast_clone::<3, Float>().is_none());
        assert!(stub_clone.downcast_clone::<2, Int>().is_none());
        let clone = stub_clone.downcast_clone::<2, Float>().unwrap();
        clone.to_data().assert_eq(&source.clone().to_data(), true);
    }

    /// `slice` takes the source's slice.
    #[test]
    #[serial]
    fn test_slice() {
        let (device, _memory) = guarded_performance_device();

        let source: Tensor<2> = seeded_tensor(105, [2, 3], Distribution::Default, &device);

        let stub = DynTensor::new(source.clone());

        let slice = stub.slice(s![.., 1..]);
        assert_eq!(slice.shape(), [2, 2].into());
        slice
            .downcast_clone::<2, Float>()
            .unwrap()
            .to_data()
            .assert_eq(&source.clone().slice(s![.., 1..]).to_data(), true);
    }

    /// `try_slice_dyn` with runtime `Slice`s takes the source's slice.
    #[test]
    #[serial]
    fn test_slice_dyn() {
        let (device, _memory) = guarded_performance_device();

        let source: Tensor<2> = seeded_tensor(106, [2, 3], Distribution::Default, &device);

        let stub = DynTensor::new(source.clone());

        let slice = stub
            .try_slice_dyn(&vec![Slice::new(0, None, 1), Slice::new(1, None, 1)])
            .unwrap();
        assert_eq!(slice.shape(), [2, 2].into());
        slice
            .downcast_clone::<2, Float>()
            .unwrap()
            .to_data()
            .assert_eq(&source.clone().slice(s![.., 1..]).to_data(), true);
    }

    /// `[[0, 1, 2], [3, 4, 5]]` as a float [`DynTensor`].
    fn arange_2x3(device: &Device) -> DynTensor {
        Tensor::arange(0..6, device).reshape([2, 3]).float().into()
    }

    /// `slice_assign` writes values into the slice and keeps the shape.
    #[test]
    #[serial]
    fn test_slice_assign() {
        let (device, _memory) = guarded_performance_device();

        let values: Tensor<2> = Tensor::zeros([2, 1], &device);
        let result = arange_2x3(&device).slice_assign::<2, _, _>(s![.., 1..2], values);
        assert_eq!(result.shape(), [2, 3].into());
        result.into_data().assert_eq(
            &TensorData::from([[0.0f32, 0.0, 2.0], [3.0, 0.0, 5.0]]),
            true,
        );
    }

    /// `slice_assign` casts values of another kind to the tensor's, which keeps
    /// its kind.
    #[test]
    #[serial]
    fn test_slice_assign_casts_values() {
        let (device, _memory) = guarded_performance_device();

        let values: Tensor<2, Int> = Tensor::from_data([[9], [9]], &device);
        let result = arange_2x3(&device)
            .try_slice_assign::<2, _, _>(s![.., 0..1], values)
            .unwrap();
        assert_eq!(result.kind(), TensorKindDesc::Float);
        result.into_data().assert_eq(
            &TensorData::from([[9.0f32, 1.0, 2.0], [9.0, 4.0, 5.0]]),
            true,
        );
    }

    /// `try_from_data` keeps a float or int `data`'s dtype, not the device's
    /// default, and `into_data` gives it back; `TensorData`'s `into_values`
    /// does the same.
    #[test]
    #[serial]
    fn test_from_data_keeps_the_dtype() {
        let (device, _memory) = guarded_performance_device();

        let half = TensorData::from([[1.0f32, -2.5], [0.5, 4.0]]).convert::<f16>();
        let ints = TensorData::from([[1i64, 2], [3, 4]]).convert::<u8>();
        for data in [half, ints] {
            let dtype = data.dtype();
            let tensor = DynTensor::try_from_data(data.clone(), &device).unwrap();
            assert_eq!(tensor.dtype(), dtype);
            let back = tensor.into_data();
            assert_eq!(back.dtype(), dtype);
            back.assert_eq(&data, true);
            assert_eq!(data.into_values(&device).unwrap().dtype(), dtype);
        }
    }

    /// `slice_assign` takes its values as `TensorData` too.
    #[test]
    #[serial]
    fn test_slice_assign_tensor_data() {
        let (device, _memory) = guarded_performance_device();

        let result: DynTensor = arange_2x3(&device)
            .slice_assign::<2, _, _>(s![0..1, ..], TensorData::from([[7.0f32, 7.0, 7.0]]));
        result.into_data().assert_eq(
            &TensorData::from([[7.0f32, 7.0, 7.0], [3.0, 4.0, 5.0]]),
            true,
        );
    }

    /// `slice_assign` writes int values into an int tensor.
    #[test]
    #[serial]
    fn test_slice_assign_int() {
        let (device, _memory) = guarded_performance_device();

        let source: Tensor<1, Int> = Tensor::arange(0..4, &device);
        let values: Tensor<1, Int> = Tensor::from_data([8, 9], &device);
        DynTensor::new(source)
            .try_slice_assign::<1, _, _>(s![1..3], values)
            .unwrap()
            .into_data()
            .convert::<i64>()
            .assert_eq(&TensorData::from([0i64, 8, 9, 3]), false);
    }

    /// `slice_assign` writes bool values into a bool tensor.
    #[test]
    #[serial]
    fn test_slice_assign_bool() {
        let (device, _memory) = guarded_performance_device();

        let source: Tensor<1, Bool> = Tensor::from_data([false, false, false], &device);
        let values: Tensor<1, Bool> = Tensor::from_data([true], &device);

        DynTensor::new(source)
            .slice_assign::<1, _, _>(s![2..3], values)
            .into_data()
            .assert_eq(&TensorData::from([false, false, true]), false);
    }

    /// `try_slice_assign` refuses values of another rank as a
    /// `ConstraintError`, and a slice of another rank as
    /// `SlicingError::InvalidRank`.
    #[test]
    #[serial]
    fn test_slice_assign_rank_errors() {
        let (device, _memory) = guarded_performance_device();

        let values: Tensor<1> = Tensor::zeros([3], &device);
        ErrorMatcher::constraint()
            .message_contains("values rank (1) must be == tensor rank (2)")
            .has_cause::<ConstraintError>()
            .assert_err(&arange_2x3(&device).try_slice_assign::<2, _, _>(s![0..1, ..], values));

        let values: Tensor<2> = Tensor::zeros([1, 3], &device);
        ErrorMatcher::constraint()
            .cause(predicate("InvalidRank", |e: &SlicingError| {
                matches!(e, SlicingError::InvalidRank { .. })
            }))
            .assert_err(&arange_2x3(&device).try_slice_assign::<1, _, _>(s![0..1], values));
    }

    /// `try_slice_assign` refuses a slice past the tensor's bounds as
    /// `SlicingError::OutOfBounds`.
    #[test]
    #[serial]
    fn test_slice_assign_out_of_bounds() {
        let (device, _memory) = guarded_performance_device();

        let values: Tensor<2> = Tensor::zeros([1, 3], &device);
        ErrorMatcher::constraint()
            .cause(predicate("OutOfBounds", |e: &SlicingError| {
                matches!(e, SlicingError::OutOfBounds { .. })
            }))
            .assert_err(&arange_2x3(&device).try_slice_assign::<2, _, _>(s![5..6, ..], values));
    }

    /// `slice_assign_dyn` writes values into the slice the runtime `Slice`s
    /// name.
    #[test]
    #[serial]
    fn test_slice_assign_dyn() {
        let (device, _memory) = guarded_performance_device();

        let values: Tensor<2> = Tensor::ones([1, 3], &device);
        arange_2x3(&device)
            .slice_assign_dyn(&[Slice::new(1, None, 1), Slice::full()], values)
            .into_data()
            .assert_eq(
                &TensorData::from([[0.0f32, 1.0, 2.0], [1.0, 1.0, 1.0]]),
                true,
            );
    }

    /// `slice_assign_dyn` with fewer slices than axes takes the rest whole.
    #[test]
    #[serial]
    fn test_slice_assign_dyn_partial_slices() {
        let (device, _memory) = guarded_performance_device();

        let values: Tensor<2> = Tensor::ones([1, 3], &device);
        arange_2x3(&device)
            .try_slice_assign_dyn(&[Slice::new(0, Some(1), 1)], values)
            .unwrap()
            .into_data()
            .assert_eq(
                &TensorData::from([[1.0f32, 1.0, 1.0], [3.0, 4.0, 5.0]]),
                true,
            );
    }

    /// `try_slice_assign_dyn` refuses more slices than axes as
    /// `SlicingError::InvalidRank`.
    #[test]
    #[serial]
    fn test_slice_assign_dyn_too_many_slices() {
        let (device, _memory) = guarded_performance_device();

        let values: Tensor<2> = Tensor::ones([2, 3], &device);
        ErrorMatcher::constraint()
            .cause(predicate("InvalidRank", |e: &SlicingError| {
                matches!(e, SlicingError::InvalidRank { .. })
            }))
            .assert_err(
                &arange_2x3(&device)
                    .try_slice_assign_dyn(&[Slice::full(), Slice::full(), Slice::full()], values),
            );
    }

    /// Data of a rank a `DynTensor` doesn't hold: a scalar, rank 0.
    fn scalar_data() -> TensorData {
        TensorData::new(vec![1.0f32], Shape::new([0usize; 0]))
    }

    /// `try_from_data` refuses data of a rank a `DynTensor` doesn't hold as
    /// `Unsupported`.
    #[test]
    fn test_try_from_data_refuses_rank_zero() {
        let device = cpu_device();

        ErrorMatcher::unsupported()
            .message_contains("rank 0 is not supported")
            .assert_err(&DynTensor::try_from_data(scalar_data(), &device));
    }

    /// `from_data`, the panicking twin of `try_from_data`, panics on data of
    /// a rank a `DynTensor` doesn't hold.
    #[test]
    #[should_panic(expected = "rank 0 is not supported")]
    fn test_from_data_panics_on_rank_zero() {
        DynTensor::from_data(scalar_data(), &cpu_device());
    }

    /// `slice`, the panicking twin of `try_slice`, panics on a slice past the
    /// tensor's bounds.
    #[test]
    #[should_panic(expected = "slices out of bounds")]
    fn test_slice_panics_out_of_bounds() {
        let device = cpu_device();

        arange_2x3(&device).slice(s![5..6, ..]);
    }

    /// A `TensorRankType` from a `DynTensor` of each kind carries its kind,
    /// dtype and rank, and its `to_desc` round-trips with the shape and size.
    #[test]
    #[serial]
    fn test_tensor_rank_desc() {
        let (device, _memory) = guarded_performance_device();

        // Float
        {
            // Tensor
            let tensor: Tensor<2> = Tensor::ones([2, 3], &device);
            let dtensor = DynTensor::new(tensor);
            let dtype = dtensor.dtype();

            let rank_desc: TensorRankType = TensorRankType::from(&dtensor);
            assert_eq!(rank_desc.kind(), TensorKindDesc::Float);
            assert_eq!(rank_desc.dtype(), dtype);
            assert_eq!(rank_desc.rank(), 2);
            assert_eq!(rank_desc.size_estimate(6), dtype.size() * 2 * 3);

            let desc = rank_desc.to_desc(Shape::new([2, 3]));
            assert_eq!(desc.to_rank_type(), rank_desc);
            assert_eq!(desc.kind(), TensorKindDesc::Float);
            assert_eq!(desc.dtype(), dtype);
            assert_eq!(desc.shape(), &Shape::new([2, 3]));
            assert_eq!(desc.rank(), 2);
            assert_eq!(desc.size_estimate(), dtype.size() * 2 * 3);
        }

        // Int
        {
            // Tensor
            let tensor: Tensor<2, Int> = Tensor::ones([2, 3], &device);
            let dtensor = DynTensor::new(tensor);
            let dtype = dtensor.dtype();

            let rank_desc: TensorRankType = TensorRankType::from(&dtensor);
            assert_eq!(rank_desc.kind(), TensorKindDesc::Int);
            assert_eq!(rank_desc.dtype(), dtype);
            assert_eq!(rank_desc.rank(), 2);
            assert_eq!(rank_desc.size_estimate(6), dtype.size() * 2 * 3);

            let desc = rank_desc.to_desc(Shape::new([2, 3]));
            assert_eq!(desc.to_rank_type(), rank_desc);
            assert_eq!(desc.kind(), TensorKindDesc::Int);
            assert_eq!(desc.dtype(), dtype);
            assert_eq!(desc.shape(), &Shape::new([2, 3]));
            assert_eq!(desc.rank(), 2);
            assert_eq!(desc.size_estimate(), dtype.size() * 2 * 3);
        }

        // Bool
        {
            // Tensor
            let tensor: Tensor<2, Bool> = Tensor::zeros([2, 3], &device);
            let dtensor = DynTensor::new(tensor);
            let dtype = dtensor.dtype();

            let rank_desc: TensorRankType = TensorRankType::from(&dtensor);
            assert_eq!(rank_desc.kind(), TensorKindDesc::Bool);
            assert_eq!(rank_desc.dtype(), dtype);
            assert_eq!(rank_desc.rank(), 2);
            assert_eq!(rank_desc.size_estimate(6), dtype.size() * 2 * 3);

            let desc = rank_desc.to_desc(Shape::new([2, 3]));
            assert_eq!(desc.to_rank_type(), rank_desc);
            assert_eq!(desc.kind(), TensorKindDesc::Bool);
            assert_eq!(desc.dtype(), dtype);
            assert_eq!(desc.shape(), &Shape::new([2, 3]));
            assert_eq!(desc.rank(), 2);
            assert_eq!(desc.size_estimate(), dtype.size() * 2 * 3);
        }
    }
}
