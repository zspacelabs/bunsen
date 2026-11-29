use core::{
    fmt::Debug,
    ops::Deref,
};

use burn::{
    Tensor,
    prelude::{
        Shape,
        TensorData,
    },
    tensor::{
        DType,
        kind::{
            Basic,
            TensorKind,
        },
    },
};

use crate::burner::descriptors::{
    ParamDesc,
    TensorKindDesc,
};

/// This is a kind/type + rank slot description for [`Tensor`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct TensorRankType {
    /// Kind of the tensor.
    kind: TensorKindDesc,

    /// Data type of the tensor.
    dtype: DType,

    /// Rank of the tensor.
    rank: usize,
}

impl TensorRankType {
    /// Construct from `&Tensor`.
    ///
    /// Exists to force better error messages for `Self::from(tensor)`.
    pub fn from_tensor<const R: usize, K>(tensor: &Tensor<R, K>) -> Self
    where
        K: Basic + TensorKind,
    {
        Self {
            kind: TensorKindDesc::for_kind::<K>(),
            dtype: tensor.dtype(),
            rank: tensor.rank(),
        }
    }

    /// Construct from `&TensorData`.
    ///
    /// Exists to force better error messages for `Self::from(data)`.
    pub fn from_tensor_data(data: &TensorData) -> Self {
        Self::new(data.dtype(), data.shape().rank())
    }
}

impl<const R: usize, K> From<&Tensor<R, K>> for TensorRankType
where
    K: Basic + TensorKind,
{
    fn from(tensor: &Tensor<R, K>) -> Self {
        Self::from_tensor(tensor)
    }
}

impl From<&TensorData> for TensorRankType {
    fn from(data: &TensorData) -> Self {
        Self::from_tensor_data(data)
    }
}

impl TensorRankType {
    /// Creates a new `TensorDesc`.
    pub fn new(
        dtype: DType,
        rank: usize,
    ) -> Self {
        let kind = dtype.into();
        Self { kind, dtype, rank }
    }

    /// The [`TensorKindDesc`] kind wrapper.
    pub fn kind(&self) -> TensorKindDesc {
        self.kind
    }

    /// The [`DType`] dtype wrapper.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// The rank (number of dimensions).
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// The estimated size of the tensor.
    /// This ignores alignment, padding, and metadata.
    pub fn size_estimate(
        &self,
        num_elements: usize,
    ) -> usize {
        num_elements * self.dtype.size()
    }

    /// Creates a new [`TensorDesc`] from the given shape.
    pub fn to_desc(
        &self,
        shape: impl Into<Shape>,
    ) -> TensorDesc {
        let shape = shape.into();
        assert_eq!(shape.rank(), self.rank);
        TensorDesc {
            kind: self.kind,
            dtype: self.dtype,
            shape,
        }
    }
}

/// This is meta-descriptor for a [`Tensor`].
///
/// This also delegates the [`Shape`] api through [`Deref`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct TensorDesc {
    /// Kind of the tensor.
    kind: TensorKindDesc,

    /// Data type of the tensor.
    dtype: DType,

    /// [`Shape`] of the tensor.
    shape: Shape,
}

impl TensorDesc {
    /// Construct from `&Tensor`.
    ///
    /// Exists to force better error messages for `Self::from(tensor)`.
    pub fn from_tensor<const R: usize, K>(tensor: &Tensor<R, K>) -> Self
    where
        K: Basic + TensorKind,
    {
        Self {
            kind: TensorKindDesc::for_kind::<K>(),
            dtype: tensor.dtype(),
            shape: tensor.shape(),
        }
    }

    /// Construct from `&TensorData`.
    ///
    /// Exists to force better error messages for `Self::from(data)`.
    pub fn from_tensor_data(data: &TensorData) -> Self {
        Self::new(data.dtype(), data.shape().clone())
    }
}

impl<const R: usize, K> From<&Tensor<R, K>> for TensorDesc
where
    K: Basic + TensorKind,
{
    fn from(param: &Tensor<R, K>) -> Self {
        Self::from_tensor(param)
    }
}

impl From<&TensorData> for TensorDesc {
    fn from(data: &TensorData) -> Self {
        Self::from_tensor_data(data)
    }
}

impl Deref for TensorDesc {
    type Target = Shape;

    fn deref(&self) -> &Self::Target {
        &self.shape
    }
}

impl From<TensorDesc> for TensorRankType {
    fn from(desc: TensorDesc) -> Self {
        desc.to_rank_type()
    }
}

impl From<&TensorDesc> for TensorRankType {
    fn from(desc: &TensorDesc) -> Self {
        desc.to_rank_type()
    }
}

impl TensorDesc {
    /// Creates a new `TensorDesc`.
    pub fn new(
        dtype: DType,
        shape: Shape,
    ) -> Self {
        let kind = dtype.into();
        Self { kind, dtype, shape }
    }

    /// The [`TensorKindDesc`] kind wrapper.
    pub fn kind(&self) -> TensorKindDesc {
        self.kind
    }

    /// The dtype.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// The shape.
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// The estimated size of the tensor.
    /// This ignores alignment, padding, and metadata.
    pub fn size_estimate(&self) -> usize {
        self.num_elements() * self.dtype.size()
    }

    /// Creates a [`TensorRankType`] from the tensor descriptor.
    pub fn to_rank_type(&self) -> TensorRankType {
        TensorRankType {
            kind: self.kind,
            dtype: self.dtype,
            rank: self.rank(),
        }
    }
}

/// A type alias for a [`ParamDesc`] of a [`TensorDesc`].
pub type TensorParamDesc = ParamDesc<TensorDesc>;

#[cfg(test)]
#[allow(unused)]
mod tests {
    use burn::prelude::{
        Bool,
        Float,
        Int,
    };
    use serial_test::serial;

    use super::*;
    use crate::support::testing::{
        DeviceMemoryGuard,
        guarded_performance_device,
        performance_device,
    };

    /// `TensorDesc` is `Send`.
    #[test]
    fn test_is_send() {
        fn is_send<T: Send>(obj: &T) {}
        is_send(&TensorDesc {
            kind: TensorKindDesc::Float,
            dtype: DType::F32,
            shape: Shape::new([2, 3]),
        });
    }

    /// `TensorDesc` is `Sync`.
    #[test]
    fn test_is_sync() {
        fn is_sync<T: Sync>(obj: &T) {}
        is_sync(&TensorDesc {
            kind: TensorKindDesc::Float,
            dtype: DType::F32,
            shape: Shape::new([2, 3]),
        });
    }

    /// A `TensorRankType` from a float tensor, or its `TensorData`, carries
    /// kind `Float`, its dtype and rank, and its `to_desc` round-trips with
    /// the shape and size.
    #[test]
    #[serial]
    fn test_tensor_rank_desc_float() {
        let (device, _memory) = guarded_performance_device();

        // Float
        {
            // Tensor
            let tensor: Tensor<2> = Tensor::ones([2, 3], &device);
            {
                let dtype = tensor.dtype();

                let rank_desc: TensorRankType = TensorRankType::from(&tensor);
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

            // TensorData
            let data: TensorData = tensor.to_data();
            {
                let dtype = data.dtype();

                let rank_desc: TensorRankType = TensorRankType::from(&data);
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
        }
    }

    /// A `TensorRankType` from an int tensor, or its `TensorData`, carries
    /// kind `Int`, its dtype and rank, and its `to_desc` round-trips with
    /// the shape and size.
    #[test]
    #[serial]
    fn test_tensor_rank_desc_int() {
        let (device, _memory) = guarded_performance_device();

        // Int
        {
            // Tensor
            let tensor: Tensor<2, Int> = Tensor::ones([2, 3], &device);
            {
                let dtype = tensor.dtype();

                let rank_desc: TensorRankType = TensorRankType::from(&tensor);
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

            // TensorData
            let data = tensor.to_data();
            {
                let dtype = data.dtype();

                let rank_desc: TensorRankType = TensorRankType::from(&data);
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
        }
    }

    /// A `TensorRankType` from a bool tensor, or its `TensorData`, carries
    /// kind `Bool`, its dtype and rank, and its `to_desc` round-trips with
    /// the shape and size.
    #[test]
    #[serial]
    fn test_tensor_rank_desc_bool() {
        let (device, _memory) = guarded_performance_device();

        // Bool
        {
            // Tensor
            let tensor: Tensor<2, Bool> = Tensor::zeros([2, 3], &device);
            {
                let dtype = tensor.dtype();

                let rank_desc: TensorRankType = TensorRankType::from(&tensor);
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

            // TensorData
            let data = tensor.to_data();
            {
                let dtype = data.dtype();

                let rank_desc: TensorRankType = TensorRankType::from(&data);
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
}
