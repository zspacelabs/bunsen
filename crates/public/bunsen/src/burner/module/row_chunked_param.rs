//! A parameter whole, or in chunks along its first axis.

use alloc::vec::Vec;

use burn::{
    Tensor,
    module::{
        Module,
        Param,
    },
    tensor::{
        DType,
        Device,
    },
};

use crate::burner::{
    device::max_buffer_bytes,
    tensor::{
        device_float_dtype,
        param_float_dtype,
    },
};

/// A parameter whole, or in chunks along its first axis: its row ranges, in
/// order, each a parameter of its own. A parameter larger than one buffer of
/// its device holds ([`max_buffer_bytes`]: wgpu's 2 GiB) is chunked, so it
/// loads and runs where it would not fit whole; a block over it computes
/// the same values either way.
///
/// A store that skips enum variants sees a whole parameter at its own path
/// (`embedding.weight`), and a chunked one's chunks under it by index
/// (`embedding.weight.0`, `embedding.weight.1`, ...). A load splits a stored
/// whole tensor into the chunks
/// ([`apply_named_tensors`](crate::data::formats::apply_named_tensors)).
///
/// [`TokenTable`](crate::blocks::transformers::embedding::TokenTable) is
/// the rank-2 one; an
/// [`ExpertStack`](crate::blocks::transformers::moe::experts::ExpertStack)'s
/// two weights are rank-3 ones, chunked by experts.
#[derive(Module, Debug)]
pub enum RowChunkedParam<const D: usize> {
    /// The parameter, one tensor.
    Whole(Param<Tensor<D>>),

    /// The parameter's row ranges, in order.
    Chunked(Vec<Param<Tensor<D>>>),
}

impl<const D: usize> From<Tensor<D>> for RowChunkedParam<D> {
    fn from(tensor: Tensor<D>) -> Self {
        Self::Whole(Param::from_tensor(tensor))
    }
}

impl<const D: usize> RowChunkedParam<D> {
    /// A parameter of `n_rows` rows in chunks of `chunk_rows` (the last
    /// holding the rest), each built by `init` from its rows; whole when
    /// `chunk_rows` is `None` or not below `n_rows`.
    ///
    /// # Panics
    /// If `chunk_rows` is `Some(0)`.
    pub fn init_rows(
        n_rows: usize,
        chunk_rows: Option<usize>,
        mut init: impl FnMut(usize) -> Param<Tensor<D>>,
    ) -> Self {
        assert_ne!(chunk_rows, Some(0), "a chunk of no rows");
        match chunk_rows {
            Some(rows) if rows < n_rows => Self::Chunked(
                chunk_bounds(n_rows, rows)
                    .map(|(lo, hi)| init(hi - lo))
                    .collect(),
            ),
            _ => Self::Whole(init(n_rows)),
        }
    }

    /// The parameters: the one, or the chunks in order.
    pub fn params(&self) -> &[Param<Tensor<D>>] {
        match self {
            Self::Whole(param) => core::slice::from_ref(param),
            Self::Chunked(chunks) => chunks,
        }
    }

    /// The rows of each of [`params`](Self::params).
    pub fn chunk_rows(&self) -> Vec<usize> {
        self.params()
            .iter()
            .map(|p| p.lazy_shape().dims::<D>()[0])
            .collect()
    }

    /// The rows, over every chunk.
    pub fn n_rows(&self) -> usize {
        self.chunk_rows().iter().sum()
    }

    /// The shape, its rows over every chunk.
    pub fn dims(&self) -> [usize; D] {
        let mut dims = self.params()[0].lazy_shape().dims::<D>();
        dims[0] = self.n_rows();
        dims
    }

    /// The float dtype (the first parameter's).
    pub fn dtype(&self) -> DType {
        param_float_dtype(&self.params()[0])
    }

    /// Each chunk's value, in order: the one for a whole parameter.
    pub fn vals(&self) -> Vec<Tensor<D>> {
        self.params().iter().map(Param::val).collect()
    }
}

/// The rows per chunk a parameter of `n_rows` rows of `row_elements`
/// elements each needs on `device`, or `None` when one buffer holds it
/// whole.
///
/// The rows are sized in float32, or the device's float if wider: a load
/// may widen a stored half parameter to float32, never past it. The chunks
/// are as even as the device's [`max_buffer_bytes`] allows.
pub fn chunk_rows_for(
    n_rows: usize,
    row_elements: usize,
    device: &Device,
) -> Option<usize> {
    let element = device_float_dtype(device).size().max(DType::F32.size());
    chunk_rows_under(n_rows, row_elements * element, max_buffer_bytes(device)?)
}

/// The rows per chunk, as even as `max_bytes` allows, of `n_rows` rows of
/// `row_bytes` each; `None` when they fit in one.
pub fn chunk_rows_under(
    n_rows: usize,
    row_bytes: usize,
    max_bytes: u64,
) -> Option<usize> {
    let (n, row) = (n_rows as u64, row_bytes as u64);
    if n * row <= max_bytes {
        return None;
    }
    let chunks = n.div_ceil((max_bytes / row).max(1));
    Some(n.div_ceil(chunks) as usize)
}

/// `(first, past_last)` rows of each chunk of `n_rows` rows in chunks of
/// `rows` (the last holding the rest).
pub fn chunk_bounds(
    n_rows: usize,
    rows: usize,
) -> impl Iterator<Item = (usize, usize)> {
    (0..n_rows)
        .step_by(rows)
        .map(move |lo| (lo, (lo + rows).min(n_rows)))
}

#[cfg(test)]
mod tests {
    use burn::tensor::Distribution;
    use serial_test::serial;

    use super::*;
    use crate::support::testing::{
        cpu_device,
        seeded_tensor,
    };

    /// Chunks of `rows` hold the rows in order, the last the rest; rows at
    /// or past the whole are one parameter.
    #[test]
    #[serial]
    fn test_init_rows() {
        let device = cpu_device();
        let init = |rows: Option<usize>| {
            RowChunkedParam::<3>::init_rows(7, rows, |n| {
                Param::from_tensor(seeded_tensor(1, [n, 2, 3], Distribution::Default, &device))
            })
        };
        let chunked = init(Some(3));
        assert_eq!(chunked.chunk_rows(), [3, 3, 1]);
        assert_eq!(chunked.dims(), [7, 2, 3]);
        assert_eq!(chunked.vals().len(), 3);
        for rows in [None, Some(7), Some(9)] {
            assert!(matches!(init(rows), RowChunkedParam::Whole(_)));
        }
    }

    /// The CPU holds any parameter whole. Under wgpu's cap, a float32
    /// parameter over it splits into the fewest even chunks under it; one
    /// under it, or exactly at it, stays whole; a row over it is a chunk of
    /// its own.
    #[test]
    fn test_chunk_rows_for() {
        use crate::burner::device::WGPU_MAX_BUFFER_BYTES as MAX;

        assert_eq!(chunk_rows_for(262208, 2560, &cpu_device()), None);
        // gemma-3-4b's token table: 2,685,009,920 bytes, two chunks of 131104
        // rows.
        assert_eq!(chunk_rows_under(262208, 2560 * 4, MAX), Some(131104));
        // gemma-2-2b's: 2,359,296,000 bytes, two chunks of 128000 rows.
        assert_eq!(chunk_rows_under(256000, 2304 * 4, MAX), Some(128000));
        // Qwen3-0.6B's: 622,329,856 bytes, whole.
        assert_eq!(chunk_rows_under(151936, 1024 * 4, MAX), None);
        assert_eq!(chunk_rows_under(4, 4, 16), None);
        assert_eq!(chunk_rows_under(5, 4, 16), Some(3));
        assert_eq!(chunk_rows_under(3, 32, 16), Some(1));
        assert_eq!(
            chunk_bounds(7, 3).collect::<Vec<_>>(),
            [(0, 3), (3, 6), (6, 7)]
        );
    }

    /// A store that skips enum variants sees a whole parameter at its path
    /// and a chunked one's chunks under it.
    #[cfg(feature = "store")]
    #[test]
    #[serial]
    fn test_store_paths() {
        use alloc::string::String;

        use burn::store::ModuleSnapshot;

        #[derive(Module, Debug)]
        struct Holder {
            weight: RowChunkedParam<3>,
        }
        let device = cpu_device();
        let paths = |rows: Option<usize>| -> Vec<String> {
            Holder {
                weight: RowChunkedParam::init_rows(7, rows, |n| {
                    Param::from_tensor(seeded_tensor(1, [n, 2, 3], Distribution::Default, &device))
                }),
            }
            .collect(None, None, true)
            .into_iter()
            .map(|t| t.name)
            .collect()
        };
        assert_eq!(paths(None), ["weight"]);
        assert_eq!(paths(Some(3)), ["weight.0", "weight.1", "weight.2"]);
    }
}
