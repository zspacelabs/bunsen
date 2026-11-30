//! A token table, whole or in row chunks.

use alloc::vec::Vec;

use burn::{
    Tensor,
    config::Config,
    module::{
        Module,
        Param,
    },
    nn::Initializer,
    prelude::{
        Bool,
        Int,
    },
    tensor::{
        DType,
        Device,
    },
};

use crate::{
    burner::{
        device::max_buffer_bytes,
        module::ModuleInit,
        tensor::{
            device_float_dtype,
            param_float_dtype,
        },
    },
    errors::{
        BunsenResult,
        ConstraintError,
        Rule,
    },
    ops::embedding::unembed,
};

/// Common meta for [`TokenTable`] and [`TokenTableConfig`].
pub trait TokenTableMeta {
    /// The table's rows: a vocabulary.
    fn n_rows(&self) -> usize;

    /// The table's columns: the width of a row.
    fn d_model(&self) -> usize;
}

/// Config for [`TokenTable`].
#[derive(Config, Debug)]
pub struct TokenTableConfig {
    /// The table's rows.
    pub n_rows: usize,

    /// The width of a row.
    pub d_model: usize,

    /// The rows of each chunk but the last, which holds the rest; `None`,
    /// as the device needs ([`chunk_rows_for`]). A table of at most this
    /// many rows is whole.
    #[config(default = "None")]
    pub chunk_rows: Option<usize>,

    /// The table's initializer.
    #[config(default = "Initializer::Normal { mean: 0.0, std: 1.0 }")]
    pub initializer: Initializer,
}

impl TokenTableMeta for TokenTableConfig {
    fn n_rows(&self) -> usize {
        self.n_rows
    }

    fn d_model(&self) -> usize {
        self.d_model
    }
}

impl TokenTableConfig {
    /// `rows` of the table, from its initializer, its fans those of a
    /// projection from `d_model` onto `n_rows` (a head's): a chunk draws as
    /// the whole table would.
    fn init_rows(
        &self,
        rows: usize,
        device: &Device,
    ) -> Param<Tensor<2>> {
        self.initializer.init_with(
            [rows, self.d_model],
            Some(self.d_model),
            Some(self.n_rows),
            device,
        )
    }
}

impl ModuleInit<TokenTable> for TokenTableConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<TokenTable> {
        let rows = match self.chunk_rows {
            Some(0) => {
                return Err(ConstraintError::new(
                    "TokenTableConfig",
                    "chunk_rows",
                    Rule::Custom("a chunk of no rows".into()),
                )
                .into());
            }
            Some(rows) => Some(rows),
            None => chunk_rows_for(self.n_rows, self.d_model, device),
        };
        Ok(match rows {
            Some(rows) if rows < self.n_rows => TokenTable::Chunked(
                chunk_bounds(self.n_rows, rows)
                    .map(|(lo, hi)| self.init_rows(hi - lo, device))
                    .collect(),
            ),
            _ => TokenTable::Whole(self.init_rows(self.n_rows, device)),
        })
    }
}

/// The rows per chunk an `[n_rows, d_model]` table needs on `device`, or
/// `None` when one buffer holds it whole.
///
/// The table is sized in float32, or the device's float if wider: a load
/// may widen a stored half table to float32, never past it. The chunks are as
/// even as the device's [`max_buffer_bytes`] allows.
pub fn chunk_rows_for(
    n_rows: usize,
    d_model: usize,
    device: &Device,
) -> Option<usize> {
    let element = device_float_dtype(device).size().max(DType::F32.size());
    chunk_rows_under(n_rows, d_model * element, max_buffer_bytes(device)?)
}

/// The rows per chunk, as even as `max_bytes` allows, of `n_rows` rows of
/// `row_bytes` each; `None` when they fit in one.
fn chunk_rows_under(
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
fn chunk_bounds(
    n_rows: usize,
    rows: usize,
) -> impl Iterator<Item = (usize, usize)> {
    (0..n_rows)
        .step_by(rows)
        .map(move |lo| (lo, (lo + rows).min(n_rows)))
}

/// A `[n_rows, d_model]` table: rows looked up by id (a token embedding), or
/// projected onto (a head's logits).
///
/// Whole, it is one parameter. A table larger than one buffer of its
/// device holds (a float32 table of a 256k vocabulary, on wgpu's 2 GiB
/// buffers; [`max_buffer_bytes`]) is chunked: row ranges, in order, each its
/// own parameter. Either form computes the same values:
/// [`lookup`](Self::lookup) gathers each row from the chunk that holds it,
/// and [`unembed`](Self::unembed) projects onto each chunk and joins the
/// logits.
///
/// A store that skips enum variants sees a whole table at its own path, as a
/// bare parameter (`embedding.weight`), and a chunked one's chunks under it
/// by index (`embedding.weight.0`, `embedding.weight.1`, ...).
///
/// Built by [`TokenTableConfig`].
#[derive(Module, Debug)]
pub enum TokenTable {
    /// `[n_rows, d_model]`, one parameter.
    Whole(Param<Tensor<2>>),

    /// The table's row ranges, in order: `[rows, d_model]` each.
    Chunked(Vec<Param<Tensor<2>>>),
}

impl TokenTableMeta for TokenTable {
    fn n_rows(&self) -> usize {
        self.chunk_rows().iter().sum()
    }

    fn d_model(&self) -> usize {
        self.params()[0].lazy_shape().dims::<2>()[1]
    }
}

impl From<Tensor<2>> for TokenTable {
    fn from(table: Tensor<2>) -> Self {
        Self::Whole(Param::from_tensor(table))
    }
}

impl TokenTable {
    /// The table's parameters: the one, or its chunks in order.
    pub fn params(&self) -> &[Param<Tensor<2>>] {
        match self {
            Self::Whole(table) => core::slice::from_ref(table),
            Self::Chunked(chunks) => chunks,
        }
    }

    /// The rows of each of [`params`](Self::params).
    pub fn chunk_rows(&self) -> Vec<usize> {
        self.params()
            .iter()
            .map(|p| p.lazy_shape().dims::<2>()[0])
            .collect()
    }

    /// The table's float dtype (its first parameter's).
    pub fn dtype(&self) -> DType {
        param_float_dtype(&self.params()[0])
    }

    /// The rows of `ids`.
    ///
    /// # Arguments
    /// * `ids` - `[batch, seq]`, each in `0..n_rows`.
    ///
    /// # Returns
    /// `[batch, seq, d_model]`.
    pub fn lookup(
        &self,
        ids: Tensor<2, Int>,
    ) -> Tensor<3> {
        let chunks = match self {
            Self::Whole(table) => return burn::tensor::module::embedding(table.val(), ids),
            Self::Chunked(chunks) => chunks,
        };
        let [batch, seq] = ids.dims();
        let d_model = self.d_model();
        let mut lo = 0i64;
        let mut rows: Option<Tensor<3>> = None;
        for chunk in chunks {
            let n = chunk.lazy_shape().dims::<2>()[0] as i64;
            // Each id gathers from every chunk, clamped into its range; the
            // chunks that do not hold it give zeros, so the sum is the row.
            let outside: Tensor<3, Bool> = ids
                .clone()
                .lower_elem(lo)
                .bool_or(ids.clone().greater_equal_elem(lo + n))
                .unsqueeze_dim::<3>(2)
                .expand([batch, seq, d_model]);
            let local = ids.clone().sub_scalar(lo).clamp(0, n - 1);
            let part = burn::tensor::module::embedding(chunk.val(), local).mask_fill(outside, 0.0);
            rows = Some(match rows {
                Some(rows) => rows + part,
                None => part,
            });
            lo += n;
        }
        rows.expect("a chunked table has a chunk")
    }

    /// `hidden` projected onto the table's rows: logits over its rows.
    ///
    /// # Arguments
    /// * `hidden` - `[batch, seq, d_model]`.
    ///
    /// # Returns
    /// `[batch, seq, n_rows]`.
    pub fn unembed(
        &self,
        hidden: Tensor<3>,
    ) -> Tensor<3> {
        match self {
            Self::Whole(table) => unembed(table.val(), hidden),
            Self::Chunked(chunks) => Tensor::cat(
                chunks
                    .iter()
                    .map(|chunk| unembed(chunk.val(), hidden.clone()))
                    .collect(),
                2,
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::{
        Distribution,
        s,
    };
    use serial_test::serial;

    use super::*;
    use crate::support::testing::{
        ROUNDING,
        assert_tensors_close,
        cpu_device,
        seeded_tensor,
    };

    /// A whole table, and the same rows in chunks of `rows`.
    fn whole_and_chunked(
        rows: usize,
        device: &Device,
    ) -> (TokenTable, TokenTable) {
        let table: Tensor<2> = seeded_tensor(11, [7, 3], Distribution::Default, device);
        let chunks = chunk_bounds(7, rows)
            .map(|(lo, hi)| Param::from_tensor(table.clone().slice(s![lo..hi, ..])))
            .collect();
        (TokenTable::from(table), TokenTable::Chunked(chunks))
    }

    /// A chunked table looks up the whole table's rows exactly, ids at
    /// every chunk's edges among them, and projects to its logits.
    #[test]
    #[serial]
    fn test_chunked_is_whole() {
        let device = cpu_device();
        for rows in [1, 2, 3, 6] {
            let (whole, chunked) = whole_and_chunked(rows, &device);
            assert_eq!(chunked.n_rows(), 7);
            assert_eq!(chunked.d_model(), 3);
            let ids = Tensor::<2, Int>::from_ints([[0, 1, 2, 3], [4, 5, 6, 0]], &device);
            chunked
                .lookup(ids.clone())
                .into_data()
                .assert_eq(&whole.lookup(ids).into_data(), true);
            let hidden: Tensor<3> = seeded_tensor(12, [2, 4, 3], Distribution::Default, &device);
            assert_tensors_close(
                &chunked.unembed(hidden.clone()),
                &whole.unembed(hidden),
                ROUNDING,
            );
        }
    }

    /// A config's chunk rows chunk the table, the last chunk holding the
    /// rest; as many rows as the table, or more, keep it whole, and no rows
    /// is refused.
    #[test]
    #[serial]
    fn test_config_chunks() {
        let device = cpu_device();
        let init = |rows: Option<usize>| -> BunsenResult<TokenTable> {
            TokenTableConfig::new(7, 3)
                .with_chunk_rows(rows)
                .try_init(&device)
        };
        assert_eq!(init(Some(3)).unwrap().chunk_rows(), [3, 3, 1]);
        assert!(matches!(init(Some(7)).unwrap(), TokenTable::Whole(_)));
        assert!(matches!(init(None).unwrap(), TokenTable::Whole(_)));
        assert!(
            init(Some(0))
                .unwrap_err()
                .to_string()
                .contains("a chunk of no rows")
        );
    }

    /// The CPU holds any table whole. Under wgpu's cap, a float32 table
    /// over it splits into the fewest even chunks under it; one under it, or
    /// exactly at it, stays whole; a row over it is a chunk of its own.
    #[test]
    fn test_chunk_rows_for() {
        use crate::burner::device::WGPU_MAX_BUFFER_BYTES as MAX;

        assert_eq!(chunk_rows_for(262208, 2560, &cpu_device()), None);
        // gemma-3-4b: 2,685,009,920 bytes, two chunks of 131104 rows.
        assert_eq!(chunk_rows_under(262208, 2560 * 4, MAX), Some(131104));
        // gemma-2-2b: 2,359,296,000 bytes, two chunks of 128000 rows.
        assert_eq!(chunk_rows_under(256000, 2304 * 4, MAX), Some(128000));
        // Qwen3-0.6B: 622,329,856 bytes, whole.
        assert_eq!(chunk_rows_under(151936, 1024 * 4, MAX), None);
        assert_eq!(chunk_rows_under(4, 4, 16), None);
        assert_eq!(chunk_rows_under(5, 4, 16), Some(3));
        assert_eq!(chunk_rows_under(3, 32, 16), Some(1));
    }

    /// A store that skips enum variants sees a whole table at its path and
    /// a chunked one's chunks under it.
    #[cfg(feature = "store")]
    #[test]
    #[serial]
    fn test_store_paths() {
        use burn::store::ModuleSnapshot;

        #[derive(Module, Debug)]
        struct Holder {
            weight: TokenTable,
        }
        let device = cpu_device();
        let paths = |table: TokenTable| -> Vec<String> {
            Holder { weight: table }
                .collect(None, None, true)
                .into_iter()
                .map(|t| t.name)
                .collect()
        };
        let (whole, chunked) = whole_and_chunked(3, &device);
        assert_eq!(paths(whole), ["weight"]);
        assert_eq!(paths(chunked), ["weight.0", "weight.1", "weight.2"]);
    }
}
