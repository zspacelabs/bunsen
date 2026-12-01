//! A token table, whole or in row chunks.

use burn::{
    Tensor,
    config::Config,
    module::Param,
    nn::Initializer,
    prelude::{
        Bool,
        Int,
    },
    tensor::Device,
};

use crate::{
    burner::module::{
        ModuleInit,
        RowChunkedParam,
        chunk_rows_for,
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
        Ok(TokenTable::init_rows(self.n_rows, rows, |n| {
            self.init_rows(n, device)
        }))
    }
}

/// A `[n_rows, d_model]` table: rows looked up by id (a token embedding), or
/// projected onto (a head's logits).
///
/// Whole, it is one parameter. A table larger than one buffer of its
/// device holds (a float32 table of a 256k vocabulary, on wgpu's 2 GiB
/// buffers) is chunked by rows ([`RowChunkedParam`], which says how a store
/// sees it). Either form computes the same values:
/// [`lookup`](RowChunkedParam::lookup) gathers each row from the chunk that
/// holds it, and [`unembed`](RowChunkedParam::unembed) projects onto each
/// chunk and joins the logits.
///
/// Built by [`TokenTableConfig`].
pub type TokenTable = RowChunkedParam<2>;

impl TokenTableMeta for TokenTable {
    fn n_rows(&self) -> usize {
        RowChunkedParam::n_rows(self)
    }

    fn d_model(&self) -> usize {
        self.params()[0].lazy_shape().dims::<2>()[1]
    }
}

/// A [`TokenTable`]'s lookup and projection.
impl RowChunkedParam<2> {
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
        let chunks = crate::burner::module::chunk_bounds(7, rows)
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
}
