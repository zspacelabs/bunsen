//! Relative position biases: the per-head bias an attention adds to its
//! scores for each query-key pair, by the pair's offset over a grid of
//! tokens.
//!
//! - [`RelativePositionBias`] is the bias of a window's offsets, a learnt table
//!   or a continuous position bias MLP ([`RelativePositionBiasConfig`]).
//! - [`GridPositionBias`] is one over a whole grid of tokens, with a class
//!   token before them or not: the bias a
//!   [`CausalSelfAttention`](super::csa::CausalSelfAttention) adds
//!   ([`position_bias`](super::csa::CausalSelfAttentionConfig::position_bias)).
//!
//! ## Discussion
//!
//! - Swin V1's window attention learns a table and Swin V2's computes its bias
//!   with a continuous position bias MLP, each over a window
//!   ([`WindowAttention`](super::window::WindowAttention)).
//! - `BEiT`'s attention learns a table over its whole patch grid, with three
//!   more rows for its class token (timm's `gen_relative_position_index`).

use burn::{
    config::Config,
    module::{
        Module,
        Param,
    },
    nn::{
        Linear,
        LinearConfig,
    },
    prelude::Tensor,
    tensor::{
        Device,
        Distribution,
        FloatDType,
        Int,
        activation::{
            relu,
            sigmoid,
        },
    },
};

use crate::{
    contracts::unpack_shape_contract,
    errors::{
        BunsenResult,
        ConstraintError,
        WithOkOrPanic,
    },
    ops::images::windows::{
        log_relative_coords_table,
        relative_position_index,
        relative_position_index_with_class_token,
    },
};

/// The per-head relative position bias an attention adds to its scores, over
/// a window of tokens: the config of a [`RelativePositionBias`].
///
/// A seam: each kind is a module of its own.
///
/// ## Discussion
///
/// timm names the [`Table`](Self::Table) `relative_position_bias_table`, and
/// the [`Cpb`](Self::Cpb) kind's `pretrained` window
/// `pretrained_window_size`.
#[derive(Config, Debug)]
pub enum RelativePositionBiasConfig {
    /// A learnt table, one row per offset of the window (and three more
    /// with a class token), one column per head.
    Table,

    /// A continuous position bias: an MLP (a `hidden`-wide `ReLU`
    /// layer, then one bias-free output per head) over the window's
    /// log-spaced offsets, `16 * sigmoid` of its output. The offsets are
    /// scaled by the `pretrained` window when the weights were trained at
    /// another.
    Cpb {
        /// The MLP's hidden width.
        hidden: usize,

        /// The window the weights were trained at, if not this one.
        pretrained: Option<[usize; 2]>,
    },
}

impl RelativePositionBiasConfig {
    /// A continuous position bias with a 512-wide MLP, its offsets scaled by
    /// `pretrained` if given.
    pub fn cpb(pretrained: Option<[usize; 2]>) -> Self {
        Self::Cpb {
            hidden: 512,
            pretrained,
        }
    }

    /// The bias of a `window`'s offsets for `heads` heads; with
    /// `class_token`, a table's three class token rows after them
    /// ([`relative_position_index_with_class_token`]).
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for a class
    /// token on a continuous position bias, which has no rows for it.
    pub fn try_init(
        &self,
        window: [usize; 2],
        heads: usize,
        class_token: bool,
        device: &Device,
    ) -> BunsenResult<RelativePositionBias> {
        let offsets = (2 * window[0] - 1) * (2 * window[1] - 1);
        Ok(match self {
            Self::Table => RelativePositionBias::Table(RelativePositionBiasTable {
                table: Param::from_tensor(Tensor::random(
                    [offsets + if class_token { 3 } else { 0 }, heads],
                    Distribution::Normal(0.0, 0.02),
                    device,
                )),
            }),
            Self::Cpb { hidden, pretrained } => {
                if class_token {
                    return Err(ConstraintError::custom(
                        "RelativePositionBiasConfig",
                        "Cpb",
                        "a continuous position bias has no class token entries",
                    )
                    .into());
                }
                RelativePositionBias::Cpb(ContinuousPositionBias {
                    linear1: LinearConfig::new(2, *hidden).init(device),
                    linear2: LinearConfig::new(*hidden, heads)
                        .with_bias(false)
                        .init(device),
                    coords: log_relative_coords_table(window, *pretrained, device),
                })
            }
        })
    }
}

/// A learnt relative position bias table; built by
/// [`RelativePositionBiasConfig::Table`].
#[derive(Module, Debug)]
pub struct RelativePositionBiasTable {
    /// `[(2 wh - 1) * (2 ww - 1), heads]`, three rows more with a class
    /// token.
    pub table: Param<Tensor<2>>,
}

/// A continuous position bias MLP; built by
/// [`RelativePositionBiasConfig::Cpb`].
///
/// ## Discussion
///
/// This is Swin V2's continuous position bias. timm names the layers
/// `cpb_mlp.0` ([`linear1`](Self::linear1)) and `cpb_mlp.2`
/// ([`linear2`](Self::linear2)).
#[derive(Module, Debug)]
pub struct ContinuousPositionBias {
    /// Offsets to the hidden layer.
    pub linear1: Linear,

    /// The hidden layer to one bias per head, no bias of its own.
    pub linear2: Linear,

    /// The window's log-spaced offsets, `[2 wh - 1, 2 ww - 1, 2]`: a
    /// constant.
    pub coords: Tensor<3>,
}

/// A per-head relative position bias over a window; built by
/// [`RelativePositionBiasConfig`].
// The CPB's two layers outweigh the table's one parameter; a block holds one
// bias, so the size gap costs nothing worth a box.
#[derive(Module, Debug)]
#[allow(clippy::large_enum_variant)]
pub enum RelativePositionBias {
    /// A learnt table.
    Table(RelativePositionBiasTable),

    /// A continuous position bias MLP.
    Cpb(ContinuousPositionBias),
}

impl RelativePositionBias {
    /// Each offset's bias per head, `[offsets, heads]`, in `dtype`.
    fn offset_table(
        &self,
        dtype: FloatDType,
    ) -> Tensor<2> {
        match self {
            Self::Table(t) => t.table.val().cast(dtype),
            Self::Cpb(c) => {
                let [rows, cols] = unpack_shape_contract!(
                    ["rows", "cols", 2],
                    &c.coords.dims(),
                    &["rows", "cols"]
                );
                let coords = c.coords.clone().cast(dtype).reshape([rows * cols, 2]);
                let hidden = relu(c.linear1.forward(coords));
                let bias = sigmoid(c.linear2.forward(hidden)) * 16.0;
                #[cfg(any(debug_assertions, test))]
                crate::contracts::assert_shape_contract_periodically!(
                    ["rows" * "cols", "heads"],
                    &bias.dims(),
                    &[
                        ("rows", rows),
                        ("cols", cols),
                        ("heads", c.linear2.weight.dims()[1])
                    ]
                );
                bias
            }
        }
    }

    /// The bias of each query-key pair, per head, `index` each pair's row of
    /// the offsets' table: `[heads, tokens, tokens]`, in `dtype`.
    pub fn pair_bias(
        &self,
        index: &Tensor<2, Int>,
        dtype: FloatDType,
    ) -> Tensor<3> {
        let [tokens] = unpack_shape_contract!(["tokens", "tokens"], &index.dims(), &["tokens"]);
        let table = self.offset_table(dtype);
        let [heads] = unpack_shape_contract!(["offsets", "heads"], &table.dims(), &["heads"]);
        table
            .select(0, index.clone().reshape([tokens * tokens]))
            .reshape([tokens, tokens, heads])
            .permute([2, 0, 1])
    }
}

/// [`GridPositionBias`]'s config: a grid of tokens, a class token before
/// them or not, and the bias's kind.
#[derive(Config, Debug)]
pub struct GridPositionBiasConfig {
    /// The `[height, width]` grid of tokens, row by row.
    pub grid: [usize; 2],

    /// Whether a class token comes before the grid's tokens.
    #[config(default = false)]
    pub class_token: bool,

    /// The bias's kind.
    #[config(default = "RelativePositionBiasConfig::Table")]
    pub bias: RelativePositionBiasConfig,
}

impl GridPositionBiasConfig {
    /// The tokens the bias covers: the grid's, and the class token.
    pub fn n_tokens(&self) -> usize {
        self.grid[0] * self.grid[1] + usize::from(self.class_token)
    }

    /// Builds the bias for `heads` heads.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for a zero grid
    /// side; as [`RelativePositionBiasConfig::try_init`].
    pub fn try_init(
        &self,
        heads: usize,
        device: &Device,
    ) -> BunsenResult<GridPositionBias> {
        if self.grid.contains(&0) {
            return Err(ConstraintError::zero_or_empty("GridPositionBiasConfig", "grid").into());
        }
        Ok(GridPositionBias {
            bias: self
                .bias
                .try_init(self.grid, heads, self.class_token, device)?,
            index: match self.class_token {
                true => relative_position_index_with_class_token(self.grid, device),
                false => relative_position_index(self.grid, device),
            },
        })
    }

    /// [`try_init`](Self::try_init), panicking with its error's report.
    ///
    /// # Panics
    ///
    /// When `try_init` fails.
    pub fn init(
        &self,
        heads: usize,
        device: &Device,
    ) -> GridPositionBias {
        self.try_init(heads, device).ok_or_panic()
    }
}

/// A relative position bias over a whole grid of tokens, with a class token
/// before them or not; built by [`GridPositionBiasConfig`].
#[derive(Module, Debug)]
pub struct GridPositionBias {
    /// The bias of the grid's offsets.
    pub bias: RelativePositionBias,

    /// Each token pair's row of the bias's table: a constant.
    pub index: Tensor<2, Int>,
}

impl GridPositionBias {
    /// The tokens the bias covers.
    pub fn n_tokens(&self) -> usize {
        self.index.dims()[0]
    }

    /// The bias of each query-key pair, per head: `[heads, tokens, tokens]`,
    /// in `dtype`.
    pub fn pair_bias(
        &self,
        dtype: FloatDType,
    ) -> Tensor<3> {
        self.bias.pair_bias(&self.index, dtype)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        errors::testing::ErrorMatcher,
        support::testing::{
            cpu_device,
            guarded_performance_device,
        },
    };

    /// The grid's index moves with the module. Only a backend feature makes
    /// the performance device another than the CPU.
    #[test]
    fn test_index_moves_with_the_module() {
        let (device, _memory) = guarded_performance_device();
        let bias = GridPositionBiasConfig::new([3, 4])
            .try_init(2, &cpu_device())
            .unwrap()
            .to_device(&device);
        assert_eq!(bias.index.device(), device);
    }

    /// A class token adds three rows to a table, and has none on a continuous
    /// position bias.
    #[test]
    fn test_class_token_rows() {
        let device = cpu_device();
        let grid = GridPositionBiasConfig::new([3, 4]).with_class_token(true);
        assert_eq!(grid.n_tokens(), 13);
        let bias = grid.init(2, &device);
        let RelativePositionBias::Table(table) = &bias.bias else {
            panic!("a table");
        };
        assert_eq!(table.table.dims(), [5 * 7 + 3, 2]);
        assert_eq!(bias.n_tokens(), 13);
        assert_eq!(bias.pair_bias(FloatDType::F32).dims(), [2, 13, 13]);
        ErrorMatcher::constraint()
            .message_contains("no class token entries")
            .assert_err(
                &grid
                    .with_bias(RelativePositionBiasConfig::cpb(None))
                    .try_init(2, &device),
            );
        ErrorMatcher::constraint()
            .message_contains("grid")
            .assert_err(&GridPositionBiasConfig::new([0, 4]).try_init(2, &device));
    }
}

// The tests read seeded timm fixtures, which need `store`.
#[cfg(all(test, feature = "store"))]
mod timm_tests {
    use burn::tensor::s;

    use super::*;
    use crate::{
        blocks::transformers::{
            attention::csa::{
                AttentionMask,
                CausalSelfAttention,
                CausalSelfAttentionConfig,
            },
            embedding::{
                RotaryEmbedding,
                RotaryEmbeddingConfig,
            },
        },
        burner::module::ModuleInit,
        support::testing::{
            ToyFixture,
            assert_io_close,
            cpu_device,
            testdata,
            torch_linear,
        },
    };

    /// The case's `BEiT` attention, its weights timm's: the fused `qkv` split,
    /// `q_bias` and `v_bias` on the query and value projections.
    fn load(
        fixture: &ToyFixture,
        case: &str,
        grid: [usize; 2],
    ) -> CausalSelfAttention {
        let device = fixture.device().clone();
        let config = CausalSelfAttentionConfig::new(2, 2, 16)
            .with_norm(None)
            .with_qkv_bias(true)
            .with_key_bias(Some(false))
            .with_output_bias(true)
            .with_mask(AttentionMask::Bidirectional)
            .with_position_bias(Some(
                GridPositionBiasConfig::new(grid).with_class_token(true),
            ));
        let mut attn = config.try_init(0, &device).unwrap();
        let t2 = |k: &str| fixture.io::<2>(&format!("{case}.attn.{k}"));
        let t1 = |k: &str| fixture.io::<1>(&format!("{case}.attn.{k}"));
        let qkv = t2("qkv.weight");
        let rows = |i: usize| qkv.clone().slice(s![i * 16..(i + 1) * 16, ..]);
        attn.c_q = torch_linear(rows(0), Some(t1("q_bias")));
        attn.c_k = torch_linear(rows(1), None);
        attn.c_v = torch_linear(rows(2), Some(t1("v_bias")));
        attn.c_proj = torch_linear(t2("proj.weight"), Some(t1("proj.bias")));
        let Some(GridPositionBias {
            bias: RelativePositionBias::Table(table),
            ..
        }) = &mut attn.position_bias
        else {
            panic!("a table");
        };
        table.table = Param::from_tensor(t2("relative_position_bias_table"));
        attn
    }

    /// Each case's attention is timm's `BEiT` `Attention`, its relative
    /// position bias over the grid and the class token.
    #[test]
    fn test_beit_attention_is_timms() {
        let device = cpu_device();
        let fixture = ToyFixture::load_io(testdata!("beit/attention.safetensors"), &device);
        for (case, grid) in [("w3x4", [3, 4]), ("w2x2", [2, 2])] {
            let attn = load(&fixture, case, grid);
            let x: Tensor<3> = fixture.io(&format!("{case}.x"));
            let r_emb: RotaryEmbedding = RotaryEmbeddingConfig::new(x.dims()[1], 8)
                .with_rotary_dim(Some(0))
                .init(&device);
            let y = attn.forward(x, &r_emb, &mut None);
            assert_io_close(case, y, fixture.io::<3>(&format!("{case}.y")));
        }
    }
}
