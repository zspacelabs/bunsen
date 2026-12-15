//! [`WindowAttention`]: shifted-window self-attention, a token mixer of a
//! stage's fixed grid.
//!
//! ## Discussion
//!
//! This is the Swin Transformer block's attention, in both its versions:
//!
//! - Swin V1 learns a bias table ([`RelativePositionBiasConfig::Table`]) and
//!   biases its key projection.
//! - Swin V2 computes its bias with a continuous position bias MLP 512 wide
//!   ([`RelativePositionBiasConfig::cpb`]), keeps its key projection bias-free
//!   (its `k_bias` a zero buffer), and runs cosine attention under a per-head
//!   logit scale ([`cosine`](WindowAttentionConfig::cosine)).

use alloc::format;

use burn::{
    config::Config,
    linalg::{
        Norm,
        vector_normalize,
    },
    module::{
        Module,
        Param,
    },
    nn::{
        Dropout,
        DropoutConfig,
        Linear,
        LinearConfig,
    },
    prelude::Tensor,
    tensor::{
        Device,
        FloatDType,
        Int,
        activation::softmax,
    },
};
// `std` has these float methods inherently; `core` has them through `Float`.
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float;

use super::position_bias::{
    RelativePositionBias,
    RelativePositionBiasConfig,
};
use crate::{
    burner::module::InputDTypes,
    contracts::unpack_shape_contract,
    errors::{
        BunsenResult,
        ConstraintError,
        Rule,
        WithOkOrPanic,
    },
    ops::images::windows::{
        pad_bottom_right,
        relative_position_index,
        roll_grid,
        shifted_window_mask,
        window_and_shift,
        window_padding,
        window_partition,
        window_reverse,
    },
};

/// [`WindowAttention`]'s config: the stage's grid, the target window and
/// shift, the heads, the biases, the attention kind.
#[derive(Config, Debug)]
pub struct WindowAttentionConfig {
    /// The token width.
    pub d_model: usize,

    /// The attention heads; they divide `d_model`.
    pub n_heads: usize,

    /// The stage's `[height, width]` grid, in tokens.
    pub grid: [usize; 2],

    /// The target window; a side larger than the grid's shrinks to it
    /// ([`window_and_shift`]).
    pub window: [usize; 2],

    /// Whether the block shifts its windows by half a window (every second
    /// block of a stage).
    #[config(default = false)]
    pub shifted: bool,

    /// Whether the query and value projections have a bias.
    #[config(default = true)]
    pub qkv_bias: bool,

    /// Whether the key projection has one too.
    #[config(default = true)]
    pub key_bias: bool,

    /// Cosine attention: the queries and keys L2-normalized, their
    /// dot product times a learnt per-head scale (`exp` of a logit clamped at
    /// `ln 100`); else scaled dot-product attention.
    #[config(default = false)]
    pub cosine: bool,

    /// The per-head relative position bias.
    #[config(default = "RelativePositionBiasConfig::Table")]
    pub bias: RelativePositionBiasConfig,

    /// The dropout on the attention weights, after the softmax (training
    /// only).
    #[config(default = 0.0)]
    pub attn_drop: f64,
}

impl WindowAttentionConfig {
    /// The `(window, shift)` the block uses, after the grid clamps them.
    pub fn window_and_shift(&self) -> ([usize; 2], [usize; 2]) {
        let shift = match self.shifted {
            true => [self.window[0] / 2, self.window[1] / 2],
            false => [0, 0],
        };
        window_and_shift(self.grid, self.window, shift)
    }

    /// Builds the attention for layer `slot`.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for heads that
    /// don't divide the width, or a zero grid or window side.
    pub fn try_init(
        &self,
        slot: usize,
        device: &Device,
    ) -> BunsenResult<WindowAttention> {
        let (d, heads) = (self.d_model, self.n_heads);
        if heads == 0 {
            return Err(ConstraintError::zero_or_empty("WindowAttentionConfig", "n_heads").into());
        }
        if !d.is_multiple_of(heads) {
            return Err(ConstraintError::new(
                "WindowAttentionConfig",
                "d_model",
                Rule::NotMultiple {
                    value: d,
                    of: format!("n_heads ({heads})"),
                },
            )
            .into());
        }
        for (field, zero) in [
            ("grid", self.grid.contains(&0)),
            ("window", self.window.contains(&0)),
        ] {
            if zero {
                return Err(ConstraintError::zero_or_empty("WindowAttentionConfig", field).into());
            }
        }
        let (window, shift) = self.window_and_shift();
        let linear = |bias: bool| LinearConfig::new(d, d).with_bias(bias).init(device);
        let bias = self.bias.try_init(window, heads, false, device)?;
        Ok(WindowAttention {
            layer_index: slot,
            n_heads: heads,
            grid: self.grid,
            window,
            shift,
            c_q: linear(self.qkv_bias),
            c_k: linear(self.qkv_bias && self.key_bias),
            c_v: linear(self.qkv_bias),
            c_proj: linear(true),
            logit_scale: self
                .cosine
                .then(|| Param::from_tensor(Tensor::full([heads, 1, 1], 10f64.ln(), device))),
            bias,
            attn_drop: (self.attn_drop > 0.0).then(|| DropoutConfig::new(self.attn_drop).init()),
            index: relative_position_index(window, device),
            mask: shifted_window_mask(self.grid, window, shift, device),
        })
    }

    /// [`try_init`](Self::try_init), panicking with its error's report.
    ///
    /// # Panics
    ///
    /// When `try_init` fails.
    pub fn init(
        &self,
        slot: usize,
        device: &Device,
    ) -> WindowAttention {
        self.try_init(slot, device).ok_or_panic()
    }
}

/// Shifted-window self-attention over a stage's fixed grid: the
/// tokens rolled back by the shift, padded to whole windows, cut into
/// windows; multi-head attention within each window, with a per-head
/// relative position bias and, on a shifted block, the mask that keeps the
/// rolled-in regions apart; the windows put back, unpadded, rolled forward.
///
/// Its projections are `c_q`, `c_k`, `c_v` and `c_proj`.
///
/// Built by [`WindowAttentionConfig`].
///
/// ## Discussion
///
/// This is a Swin Transformer block's attention, timm's
/// `SwinTransformer[V2]Block._attn` and its `WindowAttention`; Swin V2's keeps
/// its query and value biases apart from the fused `qkv`, as `q_bias` /
/// `v_bias`. `c_q`, `c_k`, `c_v` are timm's fused `qkv`, split on load (with
/// the separate `q_bias` / `v_bias` where it has them), and `c_proj` is its
/// `proj`. The attention within each window is timm's
/// `WindowAttention.forward`.
#[derive(Module, Debug)]
pub struct WindowAttention {
    /// The layer's index in its stack.
    pub layer_index: usize,

    /// The attention heads.
    pub n_heads: usize,

    /// The stage's grid.
    pub grid: [usize; 2],

    /// The window, after the grid clamps it.
    pub window: [usize; 2],

    /// The shift, after the grid clamps it; `[0, 0]` on an unshifted block.
    pub shift: [usize; 2],

    /// The query projection.
    pub c_q: Linear,

    /// The key projection.
    pub c_k: Linear,

    /// The value projection.
    pub c_v: Linear,

    /// The output projection.
    pub c_proj: Linear,

    /// The per-head logit scale, `[heads, 1, 1]`, under cosine
    /// attention.
    pub logit_scale: Option<Param<Tensor<3>>>,

    /// The per-head relative position bias.
    pub bias: RelativePositionBias,

    /// The dropout on the attention weights, when its rate is not 0.
    pub attn_drop: Option<Dropout>,

    /// The window's relative position index: a constant.
    pub index: Tensor<2, Int>,

    /// The shifted-window mask: a constant; `None` on an unshifted block.
    pub mask: Option<Tensor<3>>,
}

impl InputDTypes for WindowAttention {
    /// Its projections'.
    fn preferred_dtype(&self) -> FloatDType {
        FloatDType::from(self.c_q.weight.dtype())
    }
}

impl WindowAttention {
    /// The token width.
    pub fn d_model(&self) -> usize {
        self.c_q.weight.dims()[0]
    }

    /// Attention within each window.
    ///
    /// # Arguments
    ///
    /// * `x` - `[windows * batch, area, d]`.
    ///
    /// # Returns
    ///
    /// `[windows * batch, area, d]`.
    fn attend(
        &self,
        x: Tensor<3>,
    ) -> Tensor<3> {
        let heads = self.n_heads;
        let d = self.d_model();
        let [bw, n, hd] = unpack_shape_contract!(
            ["batch_windows", "area", "d_model" = "heads" * "head_dim"],
            &x.dims(),
            &["batch_windows", "area", "head_dim"],
            &[("heads", heads), ("d_model", d)]
        );
        let split = |t: Tensor<3>| t.reshape([bw, n, heads, hd]).swap_dims(1, 2);
        let (q, k, v) = (
            split(self.c_q.forward(x.clone())),
            split(self.c_k.forward(x.clone())),
            split(self.c_v.forward(x)),
        );
        let dtype = FloatDType::from(q.dtype());
        let scores = match &self.logit_scale {
            Some(scale) => {
                let scale = scale.val().cast(dtype).clamp_max(100f64.ln()).exp();
                // `PyTorch`'s `F.normalize`: unit L2 norm, the norm clamped at
                // `1e-12`.
                let unit = |t: Tensor<4>| vector_normalize(t, Norm::L2, 3, 1e-12);
                unit(q).matmul(unit(k).swap_dims(2, 3)) * scale.unsqueeze::<4>()
            }
            None => (q * (hd as f64).powf(-0.5)).matmul(k.swap_dims(2, 3)),
        };
        let scores = scores + self.bias.pair_bias(&self.index, dtype).unsqueeze::<4>();
        let scores = match &self.mask {
            Some(mask) => {
                // The windows of each batch item, each its own mask.
                let [windows] = unpack_shape_contract!(
                    ["windows", "area", "area"],
                    &mask.dims(),
                    &["windows"],
                    &[("area", n)]
                );
                let [batch] = unpack_shape_contract!(
                    ["batch" * "windows"],
                    &[bw],
                    &["batch"],
                    &[("windows", windows)]
                );
                let mask = mask.clone().cast(dtype).reshape([1, windows, 1, n, n]);
                (scores.reshape([batch, windows, heads, n, n]) + mask).reshape([bw, heads, n, n])
            }
            None => scores,
        };
        let attn = softmax(scores, 3);
        let attn = match &self.attn_drop {
            Some(drop) => drop.forward(attn),
            None => attn,
        };
        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            ["batch_windows", "heads", "area", "area"],
            &attn.dims(),
            &[("batch_windows", bw), ("heads", heads), ("area", n)]
        );
        let y = attn.matmul(v).swap_dims(1, 2).reshape([bw, n, d]);
        let y = self.c_proj.forward(y);
        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            ["batch_windows", "area", "d_model"],
            &y.dims(),
            &[("batch_windows", bw), ("area", n), ("d_model", d)]
        );
        y
    }

    /// The shifted-window attention over the stage's grid.
    ///
    /// # Arguments
    ///
    /// * `x` - `[batch, height * width, d]`, the grid row by row.
    ///
    /// # Returns
    ///
    /// `[batch, height * width, d]`.
    pub fn forward(
        &self,
        x: Tensor<3>,
    ) -> Tensor<3> {
        let [h, w] = self.grid;
        let d = self.d_model();
        let [b] = unpack_shape_contract!(
            ["batch", "height" * "width", "d_model"],
            &x.dims(),
            &["batch"],
            &[("height", h), ("width", w), ("d_model", d)]
        );
        let l = h * w;
        let [sh, sw] = self.shift.map(|s| s as i64);
        let x = x.reshape([b, h, w, d]);
        let x = match self.shift {
            [0, 0] => x,
            _ => roll_grid(x, [-sh, -sw]),
        };
        let pad = window_padding(self.grid, self.window);
        let [hp, wp] = [h + pad[0], w + pad[1]];
        let x = pad_bottom_right(x, pad);
        let [wh, ww] = self.window;
        let windows =
            window_partition(x, self.window).reshape([b * (hp / wh) * (wp / ww), wh * ww, d]);
        let windows = self
            .attend(windows)
            .reshape([b * (hp / wh) * (wp / ww), wh, ww, d]);
        let x = window_reverse(windows, [hp, wp]).slice([0..b, 0..h, 0..w, 0..d]);
        let x = match self.shift {
            [0, 0] => x,
            _ => roll_grid(x, [sh, sw]),
        };
        x.reshape([b, l, d])
    }
}

// The tests read seeded timm fixtures, which need `store`.
#[cfg(all(test, feature = "store"))]
mod tests {

    use burn::tensor::s;

    use super::*;
    use crate::support::testing::{
        ToyFixture,
        assert_io_close,
        cpu_device,
        guarded_performance_device,
        testdata,
        torch_linear,
    };

    fn fixture(device: &Device) -> ToyFixture {
        ToyFixture::load_io(testdata!("swin/window_attn.safetensors"), device)
    }

    /// The case's attention, its weights timm's.
    fn load(
        fixture: &ToyFixture,
        case: &str,
        config: WindowAttentionConfig,
    ) -> WindowAttention {
        let device = fixture.device().clone();
        let mut attn = config.try_init(0, &device).unwrap();
        let t2 = |k: &str| fixture.io::<2>(&format!("{case}.attn.{k}"));
        let t1 = |k: &str| fixture.io::<1>(&format!("{case}.attn.{k}"));
        let has = |k: &str| fixture.has(&format!("{case}.attn.{k}"));
        let d = config.d_model;
        let qkv = t2("qkv.weight");
        let rows = |i: usize| qkv.clone().slice(s![i * d..(i + 1) * d, ..]);
        let (qb, kb, vb) = if has("qkv.bias") {
            let b = t1("qkv.bias");
            (
                Some(b.clone().slice(s![0..d])),
                Some(b.clone().slice(s![d..2 * d])),
                Some(b.slice(s![2 * d..3 * d])),
            )
        } else {
            (Some(t1("q_bias")), None, Some(t1("v_bias")))
        };
        attn.c_q = torch_linear(rows(0), qb);
        attn.c_k = torch_linear(rows(1), kb);
        attn.c_v = torch_linear(rows(2), vb);
        attn.c_proj = torch_linear(t2("proj.weight"), Some(t1("proj.bias")));
        match &mut attn.bias {
            RelativePositionBias::Table(t) => {
                t.table = Param::from_tensor(t2("relative_position_bias_table"));
            }
            RelativePositionBias::Cpb(c) => {
                c.linear1 = torch_linear(t2("cpb_mlp.0.weight"), Some(t1("cpb_mlp.0.bias")));
                c.linear2 = torch_linear(t2("cpb_mlp.2.weight"), None);
            }
        }
        if has("logit_scale") {
            attn.logit_scale = Some(Param::from_tensor(
                fixture.io::<3>(&format!("{case}.attn.logit_scale")),
            ));
        }
        attn
    }

    /// Each case's attention is timm's block attention.
    #[test]
    fn test_window_attention_is_timms() {
        let device = cpu_device();
        let fixture = fixture(&device);
        let v2 = |grid, window, pretrained: Option<[usize; 2]>| {
            WindowAttentionConfig::new(16, 2, grid, window)
                .with_shifted(true)
                .with_key_bias(false)
                .with_cosine(true)
                .with_bias(RelativePositionBiasConfig::cpb(pretrained))
        };
        let v1 = |grid, window| WindowAttentionConfig::new(16, 2, grid, window).with_shifted(true);
        for (case, config) in [
            ("v2_shift", v2([8, 8], [4, 4], None)),
            ("v2_pad", v2([7, 10], [4, 4], None)),
            ("v2_clamp", v2([6, 6], [8, 8], None)),
            ("v2_pretrained", v2([8, 8], [4, 4], Some([3, 3]))),
            ("v1_shift", v1([8, 8], [4, 4])),
            ("v1_pad", v1([7, 10], [4, 4])),
        ] {
            let grid = config.grid;
            let attn = load(&fixture, case, config);
            let x: Tensor<4> = fixture.io(&format!("{case}.x"));
            let [b, h, w, d] = x.dims();
            let y = attn.forward(x.reshape([b, h * w, d]));
            assert_eq!([h, w], grid);
            let want: Tensor<4> = fixture.io(&format!("{case}.y"));
            assert_io_close(case, y.reshape([b, h, w, d]), want);
        }
    }

    /// The window's constants (its index, its mask, a continuous bias's
    /// offsets) move with the module. Only a backend feature makes the
    /// performance device another than the CPU.
    #[test]
    fn test_constants_move_with_the_module() {
        let (device, _memory) = guarded_performance_device();
        let attn = WindowAttentionConfig::new(16, 2, [8, 8], [4, 4])
            .with_shifted(true)
            .with_cosine(true)
            .with_bias(RelativePositionBiasConfig::cpb(None))
            .try_init(0, &cpu_device())
            .unwrap()
            .to_device(&device);
        let RelativePositionBias::Cpb(cpb) = &attn.bias else {
            panic!("a continuous position bias");
        };
        for (name, at) in [
            ("index", attn.index.device()),
            ("mask", attn.mask.as_ref().unwrap().device()),
            ("coords", cpb.coords.device()),
        ] {
            assert_eq!(at, device, "{name}");
        }
    }

    /// A window larger than the grid shrinks to it and drops the shift.
    #[test]
    fn test_the_grid_clamps_the_window() {
        let config = WindowAttentionConfig::new(16, 2, [6, 6], [8, 8]).with_shifted(true);
        assert_eq!(config.window_and_shift(), ([6, 6], [0, 0]));
        let attn = config.try_init(0, &cpu_device()).unwrap();
        assert!(attn.mask.is_none());
    }
}
