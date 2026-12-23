//! [`VoxCpmLocalEncoder`]: a patch of latents to one row.

use burn::{
    Tensor,
    config::Config,
    module::{
        Initializer,
        Param,
    },
    nn::{
        Linear,
        LinearConfig,
    },
    prelude::Device,
};

use crate::{
    blocks::transformers::{
        attention::csa::AttentionMask,
        decoders::stack::{
            DecoderStack,
            DecoderStackMeta,
            UniformStackConfig,
        },
        embedding::RotarySet,
    },
    burner::{
        module::{
            CanonicalKeys,
            ModuleInit,
            Rekey,
        },
        tensor::Widening,
    },
    errors::BunsenResult,
    kits::language::generation::attention_lm::AttentionLmContractConfig,
};

/// Common meta for [`VoxCpmLocalEncoder`] and its config.
pub trait VoxCpmLocalEncoderMeta {
    /// The latent width it reads, `F`.
    fn feat_dim(&self) -> usize;

    /// The stack's width, `H`: the width of the row it writes.
    fn d_model(&self) -> usize;

    /// The stack's layers.
    fn n_layers(&self) -> usize;
}

/// Config for [`VoxCpmLocalEncoder`].
#[derive(Config, Debug)]
pub struct VoxCpmLocalEncoderConfig {
    /// The stack's geometry. Only the stack is built from it
    /// ([`stack`](Self::stack)); its `n_vocab` and head are unused.
    pub lm: AttentionLmContractConfig,

    /// The latent width it reads, `F`.
    pub feat_dim: usize,
}

impl VoxCpmLocalEncoderConfig {
    /// The stack: [`lm`](Self::lm)'s
    /// [`dense_stack`](AttentionLmContractConfig::dense_stack), every layer's
    /// attention [`Bidirectional`](AttentionMask::Bidirectional), and the
    /// rotary embedding turned in f32 ([`Widening::F32`]).
    pub fn stack(&self) -> UniformStackConfig {
        let mut stack = self.lm.dense_stack();
        stack.layer.attn.attention_mut().mask = AttentionMask::Bidirectional;
        stack.rotary.widening = Widening::F32;
        stack
    }
}

impl VoxCpmLocalEncoderMeta for VoxCpmLocalEncoderConfig {
    fn feat_dim(&self) -> usize {
        self.feat_dim
    }

    fn d_model(&self) -> usize {
        self.lm.d_model
    }

    fn n_layers(&self) -> usize {
        self.lm.n_layers
    }
}

impl ModuleInit<VoxCpmLocalEncoder> for VoxCpmLocalEncoderConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<VoxCpmLocalEncoder> {
        let d = self.d_model();
        Ok(VoxCpmLocalEncoder {
            special_token: Initializer::Normal {
                mean: 0.0,
                std: 1.0,
            }
            .init([d], device),
            in_proj: LinearConfig::new(self.feat_dim, d).init(device),
            stack: self.stack().try_init(device)?,
        })
    }
}

/// `VoxCPM`'s local encoder (`LocEnc`): each patch of latents to one row,
/// the stack's output at a learned token put before the patch.
///
/// Each patch's `P` latents are projected to the stack's width, the learned
/// [`special_token`](Self::special_token) is put first, and the `P + 1`
/// rows run through a bidirectional stack (positions from 0); the patch's
/// row is the stack's output at the token.
///
/// ## Discussion
///
/// The token is a class token: the stack pools the patch into it. A
/// `VoxCPM` model encodes each generated patch this way before its language
/// model reads it.
#[derive(burn::module::Module, Debug)]
pub struct VoxCpmLocalEncoder {
    /// The learned token put before each patch, `[H]`.
    pub special_token: Param<Tensor<1>>,

    /// `[F, H]`, with a bias.
    pub in_proj: Linear,

    /// The bidirectional layers, and the stack's final norm.
    pub stack: DecoderStack,
}

impl VoxCpmLocalEncoderMeta for VoxCpmLocalEncoder {
    fn feat_dim(&self) -> usize {
        self.in_proj.weight.dims()[0]
    }

    fn d_model(&self) -> usize {
        self.in_proj.weight.dims()[1]
    }

    fn n_layers(&self) -> usize {
        self.stack.n_layers()
    }
}

impl VoxCpmLocalEncoder {
    /// The stack's rotary tables over a patch of `patch_size` latents and the
    /// token before it, from position 0: what
    /// [`forward_with`](Self::forward_with) applies.
    ///
    /// The tables are built for exactly that length: a scaled rotary (as
    /// `LongRoPE`'s) chooses its scale by the length, so a longer table
    /// clipped to it is not the same table.
    pub fn rotary(
        &self,
        patch_size: usize,
        device: &Device,
    ) -> RotarySet {
        self.stack.rotary(patch_size + 1, device)
    }

    /// Each patch's row, the stack's rotary tables built for the call.
    ///
    /// # Arguments
    /// - `patches` - `[B, T, P, F]`: `T` patches of `P` latents each.
    ///
    /// # Returns
    /// `[B, T, H]`.
    pub fn forward(
        &self,
        patches: Tensor<4>,
    ) -> Tensor<3> {
        let (seq, [b, t]) = self.sequence(patches);
        self.rows_out(self.stack.encoder_forward(seq, None), b, t)
    }

    /// [`forward`](Self::forward) under prebuilt rotary tables: those of
    /// [`rotary`](Self::rotary) at the patches' `P`, which a take builds once
    /// for every patch. Equal to [`forward`](Self::forward), bit for bit.
    ///
    /// # Panics
    /// If `rotary` does not cover positions `0..P + 1` exactly.
    pub fn forward_with(
        &self,
        patches: Tensor<4>,
        rotary: &RotarySet,
    ) -> Tensor<3> {
        let (seq, [b, t]) = self.sequence(patches);
        assert_eq!(
            rotary.positions(),
            0..seq.dims()[1],
            "VoxCpmLocalEncoder::forward_with: the rotary tables cover the patch and its token"
        );
        self.rows_out(self.stack.forward_hidden(seq, rotary, None), b, t)
    }

    /// The stack's input, `[B T, P + 1, H]`: each patch's projected latents
    /// after the token; and its `[B, T]`.
    fn sequence(
        &self,
        patches: Tensor<4>,
    ) -> (Tensor<3>, [usize; 2]) {
        let [b, t, p] = crate::contracts::unpack_shape_contract!(
            ["B", "T", "P", "F"],
            &patches.dims(),
            &["B", "T", "P"],
            &[("F", self.feat_dim())]
        );
        let d = self.d_model();
        let rows = self.in_proj.forward(patches).reshape([b * t, p, d]);
        let token = self
            .special_token
            .val()
            .reshape([1, 1, d])
            .expand([b * t, 1, d]);
        (Tensor::cat(vec![token, rows], 1), [b, t])
    }

    /// Each patch's row, `[B, T, H]`: the stack's output at the token.
    fn rows_out(
        &self,
        out: Tensor<3>,
        b: usize,
        t: usize,
    ) -> Tensor<3> {
        out.narrow(1, 0, 1).reshape([b, t, self.d_model()])
    }
}

impl CanonicalKeys for VoxCpmLocalEncoder {
    fn canonical_rekey(&self) -> Rekey {
        Rekey::keep_rest().mount_canonical("stack.", &self.stack)
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::Distribution;
    use serial_test::serial;

    use super::*;
    use crate::support::testing::{
        REORDER,
        assert_meta,
        assert_tensors_close,
        guarded_performance_device,
        seeded_tensor,
    };

    fn config() -> VoxCpmLocalEncoderConfig {
        VoxCpmLocalEncoderConfig::new(
            AttentionLmContractConfig::new(0, 16, 2, 4, 2, 8, 24).with_rms_eps(1e-5),
            6,
        )
    }

    /// The stack is the contract's, every layer bidirectional and the rotary
    /// turned in f32; the config and the module answer the meta alike.
    #[test]
    #[serial]
    fn test_geometry() {
        let (device, _memory) = guarded_performance_device();
        let config = config();
        let stack = config.stack();
        assert_eq!(
            stack.layer.attn.attention().mask,
            AttentionMask::Bidirectional
        );
        assert_eq!(stack.rotary.widening, Widening::F32);
        assert_eq!(stack.n_layers, 2);
        let model = config.init(&device);
        assert_meta!([config, model] => { feat_dim: 6, d_model: 16, n_layers: 2 });
        assert!(model.in_proj.bias.is_some());
        assert_eq!(model.special_token.dims(), [16]);
    }

    /// Each patch is encoded alone, its row the stack's output at the token:
    /// a batch of patches is the patches one at a time, and the stack sees
    /// every row of a patch (a later latent changes the token's row).
    #[test]
    #[serial]
    fn test_forward_per_patch() {
        let (device, _memory) = guarded_performance_device();
        let model = config().init(&device);
        let patches = seeded_tensor(1, [2, 3, 4, 6], Distribution::Normal(0.0, 1.0), &device);
        let rows = model.forward(patches.clone());
        assert_eq!(rows.dims(), [2, 3, 16]);
        for b in 0..2 {
            for t in 0..3 {
                let one = patches.clone().narrow(0, b, 1).narrow(1, t, 1);
                assert_tensors_close(
                    &model.forward(one),
                    &rows.clone().narrow(0, b, 1).narrow(1, t, 1),
                    REORDER,
                );
            }
        }

        let last = patches.clone().narrow(2, 3, 1).add_scalar(1.0);
        let changed = Tensor::cat(vec![patches.clone().narrow(2, 0, 3), last], 2);
        let gap = (model.forward(changed) - rows)
            .abs()
            .max()
            .into_scalar::<f32>();
        assert!(gap > 1e-3, "the token's row sees the last latent: {gap}");
    }

    /// Prebuilt rotary tables change nothing, bit for bit.
    #[test]
    #[serial]
    fn test_prebuilt_rotary() {
        let (device, _memory) = guarded_performance_device();
        let model = config().init(&device);
        let patches = seeded_tensor(1, [2, 3, 4, 6], Distribution::Normal(0.0, 1.0), &device);
        let rotary = model.rotary(4, &device);
        assert_eq!(rotary.positions(), 0..5);
        model
            .forward_with(patches.clone(), &rotary)
            .into_data()
            .assert_eq(&model.forward(patches).into_data(), true);
    }

    /// Rotary tables of another length are refused.
    #[test]
    #[serial]
    #[should_panic(expected = "the rotary tables cover the patch and its token")]
    fn test_prebuilt_rotary_of_another_length() {
        let (device, _memory) = guarded_performance_device();
        let model = config().init(&device);
        let patches = seeded_tensor(1, [1, 1, 4, 6], Distribution::Normal(0.0, 1.0), &device);
        model.forward_with(patches, &model.rotary(5, &device));
    }
}
