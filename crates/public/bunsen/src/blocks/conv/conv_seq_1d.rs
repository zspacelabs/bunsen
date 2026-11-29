//! # `ConvSeq1d` - sequence of [`ConvBlock1d`].

use alloc::{
    string::{
        String,
        ToString,
    },
    vec::Vec,
};

use burn::{
    Tensor,
    config::Config,
    module::Module,
    tensor::Device,
};

use crate::{
    blocks::{
        activation::BunsenActivationConfig,
        conv::{
            ConvBlock1d,
            ConvBlock1dConfig,
            ConvBlock1dMeta,
        },
        norm::BunsenNormalizationConfig,
    },
    burner::module::{
        Indices,
        ModuleInit,
        Rekey,
    },
    errors::{
        BunsenResult,
        ConstraintError,
        ResultContext,
        Rule,
    },
};

/// [`ConvSeq1d`] Meta.
///
/// Sequence-level metadata, derived from the chain of per-block
/// [`ConvBlock1dMeta`]. Implemented by:
/// * [`ConvSeq1dConfig`]
/// * [`ConvSeq1d`]
pub trait ConvSeq1dMeta {
    /// The per-block [`ConvBlock1dMeta`], in sequence order.
    fn block_metas(&self) -> Vec<&dyn ConvBlock1dMeta>;

    /// The number of blocks in the sequence.
    fn len(&self) -> usize {
        self.block_metas().len()
    }

    /// Whether the sequence has no blocks.
    fn is_empty(&self) -> bool {
        self.block_metas().is_empty()
    }

    /// The number of input channels of the sequence.
    ///
    /// This is the [`in_channels`](ConvBlock1dMeta::in_channels) of the first
    /// block.
    ///
    /// # Panics
    ///
    /// If the sequence is empty.
    fn in_channels(&self) -> usize {
        self.block_metas()
            .first()
            .expect("ConvSeq1d must have at least one block")
            .in_channels()
    }

    /// The number of output channels of the sequence.
    ///
    /// This is the [`out_channels`](ConvBlock1dMeta::out_channels) of the last
    /// block.
    ///
    /// # Panics
    ///
    /// If the sequence is empty.
    fn out_channels(&self) -> usize {
        self.block_metas()
            .last()
            .expect("ConvSeq1d must have at least one block")
            .out_channels()
    }

    /// The total length stride of the sequence.
    ///
    /// This is the product of each block's
    /// [`stride`](ConvBlock1dMeta::stride).
    fn stride(&self) -> usize {
        self.block_metas()
            .iter()
            .map(|meta| meta.stride()[0])
            .product()
    }

    /// Validates the sequence.
    ///
    /// A legal sequence:
    /// * is non-empty,
    /// * has channel-compatible adjacent blocks; i.e. each block's
    ///   [`out_channels`](ConvBlock1dMeta::out_channels) equals the following
    ///   block's [`in_channels`](ConvBlock1dMeta::in_channels).
    ///
    /// # Errors
    ///
    /// [`Illegal`](crate::errors::BunsenErrorKind::Illegal), with a
    /// [`ConstraintError`] cause, if the sequence is empty or has a channel
    /// mismatch between adjacent blocks.
    fn try_validate(&self) -> BunsenResult<()> {
        let metas = self.block_metas();
        if metas.is_empty() {
            return Err(ConstraintError::zero_or_empty("ConvSeq1d", "blocks").into());
        }

        ConstraintError::check_chain(
            "ConvSeq1d",
            "blocks",
            metas
                .iter()
                .enumerate()
                .map(|(idx, m)| (idx, m.in_channels(), m.out_channels())),
        )?;

        Ok(())
    }

    /// Predicts the output length for a given input length.
    ///
    /// Folds the input length through each block's
    /// [`try_output_length`](ConvBlock1dMeta::try_output_length), which models
    /// the true 1D convolution arithmetic (kernel size, padding, dilation, and
    /// stride).
    ///
    /// # Arguments
    ///
    /// * `in_length` - The input length.
    ///
    /// # Returns
    ///
    /// The predicted output length.
    ///
    /// # Errors
    ///
    /// [`Illegal`](crate::errors::BunsenErrorKind::Illegal) if some block has
    /// no legal output length for its input length (the kernel does not fit
    /// the padded input).
    fn try_output_length(
        &self,
        in_length: usize,
    ) -> BunsenResult<usize> {
        let mut length = in_length;
        for (idx, meta) in self.block_metas().iter().enumerate() {
            length = meta
                .try_output_length(length)
                .with_context(|| format!("ConvSeq1d block {idx}"))?;
        }
        Ok(length)
    }

    /// Predicts the output shape for a given input shape.
    ///
    /// # Arguments
    ///
    /// * `input_shape` - The input shape `[batch_size, in_channels,
    ///   in_length]`.
    ///
    /// # Returns
    ///
    /// The predicted output shape `[batch_size, out_channels, out_length]`.
    ///
    /// # Errors
    ///
    /// [`Illegal`](crate::errors::BunsenErrorKind::Illegal) if the input
    /// channels do not match the sequence's [`in_channels`](Self::in_channels),
    /// or if the input length has no legal output through the sequence (see
    /// [`Self::try_output_length`]).
    fn try_output_shape(
        &self,
        input_shape: [usize; 3],
    ) -> BunsenResult<[usize; 3]> {
        let [batch_size, in_channels, in_length] = input_shape;
        if in_channels != self.in_channels() {
            return Err(ConstraintError::new(
                "ConvSeq1d",
                "input_shape",
                Rule::Relation {
                    lhs: ("in_channels".into(), in_channels.to_string()),
                    op: "==",
                    rhs: (
                        "the first conv's in_channels".into(),
                        self.in_channels().to_string(),
                    ),
                },
            )
            .into());
        }
        let out_length = self.try_output_length(in_length)?;
        Ok([batch_size, self.out_channels(), out_length])
    }
}

/// [`ConvSeq1d`] Config.
///
/// Implements [`ConvSeq1dMeta`].
///
/// Built into a [`ConvSeq1d`] via [`ModuleInit::init`] /
/// [`ModuleInit::try_init`].
///
/// # Example
///
/// Building a stride-2 down-sampling head: a "same"-padded 3-wide conv
/// followed by a stride-2 conv that halves the length. Each block's
/// `out_channels` feeds the next block's `in_channels`.
///
/// ```rust,no_run
/// use bunsen::{
///     blocks::{
///         activation::BunsenActivationConfig,
///         conv::{
///             ConvBlock1dConfig,
///             ConvSeq1d,
///             ConvSeq1dConfig,
///             ConvSeq1dMeta,
///         },
///     },
///     burner::module::ModuleInit,
///     support::testing::cpu_device,
/// };
/// use burn::nn::{
///     PaddingConfig1d,
///     conv::Conv1dConfig,
/// };
///
/// let device = cpu_device();
///
/// let config = ConvSeq1dConfig::new(vec![
///     ConvBlock1dConfig::new(
///         Conv1dConfig::new(80, 512, 3)
///             .with_padding(PaddingConfig1d::Explicit(1, 1)),
///     ),
///     ConvBlock1dConfig::new(
///         Conv1dConfig::new(512, 512, 3)
///             .with_padding(PaddingConfig1d::Explicit(1, 1))
///             .with_stride(2),
///     ),
/// ])
/// // Apply a shared activation to every block:
/// .with_act(BunsenActivationConfig::Gelu);
///
/// // Predict the output shape before building:
/// // [batch, 80, 3000] -> [batch, 512, 1500].
/// assert_eq!(
///     config.try_output_shape([1, 80, 3000]).unwrap(),
///     [1, 512, 1500]
/// );
///
/// // `try_init` builds and validates the sequence.
/// let seq: ConvSeq1d = config.try_init(&device).unwrap();
/// ```
///
/// ## Discussion
///
/// The example's down-sampling head is the Whisper audio encoder's.
#[derive(Config, Debug)]
pub struct ConvSeq1dConfig {
    /// The [`ConvBlock1dConfig`] modules, in sequence order.
    pub blocks: Vec<ConvBlock1dConfig>,
}

impl ConvSeq1dMeta for ConvSeq1dConfig {
    fn block_metas(&self) -> Vec<&dyn ConvBlock1dMeta> {
        self.blocks
            .iter()
            .map(|config| config as &dyn ConvBlock1dMeta)
            .collect()
    }
}

impl ConvSeq1dConfig {
    /// Set the [`Option<BunsenActivationConfig>`] for all blocks.
    pub fn with_act<A: Into<Option<BunsenActivationConfig>>>(
        self,
        act: A,
    ) -> Self {
        let act = act.into();
        Self {
            blocks: self
                .blocks
                .into_iter()
                .map(|block| block.with_act(act.clone()))
                .collect(),
        }
    }

    /// Set the [`Option<BunsenNormalizationConfig>`] for all blocks.
    pub fn with_norm<N: Into<Option<BunsenNormalizationConfig>>>(
        self,
        norm: N,
    ) -> Self {
        let norm = norm.into();
        Self {
            blocks: self
                .blocks
                .into_iter()
                .map(|block| block.with_norm(norm.clone()))
                .collect(),
        }
    }
}

impl ModuleInit<ConvSeq1d> for ConvSeq1dConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<ConvSeq1d> {
        let blocks = self
            .blocks
            .iter()
            .map(|config| config.try_init(device))
            .collect::<BunsenResult<Vec<_>>>()?;
        ConvSeq1d::try_new(blocks)
    }
}

/// Sequence of [`ConvBlock1d`].
///
/// A non-empty chain of [`ConvBlock1d`] modules, where each block's
/// output channels feed the next block's input channels.
///
/// Implements [`ConvSeq1dMeta`].
///
/// Built (and validated) via [`Self::try_new`], or from a [`ConvSeq1dConfig`].
///
/// # Example
///
/// Building a two-block, stride-2 down-sampling sequence via
/// [`try_init`](ModuleInit::try_init), then running a forward pass:
///
/// ```rust,no_run
/// use bunsen::{
///     blocks::conv::{
///         ConvBlock1dConfig,
///         ConvSeq1d,
///         ConvSeq1dConfig,
///         ConvSeq1dMeta,
///     },
///     burner::module::ModuleInit,
///     support::testing::cpu_device,
/// };
/// use burn::{
///     Tensor,
///     nn::{
///         PaddingConfig1d,
///         conv::Conv1dConfig,
///     },
///     tensor::Distribution,
/// };
///
/// let device = cpu_device();
///
/// // Two stride-2 down-sampling blocks (kernel 3, "same" padding), each
/// // halving the length. `try_init` builds and validates the sequence.
/// let seq: ConvSeq1d = ConvSeq1dConfig::new(vec![
///     ConvBlock1dConfig::new(
///         Conv1dConfig::new(80, 256, 3)
///             .with_padding(PaddingConfig1d::Explicit(1, 1))
///             .with_stride(2),
///     ),
///     ConvBlock1dConfig::new(
///         Conv1dConfig::new(256, 512, 3)
///             .with_padding(PaddingConfig1d::Explicit(1, 1))
///             .with_stride(2),
///     ),
/// ])
/// .try_init(&device)
/// .unwrap();
///
/// // [batch, 80, 3000] -> [batch, 512, 750]; predicted by `try_output_shape`.
/// assert_eq!(seq.try_output_shape([2, 80, 3000]).unwrap(), [2, 512, 750]);
///
/// let input =
///     Tensor::<3>::random([2, 80, 3000], Distribution::Default, &device);
/// let output = seq.forward(input);
/// assert_eq!(output.dims(), [2, 512, 750]);
/// ```
#[derive(Module, Debug)]
pub struct ConvSeq1d {
    /// The internal [`ConvBlock1d`] modules.
    pub blocks: Vec<ConvBlock1d>,
}

impl ConvSeq1dMeta for ConvSeq1d {
    fn block_metas(&self) -> Vec<&dyn ConvBlock1dMeta> {
        self.blocks
            .iter()
            .map(|block| block as &dyn ConvBlock1dMeta)
            .collect()
    }
}

impl ConvSeq1d {
    /// Creates a new [`ConvSeq1d`] module.
    ///
    /// # Errors
    ///
    /// [`Illegal`](crate::errors::BunsenErrorKind::Illegal) if the blocks do
    /// not form a legal sequence; see
    /// [`ConvSeq1dMeta::try_validate`].
    pub fn try_new(blocks: Vec<ConvBlock1d>) -> BunsenResult<Self> {
        let seq = Self { blocks };
        seq.try_validate()?;
        Ok(seq)
    }

    /// The module path of block `index`'s convolution, for a sequence at
    /// `seq_path`: `{seq_path}.blocks.{index}.conv`.
    ///
    /// Checkpoints name a stack of convolutions flatly (`conv1`, `conv2`, ...);
    /// a loader maps each of them onto this path.
    ///
    /// ```
    /// use bunsen::blocks::conv::ConvSeq1d;
    ///
    /// assert_eq!(
    ///     ConvSeq1d::block_conv_path("encoder.stem", 1),
    ///     "encoder.stem.blocks.1.conv"
    /// );
    /// ```
    pub fn block_conv_path(
        seq_path: &str,
        index: usize,
    ) -> String {
        format!("{seq_path}.blocks.{index}.conv")
    }

    /// A checkpoint's flatly named, 1-based convolutions, relative to their
    /// shared name prefix, onto a sequence of these, relative to it:
    /// `{n}.{rest}` is block `n - 1`'s `conv.{rest}`, and `0.{rest}` is
    /// dropped.
    ///
    /// Mounted under that prefix (`conv` for `conv1`, `conv2`, ...), it puts
    /// them wherever the sequence sits. A name under the prefix that is not
    /// numbered (`conv_out`) is not the sequence's, and goes on to the
    /// enclosing map's next rule ([`Rekey::pass_rest`]).
    ///
    /// ```
    /// use bunsen::{
    ///     blocks::conv::ConvSeq1d,
    ///     burner::module::Rekey,
    /// };
    ///
    /// let rekey = Rekey::keep_rest().mount(
    ///     "conv",
    ///     "encoder.stem.",
    ///     ConvSeq1d::one_based_rekey(),
    /// );
    /// assert_eq!(
    ///     rekey.apply("conv2.weight").as_deref(),
    ///     Some("encoder.stem.blocks.1.conv.weight")
    /// );
    /// assert_eq!(rekey.apply("conv0.weight"), None);
    /// assert_eq!(
    ///     rekey.apply("conv_out.weight").as_deref(),
    ///     Some("conv_out.weight")
    /// );
    /// ```
    pub fn one_based_rekey() -> Rekey {
        Rekey::pass_rest().mount_indexed_with(
            "",
            "blocks.",
            Indices::From(1),
            Rekey::keep_rest().rename("", "conv."),
        )
    }

    /// Performs a forward pass through the sequence of [`ConvBlock1d`] modules.
    ///
    /// # Arguments
    /// * `input` - The input tensor of shape `[batch_size, in_channels,
    ///   in_length]`.
    ///
    /// # Returns
    ///
    /// The output tensor of shape `[batch_size, out_channels, out_length]`; the
    /// shape is predicted by [`ConvSeq1dMeta::try_output_shape`].
    pub fn forward(
        &self,
        input: Tensor<3>,
    ) -> Tensor<3> {
        // The output is the shape the sequence predicts for the input.
        #[cfg(any(debug_assertions, test))]
        let [batch, out_channels, out_length] = self
            .try_output_shape(input.dims())
            .unwrap_or_else(|e| panic!("a conv sequence's input: {e}"));
        let mut output = input;
        for block in &self.blocks {
            output = block.forward(output);
        }
        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            ["batch", "out_channels", "out_length"],
            &output.dims(),
            &[
                ("batch", batch),
                ("out_channels", out_channels),
                ("out_length", out_length)
            ]
        );
        output
    }
}

#[cfg(test)]
mod tests {
    use burn::{
        nn::{
            PaddingConfig1d,
            conv::Conv1dConfig,
        },
        tensor::Distribution,
    };
    use serial_test::serial;

    use super::*;
    use crate::{
        errors::{
            Rule,
            testing::{
                ErrorMatcher,
                predicate,
            },
        },
        support::testing::{
            assert_meta,
            cpu_device,
            seeded_tensor,
        },
    };

    /// Builds a "same"-padded `ConvBlock1dConfig` (`out_length = in_length /
    /// stride`).
    fn block_config(
        in_channels: usize,
        out_channels: usize,
        stride: usize,
    ) -> ConvBlock1dConfig {
        ConvBlock1dConfig::new(
            Conv1dConfig::new(in_channels, out_channels, 3)
                .with_stride(stride)
                .with_padding(PaddingConfig1d::Explicit(1, 1))
                .with_bias(false),
        )
        .with_norm(None)
        .with_act(Some(BunsenActivationConfig::Relu))
    }

    /// Builds a "same"-padded `ConvBlock1d` (`out_length = in_length /
    /// stride`).
    fn block(
        in_channels: usize,
        out_channels: usize,
        stride: usize,
    ) -> ConvBlock1d {
        block_config(in_channels, out_channels, stride).init(&cpu_device())
    }

    /// An empty block list is `Illegal` (`ZeroOrEmpty`), from the module and
    /// from the config alike.
    #[test]
    fn test_validate_empty() {
        let empty = ErrorMatcher::illegal()
            .cause(predicate("empty blocks", |e: &ConstraintError| {
                e.rule == Rule::ZeroOrEmpty
            }));
        empty.assert_err(&ConvSeq1d::try_new(vec![]));

        // The config-level meta validates the same way.
        empty.assert_err(&ConvSeq1dConfig::new(vec![]).try_validate());
    }

    /// A block whose input channels do not match the previous block's output is
    /// a chain break at its index, refused by `try_new` and by the config's
    /// init.
    #[test]
    #[serial]
    fn test_validate_channel_mismatch() {
        // block 0 out_channels = 4, block 1 in_channels = 8 -> mismatch.
        let blocks = vec![block(2, 4, 1), block(8, 16, 1)];
        let chain = ErrorMatcher::illegal().cause(predicate(
            "a chain break at block 1",
            |e: &ConstraintError| matches!(e.rule, Rule::Chain { index: 1, .. }),
        ));
        chain.assert_err(&ConvSeq1d::try_new(blocks));

        // The config rejects it at init.
        let result: BunsenResult<ConvSeq1d> =
            ConvSeq1dConfig::new(vec![block_config(2, 4, 1), block_config(8, 16, 1)])
                .try_init(&cpu_device());
        chain.assert_err(&result);
    }

    /// A sequence reports its length, its first block's input channels, its
    /// last block's output channels, and the product of the strides.
    #[test]
    #[serial]
    fn test_meta() {
        let seq = ConvSeq1d::try_new(vec![block(2, 4, 2), block(4, 8, 2), block(8, 8, 1)]).unwrap();
        assert_eq!(seq.len(), 3);
        assert!(!seq.is_empty());
        assert_eq!(seq.in_channels(), 2);
        assert_eq!(seq.out_channels(), 8);
        assert_eq!(seq.stride(), 4);
    }

    /// The config and the module it builds answer the meta and the output shape
    /// alike.
    #[test]
    #[serial]
    fn test_config_meta_matches_module() {
        // The config and the module it builds expose the same meta.
        let config = ConvSeq1dConfig::new(vec![block_config(2, 4, 2), block_config(4, 8, 2)]);
        assert_eq!(config.len(), 2);
        assert_eq!(config.try_output_shape([1, 2, 16]).unwrap(), [1, 8, 4]);

        let seq: ConvSeq1d = config.init(&cpu_device());
        assert_meta!([config, seq] => { in_channels: 2, out_channels: 8, stride: 4 });
        assert_eq!(
            seq.try_output_shape([1, 2, 16]).unwrap(),
            config.try_output_shape([1, 2, 16]).unwrap()
        );
    }

    /// `try_output_length` composes each block's conv arithmetic, with no
    /// stride-divisibility requirement on the input.
    #[test]
    #[serial]
    fn test_output_length() {
        // "same"-padded, stride-2 blocks: out = floor((in + 1) / 2) per block.
        let seq = ConvSeq1d::try_new(vec![block(2, 4, 2), block(4, 8, 2)]).unwrap();
        // 16 -> 8 -> 4
        assert_eq!(seq.try_output_length(16).unwrap(), 4);

        // 12 -> 6 -> 3
        assert_eq!(seq.try_output_length(12).unwrap(), 3);

        // 6 -> 3 -> 2 (true conv arithmetic; no stride-divisibility
        // requirement)
        assert_eq!(seq.try_output_length(6).unwrap(), 2);
    }

    /// A dilated, valid-padded block shrinks the length by `dilation * (kernel
    /// - 1)`, in the predicted length, the predicted shape, and the forward.
    #[test]
    #[serial]
    fn test_output_length_dilated() {
        let device = cpu_device().autodiff();
        // Valid-padded, dilated block: out = in - dilation * (kernel - 1).
        let dilated = ConvBlock1dConfig::new(
            Conv1dConfig::new(2, 4, 3)
                .with_stride(1)
                .with_dilation(2)
                .with_padding(PaddingConfig1d::Valid)
                .with_bias(false),
        )
        .with_norm(None)
        .with_act(None)
        .init(&device);
        let seq = ConvSeq1d::try_new(vec![dilated]).unwrap();

        // kernel_width = 1 + 2 * (3 - 1) = 5; 10 - 4 = 6.
        assert_eq!(seq.try_output_length(10).unwrap(), 6);
        assert_eq!(seq.try_output_shape([1, 2, 10]).unwrap(), [1, 4, 6]);

        let input = seeded_tensor::<3>(101, [1, 2, 10], Distribution::Default, &device);
        assert_eq!(seq.forward(input).dims(), [1, 4, 6]);
    }

    /// `try_output_shape` predicts the shape the forward produces.
    #[test]
    #[serial]
    fn test_output_shape_matches_forward() {
        let device = cpu_device().autodiff();
        let seq = ConvSeq1d::try_new(vec![block(2, 4, 2), block(4, 8, 2)]).unwrap();

        let batch_size = 3;
        let in_length = 16;
        let input = seeded_tensor::<3>(
            102,
            [batch_size, 2, in_length],
            Distribution::Default,
            &device,
        );

        let predicted = seq.try_output_shape([batch_size, 2, in_length]).unwrap();
        let actual = seq.forward(input).dims();

        assert_eq!(predicted, [batch_size, 8, 4]);
        assert_eq!(predicted, actual);
    }

    /// `try_output_shape` refuses an input whose channels differ from the first
    /// block's.
    #[test]
    #[serial]
    fn test_output_shape_channel_mismatch() {
        let seq = ConvSeq1d::try_new(vec![block(2, 4, 1)]).unwrap();
        ErrorMatcher::illegal().assert_err(&seq.try_output_shape([1, 3, 8]));
    }

    /// The forward is exactly the blocks' forwards applied in order.
    #[test]
    #[serial]
    fn test_forward_matches_sequential() {
        let device = cpu_device().autodiff();
        let blocks = vec![block(2, 4, 2), block(4, 8, 1)];
        let seq = ConvSeq1d::try_new(blocks).unwrap();

        let input = seeded_tensor::<3>(103, [2, 2, 8], Distribution::Default, &device);

        let output = seq.forward(input.clone());
        let expected = {
            let mut x = input;
            for b in &seq.blocks {
                x = b.forward(x);
            }
            x
        };
        output.to_data().assert_eq(&expected.to_data(), true);
    }
}
