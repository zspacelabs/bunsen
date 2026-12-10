//! `MapSeq1d`: a sequence of [`MapStep1d`]s.

use alloc::{
    format,
    string::{
        String,
        ToString,
    },
    vec::Vec,
};

use burn::{
    config::Config,
    module::Module,
    prelude::Tensor,
    tensor::Device,
};

use crate::{
    blocks::{
        activation::BunsenActivationConfig,
        conv::ConvBlock1dConfig,
        maps::{
            MapStep1d,
            MapStep1dConfig,
            MapStep1dMeta,
            map_step_1d::step_metas,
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

/// [`MapSeq1d`] Meta: the sequence's channels and geometry, folded from its
/// steps' [`MapStep1dMeta`].
///
/// Implemented by [`MapSeq1dConfig`] and [`MapSeq1d`].
pub trait MapSeq1dMeta {
    /// The steps' metas, in order.
    fn step_metas(&self) -> Vec<&dyn MapStep1dMeta>;

    /// The number of steps.
    fn len(&self) -> usize {
        self.step_metas().len()
    }

    /// Whether the sequence has no steps.
    fn is_empty(&self) -> bool {
        self.step_metas().is_empty()
    }

    /// The input channels the sequence requires: the first step's that
    /// requires any; `None` if no step does.
    fn in_channels(&self) -> Option<usize> {
        self.step_metas().iter().find_map(|m| m.in_channels())
    }

    /// The output channels for an input of `in_channels` channels.
    fn out_channels_for(
        &self,
        in_channels: usize,
    ) -> usize {
        self.step_metas()
            .iter()
            .fold(in_channels, |c, m| m.out_channels_for(c))
    }

    /// The output channels, when the sequence fixes its input channels.
    fn out_channels(&self) -> Option<usize> {
        self.in_channels().map(|c| self.out_channels_for(c))
    }

    /// The total stride; the product of the steps'.
    fn stride(&self) -> usize {
        self.step_metas().iter().map(|m| m.stride()).product()
    }

    /// Validates the sequence: non-empty, and each step that requires input
    /// channels gets the channels the steps before it produce.
    ///
    /// # Errors
    ///
    /// [`Illegal`](crate::errors::BunsenErrorKind::Illegal), with a
    /// [`ConstraintError`] cause: an empty sequence, or a channel break.
    fn try_validate(&self) -> BunsenResult<()> {
        let metas = self.step_metas();
        if metas.is_empty() {
            return Err(ConstraintError::zero_or_empty("MapSeq1d", "steps").into());
        }
        let mut running: Option<usize> = None;
        for (index, m) in metas.iter().enumerate() {
            if let (Some(out), Some(r#in)) = (running, m.in_channels())
                && out != r#in
            {
                return Err(ConstraintError::new(
                    "MapSeq1d",
                    "steps",
                    Rule::Chain {
                        index,
                        out: format!("{out} channels"),
                        r#in: format!("{in} channels"),
                    },
                )
                .into());
            }
            running = running.or(m.in_channels()).map(|c| m.out_channels_for(c));
        }
        Ok(())
    }

    /// Predicts the output length, folded through the steps.
    ///
    /// # Errors
    ///
    /// [`Illegal`](crate::errors::BunsenErrorKind::Illegal) if some step has
    /// no legal output for its input.
    fn try_output_length(
        &self,
        input_length: usize,
    ) -> BunsenResult<usize> {
        let mut length = input_length;
        for (idx, m) in self.step_metas().iter().enumerate() {
            length = m
                .try_output_length(length)
                .with_context(|| format!("MapSeq1d step {idx}"))?;
        }
        Ok(length)
    }

    /// Predicts the output shape for an input shape.
    ///
    /// # Errors
    ///
    /// [`Illegal`](crate::errors::BunsenErrorKind::Illegal) if the input's
    /// channels differ from those the sequence requires, or its length
    /// has no legal output.
    fn try_output_shape(
        &self,
        input_shape: [usize; 3],
    ) -> BunsenResult<[usize; 3]> {
        let [batch, channels, length] = input_shape;
        if let Some(required) = self.in_channels()
            && required != channels
        {
            return Err(ConstraintError::new(
                "MapSeq1d",
                "input_shape",
                Rule::Relation {
                    lhs: ("in_channels".into(), channels.to_string()),
                    op: "==",
                    rhs: ("the sequence's in_channels".into(), required.to_string()),
                },
            )
            .into());
        }
        let length = self.try_output_length(length)?;
        Ok([batch, self.out_channels_for(channels), length])
    }
}

/// [`MapSeq1d`] Config.
/// Implements [`MapSeq1dMeta`].
#[derive(Config, Debug)]
pub struct MapSeq1dConfig {
    /// The steps, in order.
    pub steps: Vec<MapStep1dConfig>,
}

impl MapSeq1dMeta for MapSeq1dConfig {
    fn step_metas(&self) -> Vec<&dyn MapStep1dMeta> {
        step_metas(&self.steps)
    }
}

impl MapSeq1dConfig {
    /// A sequence of conv blocks.
    pub fn convs(blocks: Vec<ConvBlock1dConfig>) -> Self {
        Self::new(blocks.into_iter().map(MapStep1dConfig::Conv).collect())
    }

    /// Sets every conv step's activation.
    pub fn with_act<A: Into<Option<BunsenActivationConfig>>>(
        self,
        act: A,
    ) -> Self {
        let act = act.into();
        self.map_convs(|c| c.with_act(act.clone()))
    }

    /// Sets every conv step's norm.
    pub fn with_norm<N: Into<Option<BunsenNormalizationConfig>>>(
        self,
        norm: N,
    ) -> Self {
        let norm = norm.into();
        self.map_convs(|c| c.with_norm(norm.clone()))
    }

    fn map_convs(
        self,
        f: impl Fn(ConvBlock1dConfig) -> ConvBlock1dConfig,
    ) -> Self {
        Self::new(
            self.steps
                .into_iter()
                .map(|s| match s {
                    MapStep1dConfig::Conv(c) => MapStep1dConfig::Conv(f(c)),
                })
                .collect(),
        )
    }
}

impl ModuleInit<MapSeq1d> for MapSeq1dConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<MapSeq1d> {
        self.try_validate()?;
        let steps = self
            .steps
            .iter()
            .map(|s| s.try_init(device))
            .collect::<BunsenResult<Vec<_>>>()?;
        MapSeq1d::try_new(steps)
    }
}

/// A sequence of [`MapStep1d`]s on a `[batch, channels, length]` feature
/// map: conv blocks.
///
/// Built (and validated) by [`Self::try_new`] or [`MapSeq1dConfig`].
/// Implements [`MapSeq1dMeta`].
#[derive(Module, Debug)]
pub struct MapSeq1d {
    /// The steps, in order.
    pub steps: Vec<MapStep1d>,
}

impl MapSeq1dMeta for MapSeq1d {
    fn step_metas(&self) -> Vec<&dyn MapStep1dMeta> {
        step_metas(&self.steps)
    }
}

impl MapSeq1d {
    /// A validated sequence of `steps`.
    ///
    /// # Errors
    ///
    /// [`Illegal`](crate::errors::BunsenErrorKind::Illegal), as
    /// [`MapSeq1dMeta::try_validate`].
    pub fn try_new(steps: Vec<MapStep1d>) -> BunsenResult<Self> {
        let seq = Self { steps };
        seq.try_validate()?;
        Ok(seq)
    }

    /// The module path of conv step `index`'s convolution, for a sequence at
    /// `seq_path`: `{seq_path}.steps.{index}.conv`.
    ///
    /// ```
    /// use bunsen::blocks::maps::MapSeq1d;
    /// assert_eq!(
    ///     MapSeq1d::step_conv_path("encoder.stem", 1),
    ///     "encoder.stem.steps.1.conv"
    /// );
    /// ```
    pub fn step_conv_path(
        seq_path: &str,
        index: usize,
    ) -> String {
        format!("{seq_path}.steps.{index}.conv")
    }

    /// [`step_conv_path`](Self::step_conv_path) as a store that keeps enum
    /// variant names (a burnpack) names it: the step's variant, `Conv`,
    /// before the convolution, `{seq_path}.steps.{index}.Conv.conv`.
    ///
    /// bunsen's own loaders apply tensors without variant names; burn's
    /// `load_from` a `BurnpackStore` matches them with.
    ///
    /// ```
    /// use bunsen::blocks::maps::MapSeq1d;
    /// assert_eq!(
    ///     MapSeq1d::step_conv_store_path("encoder", 1),
    ///     "encoder.steps.1.Conv.conv"
    /// );
    /// ```
    pub fn step_conv_store_path(
        seq_path: &str,
        index: usize,
    ) -> String {
        format!("{seq_path}.steps.{index}.Conv.conv")
    }

    /// A checkpoint's flatly named, 1-based convolutions, relative to their
    /// shared name prefix, onto a sequence of conv steps, relative to it:
    /// `{n}.{rest}` is step `n - 1`'s `conv.{rest}`, and `0.{rest}` is
    /// dropped. A name under the prefix that is not numbered goes on to the
    /// enclosing map's next rule ([`Rekey::pass_rest`]).
    ///
    /// ```
    /// use bunsen::{
    ///     blocks::maps::MapSeq1d,
    ///     burner::module::Rekey,
    /// };
    /// let rekey = Rekey::keep_rest().mount(
    ///     "conv",
    ///     "encoder.stem.",
    ///     MapSeq1d::one_based_conv_rekey(),
    /// );
    /// assert_eq!(
    ///     rekey.apply("conv2.weight").as_deref(),
    ///     Some("encoder.stem.steps.1.conv.weight")
    /// );
    /// assert_eq!(rekey.apply("conv0.weight"), None);
    /// assert_eq!(
    ///     rekey.apply("conv_out.weight").as_deref(),
    ///     Some("conv_out.weight")
    /// );
    /// ```
    pub fn one_based_conv_rekey() -> Rekey {
        Rekey::pass_rest().mount_indexed_with(
            "",
            "steps.",
            Indices::From(1),
            Rekey::keep_rest().rename("", "conv."),
        )
    }

    /// Applies the steps in order.
    ///
    /// # Arguments
    ///
    /// - `input`: `[batch, channels, length]`.
    ///
    /// # Returns
    ///
    /// `[batch, out_channels, out_length]`, as
    /// [`MapSeq1dMeta::try_output_shape`] predicts.
    pub fn forward(
        &self,
        input: Tensor<3>,
    ) -> Tensor<3> {
        #[cfg(any(debug_assertions, test))]
        let [batch, out_channels, out_length] = self
            .try_output_shape(input.dims())
            .unwrap_or_else(|e| panic!("a map sequence's input: {e}"));
        let output = self.steps.iter().fold(input, |x, s| s.forward(x));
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

    /// Applies the steps in order, returning every step's output.
    ///
    /// # Arguments
    ///
    /// - `input`: `[batch, channels, length]`.
    ///
    /// # Returns
    ///
    /// One map per step, in order; the last is [`Self::forward`]'s.
    pub fn forward_taps(
        &self,
        input: Tensor<3>,
    ) -> Vec<Tensor<3>> {
        let mut x = input;
        self.steps
            .iter()
            .map(|s| {
                x = s.forward(x.clone());
                x.clone()
            })
            .collect()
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
        blocks::conv::ConvBlock1d,
        errors::testing::{
            ErrorMatcher,
            predicate,
        },
        support::testing::{
            cpu_device,
            seeded_tensor,
        },
    };

    /// A "same"-padded width-3 conv block (`out = in / stride`).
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

    fn block(
        in_channels: usize,
        out_channels: usize,
        stride: usize,
    ) -> MapStep1d {
        MapStep1d::Conv(block_config(in_channels, out_channels, stride).init(&cpu_device()))
    }

    /// An empty step list is `Illegal` (`ZeroOrEmpty`), from the module and
    /// from the config alike.
    #[test]
    fn test_validate_empty() {
        let empty = ErrorMatcher::illegal()
            .cause(predicate("empty steps", |e: &ConstraintError| {
                e.rule == Rule::ZeroOrEmpty
            }));
        empty.assert_err(&MapSeq1d::try_new(vec![]));
        empty.assert_err(&MapSeq1dConfig::new(vec![]).try_validate());
    }

    /// A channel break is refused at its index, by `try_new` and by the
    /// config's init.
    #[test]
    #[serial]
    fn test_validate_channel_mismatch() {
        let chain = ErrorMatcher::illegal().cause(predicate(
            "a chain break at step 1",
            |e: &ConstraintError| matches!(e.rule, Rule::Chain { index: 1, .. }),
        ));
        chain.assert_err(&MapSeq1d::try_new(vec![block(2, 4, 1), block(8, 16, 1)]));
        let result: BunsenResult<MapSeq1d> =
            MapSeq1dConfig::convs(vec![block_config(2, 4, 1), block_config(8, 16, 1)])
                .try_init(&cpu_device());
        chain.assert_err(&result);
    }

    /// Length, channels, stride and the output shape fold through the steps;
    /// the config and the module agree.
    #[test]
    #[serial]
    fn test_meta() {
        let config = MapSeq1dConfig::convs(vec![
            block_config(2, 4, 2),
            block_config(4, 8, 2),
            block_config(8, 8, 1),
        ]);
        let seq: MapSeq1d = config.init(&cpu_device());
        for meta in [&config as &dyn MapSeq1dMeta, &seq] {
            assert_eq!(meta.len(), 3);
            assert!(!meta.is_empty());
            assert_eq!(meta.in_channels(), Some(2));
            assert_eq!(meta.out_channels(), Some(8));
            assert_eq!(meta.stride(), 4);
            assert_eq!(meta.try_output_shape([1, 2, 16]).unwrap(), [1, 8, 4]);
        }
    }

    /// `try_output_length` composes each step's conv arithmetic, with no
    /// stride-divisibility requirement on the input.
    #[test]
    #[serial]
    fn test_output_length() {
        let seq = MapSeq1d::try_new(vec![block(2, 4, 2), block(4, 8, 2)]).unwrap();
        // "Same"-padded at stride 2: out = floor((in + 1) / 2) per step.
        assert_eq!(seq.try_output_length(16).unwrap(), 4);
        assert_eq!(seq.try_output_length(12).unwrap(), 3);
        assert_eq!(seq.try_output_length(6).unwrap(), 2);
    }

    /// A dilated, valid-padded step shrinks the length by `dilation * (kernel
    /// - 1)`, in the predicted length, the predicted shape, and the forward.
    #[test]
    #[serial]
    fn test_output_length_dilated() {
        let device = cpu_device();
        let dilated = ConvBlock1dConfig::new(
            Conv1dConfig::new(2, 4, 3)
                .with_dilation(2)
                .with_padding(PaddingConfig1d::Valid)
                .with_bias(false),
        )
        .with_norm(None)
        .with_act(None);
        let seq: MapSeq1d = MapSeq1dConfig::convs(vec![dilated]).init(&device);
        // 10 - 2 * (3 - 1) = 6.
        assert_eq!(seq.try_output_length(10).unwrap(), 6);
        assert_eq!(seq.try_output_shape([1, 2, 10]).unwrap(), [1, 4, 6]);
        let x = seeded_tensor::<3>(101, [1, 2, 10], Distribution::Default, &device);
        assert_eq!(seq.forward(x).dims(), [1, 4, 6]);
    }

    /// `try_output_shape` refuses an input whose channels differ from the
    /// first step's.
    #[test]
    #[serial]
    fn test_output_shape_channel_mismatch() {
        let seq = MapSeq1d::try_new(vec![block(2, 4, 1)]).unwrap();
        ErrorMatcher::illegal().assert_err(&seq.try_output_shape([1, 3, 8]));
    }

    /// The forward is the conv blocks' forwards in order, and predicted by
    /// `try_output_shape`.
    #[test]
    #[serial]
    fn test_forward_matches_sequential() {
        let device = cpu_device();
        let blocks: Vec<ConvBlock1d> = vec![
            block_config(2, 4, 2).init(&device),
            block_config(4, 8, 1).init(&device),
        ];
        let x = seeded_tensor::<3>(103, [2, 2, 8], Distribution::Default, &device);
        let expected = blocks.iter().fold(x.clone(), |x, b| b.forward(x));
        let seq = MapSeq1d::try_new(blocks.into_iter().map(MapStep1d::Conv).collect()).unwrap();
        assert_eq!(seq.try_output_shape([2, 2, 8]).unwrap(), expected.dims());
        seq.forward(x)
            .to_data()
            .assert_eq(&expected.to_data(), true);
    }
}
