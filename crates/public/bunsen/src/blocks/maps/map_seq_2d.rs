//! `MapSeq2d`: a sequence of [`MapStep2d`]s.

use alloc::{
    borrow::Cow,
    format,
    string::ToString,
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
        conv::ConvBlock2dConfig,
        images::attention::FrameSelfAttention,
        maps::{
            FrameAttentionRun,
            MapDrop2d,
            MapResidual2d,
            MapStep2d,
            MapStep2dConfig,
            MapStep2dMeta,
            map_step_2d::step_metas,
            seq_chain::{
                self,
                try_validate_chain,
            },
        },
        norm::BunsenNormalizationConfig,
    },
    burner::module::{
        ModuleInit,
        Rekey,
    },
    errors::{
        BunsenResult,
        ConstraintError,
        ResultContext,
        Rule,
    },
    ops::drop::DropBlockOptions,
};

/// [`MapSeq2d`] Meta: the sequence's channels and geometry, folded from its
/// steps' [`MapStep2dMeta`].
///
/// Implemented by [`MapSeq2dConfig`] and [`MapSeq2d`].
pub trait MapSeq2dMeta {
    /// The steps' metas, in order.
    fn step_metas(&self) -> Vec<&dyn MapStep2dMeta>;

    /// The number of steps.
    fn len(&self) -> usize {
        self.step_metas().len()
    }

    /// Whether the sequence has no steps.
    fn is_empty(&self) -> bool {
        self.step_metas().is_empty()
    }

    /// The input channels the sequence requires: the first step's that
    /// requires any; `None` if no step does (a pool-only sequence).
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

    /// The window of each frame attention in the sequence, nested ones
    /// included, in forward order ([`MapStep2dMeta::frame_windows`]).
    fn frame_windows(&self) -> Vec<usize> {
        self.step_metas()
            .iter()
            .flat_map(|m| m.frame_windows())
            .collect()
    }

    /// The total stride; the per-axis product of the steps'.
    fn stride(&self) -> [usize; 2] {
        self.step_metas().iter().fold([1, 1], |acc, m| {
            let s = m.stride();
            [acc[0] * s[0], acc[1] * s[1]]
        })
    }

    /// Validates the sequence: non-empty, and each step that requires input
    /// channels gets the channels the steps before it produce.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause: an empty sequence, or a channel break.
    fn try_validate(&self) -> BunsenResult<()> {
        try_validate_chain(
            "MapSeq2d",
            &self.step_metas(),
            |m| m.in_channels(),
            |m, c| m.out_channels_for(c),
        )
    }

    /// Validates the sequence as `owner`'s `field`, fed `channels`: valid,
    /// and taking `channels` when it fixes its input channels. Its output
    /// channels.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause: the sequence is invalid (in `field`'s
    /// context), or it requires other input channels.
    fn try_out_channels_at(
        &self,
        owner: &'static str,
        field: Cow<'static, str>,
        channels: usize,
    ) -> BunsenResult<usize> {
        self.try_validate().with_context(|| field.to_string())?;
        self.try_check_takes(owner, field, channels)?;
        Ok(self.out_channels_for(channels))
    }

    /// Checks that the sequence, as `owner`'s `field`, takes `channels`:
    /// any, or the input channels it fixes.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause, when it requires other input channels.
    fn try_check_takes(
        &self,
        owner: &'static str,
        field: Cow<'static, str>,
        channels: usize,
    ) -> BunsenResult<()> {
        match self.in_channels() {
            Some(required) if required != channels => Err(ConstraintError::new(
                owner,
                field,
                Rule::Relation {
                    lhs: ("input channels".into(), channels.to_string()),
                    op: "==",
                    rhs: ("in_channels".into(), required.to_string()),
                },
            )
            .into()),
            _ => Ok(()),
        }
    }

    /// As [`try_out_channels_at`](Self::try_out_channels_at), and the
    /// sequence keeps its input's resolution (stride `[1, 1]`).
    ///
    /// # Errors
    ///
    /// As [`try_out_channels_at`](Self::try_out_channels_at), and a stride
    /// other than `[1, 1]`.
    fn try_resident_at(
        &self,
        owner: &'static str,
        field: Cow<'static, str>,
        channels: usize,
    ) -> BunsenResult<usize> {
        let out = self.try_out_channels_at(owner, field.clone(), channels)?;
        let stride = self.stride();
        if stride != [1, 1] {
            return Err(ConstraintError::custom(
                owner,
                field,
                format!("stride {stride:?}: it keeps its input's resolution (stride [1, 1])"),
            )
            .into());
        }
        Ok(out)
    }

    /// Predicts the output resolution, folded through the steps.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) if some step has
    /// no legal output for its input.
    fn try_output_resolution(
        &self,
        input_resolution: [usize; 2],
    ) -> BunsenResult<[usize; 2]> {
        let mut resolution = input_resolution;
        for (idx, m) in self.step_metas().iter().enumerate() {
            resolution = m
                .try_output_resolution(resolution)
                .with_context(|| format!("MapSeq2d step {idx}"))?;
        }
        Ok(resolution)
    }

    /// Predicts the output shape for an input shape.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) if the input's
    /// channels differ from those the sequence requires, or its resolution
    /// has no legal output.
    fn try_output_shape(
        &self,
        input_shape: [usize; 4],
    ) -> BunsenResult<[usize; 4]> {
        let [batch, channels, height, width] = input_shape;
        self.try_check_takes("MapSeq2d", "input_shape".into(), channels)?;
        let [h, w] = self.try_output_resolution([height, width])?;
        Ok([batch, self.out_channels_for(channels), h, w])
    }
}

/// [`MapSeq2d`] Config.
/// Implements [`MapSeq2dMeta`].
#[derive(Config, Debug)]
pub struct MapSeq2dConfig {
    /// The steps, in order.
    pub steps: Vec<MapStep2dConfig>,
}

impl MapSeq2dMeta for MapSeq2dConfig {
    fn step_metas(&self) -> Vec<&dyn MapStep2dMeta> {
        step_metas(&self.steps)
    }
}

impl MapSeq2dConfig {
    /// A sequence of conv blocks.
    pub fn convs(blocks: Vec<ConvBlock2dConfig>) -> Self {
        Self::new(blocks.into_iter().map(MapStep2dConfig::Conv).collect())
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
        f: impl Fn(ConvBlock2dConfig) -> ConvBlock2dConfig,
    ) -> Self {
        Self::new(
            self.steps
                .into_iter()
                .map(|s| match s {
                    MapStep2dConfig::Conv(c) => MapStep2dConfig::Conv(f(c)),
                    other => other,
                })
                .collect(),
        )
    }
}

impl ModuleInit<MapSeq2d> for MapSeq2dConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<MapSeq2d> {
        self.try_validate()?;
        let steps = self
            .steps
            .iter()
            .map(|s| s.try_init(device))
            .collect::<BunsenResult<Vec<_>>>()?;
        MapSeq2d::try_new(steps)
    }
}

/// A sequence of [`MapStep2d`]s on a `[batch, channels, height, width]`
/// feature map, run in order.
///
/// Built (and validated) by [`Self::try_new`] or [`MapSeq2dConfig`].
/// Implements [`MapSeq2dMeta`].
///
/// ## Architecture
#[doc = architecture_doc!("map_algebra/summary")]
///
/// See [The Map Algebra][mp:map_algebra] for the rest: the step kinds,
/// how a sequence folds its steps' channels and geometry, its taps and
/// regularizer site, and the residual, aggregation and drop steps that hold
/// sequences of their own.
///
/// [mp:map_algebra]: https://zspacelabs.ai/bunsen/book/modelopedia/d-maps.html
#[derive(Module, Debug)]
pub struct MapSeq2d {
    /// The steps, in order.
    pub steps: Vec<MapStep2d>,
}

impl MapSeq2dMeta for MapSeq2d {
    fn step_metas(&self) -> Vec<&dyn MapStep2dMeta> {
        step_metas(&self.steps)
    }
}

impl MapSeq2d {
    /// A validated sequence of `steps`.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), as
    /// [`MapSeq2dMeta::try_validate`].
    pub fn try_new(steps: Vec<MapStep2d>) -> BunsenResult<Self> {
        let seq = Self { steps };
        seq.try_validate()?;
        Ok(seq)
    }

    /// A checkpoint's flatly named, 1-based convolutions, relative to their
    /// shared name prefix, onto a sequence of conv steps, relative to it:
    /// `{n}.{rest}` is step `n - 1`'s `conv.{rest}`, and `0.{rest}` is
    /// dropped. A name under the prefix that is not numbered goes on to the
    /// enclosing map's next rule ([`Rekey::pass_rest`]).
    ///
    /// ```
    /// use bunsen::{
    ///     blocks::maps::MapSeq2d,
    ///     burner::module::Rekey,
    /// };
    /// let rekey = Rekey::keep_rest().mount(
    ///     "conv",
    ///     "encoder.stem.",
    ///     MapSeq2d::one_based_conv_rekey(),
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
        seq_chain::one_based_conv_rekey()
    }

    /// Applies the steps in order.
    ///
    /// # Arguments
    ///
    /// - `input`: `[batch, channels, height, width]`.
    ///
    /// # Returns
    ///
    /// `[batch, out_channels, out_height, out_width]`, as
    /// [`MapSeq2dMeta::try_output_shape`] predicts.
    pub fn forward(
        &self,
        input: Tensor<4>,
    ) -> Tensor<4> {
        self.forward_with_frame_attention(input, &mut FrameSelfAttention::forward)
    }

    /// Applies the steps in order, each frame attention in them run by
    /// `attend` ([`MapStep2d::forward_with_frame_attention`]).
    ///
    /// # Arguments
    ///
    /// - `input`: `[batch, channels, height, width]`.
    /// - `attend`: runs each frame attention on its input.
    ///
    /// # Returns
    ///
    /// As [`Self::forward`].
    pub fn forward_with_frame_attention(
        &self,
        input: Tensor<4>,
        attend: &mut FrameAttentionRun<'_>,
    ) -> Tensor<4> {
        #[cfg(any(debug_assertions, test))]
        let [batch, out_channels, out_height, out_width] = self
            .try_output_shape(input.dims())
            .unwrap_or_else(|e| panic!("a map sequence's input: {e}"));
        let output = self
            .steps
            .iter()
            .fold(input, |x, s| s.forward_with_frame_attention(x, attend));
        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            ["batch", "out_channels", "out_height", "out_width"],
            &output.dims(),
            &[
                ("batch", batch),
                ("out_channels", out_channels),
                ("out_height", out_height),
                ("out_width", out_width)
            ]
        );
        output
    }

    /// Applies the steps in order, with `f` run at the last step's
    /// regularizer site ([`MapStep2d::map_forward`]).
    ///
    /// # Arguments
    ///
    /// - `input`: `[batch, channels, height, width]`.
    /// - `f`: an endofunction over the last step's map at that site.
    ///
    /// # Returns
    ///
    /// As [`Self::forward`].
    pub fn map_forward<F>(
        &self,
        input: Tensor<4>,
        f: F,
    ) -> Tensor<4>
    where
        F: FnOnce(Tensor<4>) -> Tensor<4>,
    {
        self.map_forward_with_frame_attention(input, f, &mut FrameSelfAttention::forward)
    }

    /// [`map_forward`](Self::map_forward), each frame attention in the steps
    /// run by `attend` ([`MapStep2d::forward_with_frame_attention`]).
    pub fn map_forward_with_frame_attention<F>(
        &self,
        input: Tensor<4>,
        f: F,
        attend: &mut FrameAttentionRun<'_>,
    ) -> Tensor<4>
    where
        F: FnOnce(Tensor<4>) -> Tensor<4>,
    {
        match self.steps.split_last() {
            Some((last, init)) => {
                let x = init
                    .iter()
                    .fold(input, |x, s| s.forward_with_frame_attention(x, attend));
                last.map_forward_with_frame_attention(x, f, attend)
            }
            None => f(input),
        }
    }

    /// Sets every drop in the sequence to `options`
    /// ([`MapStep2d::with_drop_block`]).
    pub fn with_drop_block(
        self,
        options: &DropBlockOptions,
    ) -> Self {
        Self {
            steps: self
                .steps
                .into_iter()
                .map(|s| s.with_drop_block(options))
                .collect(),
        }
    }

    /// The sequence's drops, nested ones included, in forward order: a drop,
    /// then those in its wrapped steps; those in a residual's path and an
    /// aggregation's chain.
    pub fn drops(&self) -> Vec<&MapDrop2d> {
        let mut out = Vec::new();
        self.collect_drops(&mut out);
        out
    }

    /// Pushes the sequence's drops onto `out` ([`Self::drops`]).
    pub(crate) fn collect_drops<'a>(
        &'a self,
        out: &mut Vec<&'a MapDrop2d>,
    ) {
        self.steps.iter().for_each(|s| s.collect_drops(out));
    }

    /// The sequence's residuals, nested ones included, in forward order: a
    /// residual, then those in its path; those in an aggregation's chain and
    /// in a drop's wrapped steps.
    pub fn residuals(&self) -> Vec<&MapResidual2d> {
        let mut out = Vec::new();
        self.collect_residuals(&mut out);
        out
    }

    /// Pushes the sequence's residuals onto `out` ([`Self::residuals`]).
    pub(crate) fn collect_residuals<'a>(
        &'a self,
        out: &mut Vec<&'a MapResidual2d>,
    ) {
        self.steps.iter().for_each(|s| s.collect_residuals(out));
    }

    /// The sequence with `f` applied to each of its residuals, in
    /// [`Self::residuals`]' order ([`MapStep2d::map_residuals`]).
    pub fn map_residuals<F>(
        self,
        f: &mut F,
    ) -> Self
    where
        F: FnMut(MapResidual2d) -> MapResidual2d,
    {
        Self {
            steps: self.steps.into_iter().map(|s| s.map_residuals(f)).collect(),
        }
    }

    /// Applies the steps in order, returning every step's output.
    ///
    /// # Arguments
    ///
    /// - `input`: `[batch, channels, height, width]`.
    ///
    /// # Returns
    ///
    /// One map per step, in order; the last is [`Self::forward`]'s.
    pub fn forward_taps(
        &self,
        input: Tensor<4>,
    ) -> Vec<Tensor<4>> {
        self.forward_taps_with_frame_attention(input, &mut FrameSelfAttention::forward)
    }

    /// [`forward_taps`](Self::forward_taps), each frame attention in the
    /// steps run by `attend` ([`MapStep2d::forward_with_frame_attention`]).
    pub fn forward_taps_with_frame_attention(
        &self,
        input: Tensor<4>,
        attend: &mut FrameAttentionRun<'_>,
    ) -> Vec<Tensor<4>> {
        let mut x = input;
        self.steps
            .iter()
            .map(|s| {
                x = s.forward_with_frame_attention(x.clone(), attend);
                x.clone()
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use burn::{
        nn::{
            PaddingConfig2d,
            conv::Conv2dConfig,
            pool::MaxPool2dConfig,
        },
        tensor::Distribution,
    };
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::conv::ConvBlock2d,
        errors::testing::{
            ErrorMatcher,
            predicate,
        },
        support::testing::{
            cpu_device,
            seeded_tensor,
        },
    };

    /// A "same"-padded 3x3 conv block (`out = in / stride` per dim).
    fn block_config(
        in_channels: usize,
        out_channels: usize,
        stride: usize,
    ) -> ConvBlock2dConfig {
        ConvBlock2dConfig::new(
            Conv2dConfig::new([in_channels, out_channels], [3, 3])
                .with_stride([stride, stride])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .with_bias(false),
        )
        .with_norm(None)
        .with_act(Some(BunsenActivationConfig::Relu))
    }

    fn block(
        in_channels: usize,
        out_channels: usize,
        stride: usize,
    ) -> MapStep2d {
        MapStep2d::Conv(block_config(in_channels, out_channels, stride).init(&cpu_device()))
    }

    /// A stride-1, size-keeping `k x k` max pool.
    fn pool(k: usize) -> MapStep2dConfig {
        let p = k / 2;
        MapStep2dConfig::MaxPool(
            MaxPool2dConfig::new([k, k])
                .with_strides([1, 1])
                .with_padding(PaddingConfig2d::Explicit(p, p, p, p)),
        )
    }

    /// An empty step list is `Constraint` (`ZeroOrEmpty`), from the module and
    /// from the config alike.
    #[test]
    fn test_validate_empty() {
        let empty = ErrorMatcher::constraint()
            .cause(predicate("empty steps", |e: &ConstraintError| {
                e.rule == Rule::ZeroOrEmpty
            }));
        empty.assert_err(&MapSeq2d::try_new(vec![]));
        empty.assert_err(&MapSeq2dConfig::new(vec![]).try_validate());
    }

    /// A channel break is refused at its index, across a pool (which passes
    /// channels through).
    #[test]
    #[serial]
    fn test_validate_channel_mismatch() {
        let chain = |index| {
            ErrorMatcher::constraint().cause(predicate(
                "a chain break",
                move |e: &ConstraintError| matches!(e.rule, Rule::Chain { index: i, .. } if i == index),
            ))
        };
        chain(1).assert_err(&MapSeq2d::try_new(vec![block(2, 4, 1), block(8, 16, 1)]));
        let config = MapSeq2dConfig::new(vec![
            MapStep2dConfig::Conv(block_config(2, 4, 1)),
            pool(3),
            MapStep2dConfig::Conv(block_config(8, 16, 1)),
        ]);
        let result: BunsenResult<MapSeq2d> = config.try_init(&cpu_device());
        chain(2).assert_err(&result);
    }

    /// Channels, stride and resolution fold through conv and pool steps; the
    /// config and the module agree.
    #[test]
    #[serial]
    fn test_meta() {
        let config = MapSeq2dConfig::new(vec![
            MapStep2dConfig::Conv(block_config(2, 4, 2)),
            pool(5),
            MapStep2dConfig::Conv(block_config(4, 8, 2)),
        ]);
        let seq: MapSeq2d = config.init(&cpu_device());
        for meta in [&config as &dyn MapSeq2dMeta, &seq] {
            assert_eq!(meta.len(), 3);
            assert_eq!(meta.in_channels(), Some(2));
            assert_eq!(meta.out_channels(), Some(8));
            assert_eq!(meta.stride(), [4, 4]);
            assert_eq!(meta.try_output_shape([1, 2, 16, 16]).unwrap(), [1, 8, 4, 4]);
        }
    }

    /// A sequence that opens with a pool takes the channels its first conv
    /// requires; a pool-only sequence takes any.
    #[test]
    #[serial]
    fn test_leading_pool() {
        let seq: MapSeq2d =
            MapSeq2dConfig::new(vec![pool(3), MapStep2dConfig::Conv(block_config(3, 6, 1))])
                .init(&cpu_device());
        assert_eq!(seq.in_channels(), Some(3));
        ErrorMatcher::constraint().assert_err(&seq.try_output_shape([1, 4, 8, 8]));

        let pools: MapSeq2d = MapSeq2dConfig::new(vec![pool(5), pool(5)]).init(&cpu_device());
        assert_eq!(pools.in_channels(), None);
        assert_eq!(pools.try_output_shape([2, 7, 9, 9]).unwrap(), [2, 7, 9, 9]);
    }

    /// A strided, valid pool follows the conv arithmetic.
    #[test]
    #[serial]
    fn test_pool_geometry() {
        let seq: MapSeq2d = MapSeq2dConfig::new(vec![MapStep2dConfig::MaxPool(
            MaxPool2dConfig::new([3, 3]).with_strides([2, 2]),
        )])
        .init(&cpu_device());
        // floor((9 - 3) / 2) + 1 = 4.
        assert_eq!(seq.try_output_resolution([9, 9]).unwrap(), [4, 4]);
        let x = seeded_tensor::<4>(7, [1, 2, 9, 9], Distribution::Default, &cpu_device());
        assert_eq!(seq.forward(x).dims(), [1, 2, 4, 4]);
    }

    /// `forward_taps` returns each step's output; the last is the forward's.
    #[test]
    #[serial]
    fn test_forward_taps() {
        let device = cpu_device();
        let seq: MapSeq2d = MapSeq2dConfig::new(vec![
            MapStep2dConfig::Conv(block_config(2, 4, 1)),
            pool(5),
            pool(5),
        ])
        .init(&device);
        let x = seeded_tensor::<4>(13, [1, 2, 8, 8], Distribution::Default, &device);
        let taps = seq.forward_taps(x.clone());
        assert_eq!(taps.len(), 3);
        taps[2].to_data().assert_eq(&seq.forward(x).to_data(), true);
    }

    /// The forward is the conv blocks' forwards in order, as a conv sequence's
    /// was.
    #[test]
    #[serial]
    fn test_forward_matches_sequential() {
        let device = cpu_device().autodiff();
        let blocks: Vec<ConvBlock2d> = vec![
            block_config(2, 4, 2).init(&device),
            block_config(4, 8, 1).init(&device),
        ];
        let expected_blocks = blocks.clone();
        let seq = MapSeq2d::try_new(blocks.into_iter().map(MapStep2d::Conv).collect()).unwrap();
        let input = seeded_tensor::<4>(103, [2, 2, 8, 8], Distribution::Default, &device);
        let expected = expected_blocks
            .iter()
            .fold(input.clone(), |x, b| b.forward(x));
        seq.forward(input)
            .to_data()
            .assert_eq(&expected.to_data(), true);
    }
}
