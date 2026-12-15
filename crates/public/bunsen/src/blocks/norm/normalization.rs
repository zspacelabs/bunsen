//! The norm seam's enum and its config.

use burn::{
    nn::{
        BatchNorm,
        BatchNormConfig,
        GroupNorm,
        GroupNormConfig,
        Identity,
        LayerNormConfig,
        RmsNorm,
        RmsNormConfig,
    },
    prelude::*,
    tensor::{
        DType,
        FloatDType,
    },
};

use super::{
    BunsenLayerNormConfig,
    EvoNormS0,
    EvoNormS0Config,
    LayerNorm,
};
use crate::{
    burner::module::{
        Forward1Module,
        InputDTypes,
        ModuleInit,
        ResultDType,
    },
    errors::{
        BunsenResult,
        ConstraintError,
        Rule,
    },
    ops::norm::RmsNormOptions,
};

/// A [`BunsenNormalization`]'s config: its kind, and that kind's burn config.
#[derive(Config, Debug)]
pub enum BunsenNormalizationConfig {
    /// No normalization: the input as it is.
    Identity,

    /// burn's [`BatchNorm`].
    Batch(BatchNormConfig),

    /// burn's [`GroupNorm`]: its features are its `num_channels`, split into
    /// `num_groups` groups.
    Group(GroupNormConfig),

    /// bunsen's layer norm ([`BunsenNormalization::Layer`]); its serde form
    /// is burn's [`LayerNormConfig`]'s.
    Layer(BunsenLayerNormConfig),

    /// burn's [`RmsNorm`], its forward bunsen's ([`BunsenNormalization::Rms`]).
    Rms(RmsNormConfig),

    /// `EvoNorm-S0` ([`EvoNormS0`]): a norm with its own activation.
    EvoS0(EvoNormS0Config),

    /// bunsen's layer norm over the channel axis (axis 1) of a
    /// `[batch, channels, ...]` input ([`BunsenNormalization::ChannelLayer`]).
    ChannelLayer(BunsenLayerNormConfig),

    /// burn's [`RmsNorm`]'s parameters over the channel axis (axis 1) of a
    /// `[batch, channels, ...]` input ([`BunsenNormalization::ChannelRms`]).
    ChannelRms(RmsNormConfig),
}

/// The axis a norm's features lie on.
///
/// A channels-first map (`[batch, channels, ...]`, a conv's input and output)
/// needs a [`Channel`](Self::Channel) norm. A [`Last`](Self::Last) norm there
/// would normalize over the map's last spatial axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormAxis {
    /// Axis 1: [`Batch`](BunsenNormalization::Batch),
    /// [`Group`](BunsenNormalization::Group),
    /// [`EvoS0`](BunsenNormalization::EvoS0),
    /// [`ChannelLayer`](BunsenNormalization::ChannelLayer) and
    /// [`ChannelRms`](BunsenNormalization::ChannelRms).
    Channel,

    /// The last axis: [`Layer`](BunsenNormalization::Layer) and
    /// [`Rms`](BunsenNormalization::Rms), the token norms.
    Last,
}

impl From<EvoNormS0Config> for BunsenNormalizationConfig {
    fn from(config: EvoNormS0Config) -> Self {
        Self::EvoS0(config)
    }
}

impl From<BatchNormConfig> for BunsenNormalizationConfig {
    fn from(config: BatchNormConfig) -> Self {
        Self::Batch(config)
    }
}

impl From<GroupNormConfig> for BunsenNormalizationConfig {
    fn from(config: GroupNormConfig) -> Self {
        Self::Group(config)
    }
}

impl From<BunsenLayerNormConfig> for BunsenNormalizationConfig {
    fn from(config: BunsenLayerNormConfig) -> Self {
        Self::Layer(config)
    }
}

impl From<LayerNormConfig> for BunsenNormalizationConfig {
    fn from(config: LayerNormConfig) -> Self {
        Self::Layer(config.into())
    }
}

impl From<RmsNormConfig> for BunsenNormalizationConfig {
    fn from(config: RmsNormConfig) -> Self {
        Self::Rms(config)
    }
}

/// The norm, on `device`.
///
/// # Errors
///
/// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for a group norm
/// whose channels don't split into its groups.
impl ModuleInit<BunsenNormalization> for BunsenNormalizationConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<BunsenNormalization> {
        Ok(match self {
            Self::Identity => BunsenNormalization::Identity(Identity::new()),
            Self::Batch(config) => BunsenNormalization::Batch(config.init(device)),
            Self::Group(config) => {
                if config.num_groups == 0 {
                    return Err(
                        ConstraintError::zero_or_empty("GroupNormConfig", "num_groups").into(),
                    );
                }
                if !config.num_channels.is_multiple_of(config.num_groups) {
                    return Err(ConstraintError::new(
                        "GroupNormConfig",
                        "num_channels",
                        Rule::NotMultiple {
                            value: config.num_channels,
                            of: format!("num_groups ({})", config.num_groups),
                        },
                    )
                    .into());
                }
                BunsenNormalization::Group(config.init(device))
            }
            Self::Layer(config) => BunsenNormalization::Layer(config.try_init(device)?),
            Self::Rms(config) => BunsenNormalization::Rms(config.init(device)),
            Self::EvoS0(config) => BunsenNormalization::EvoS0(config.try_init(device)?),
            Self::ChannelLayer(config) => {
                BunsenNormalization::ChannelLayer(config.try_init(device)?)
            }
            Self::ChannelRms(config) => BunsenNormalization::ChannelRms(config.init(device)),
        })
    }
}

impl BunsenNormalizationConfig {
    /// This config for `num_features` features; [`Identity`](Self::Identity)
    /// has none.
    pub fn with_num_features(
        self,
        num_features: usize,
    ) -> Self {
        match self {
            Self::Identity => self,
            Self::Batch(config) => BatchNormConfig {
                num_features,
                ..config
            }
            .into(),
            Self::Group(config) => GroupNormConfig {
                num_channels: num_features,
                ..config
            }
            .into(),
            Self::Layer(config) => BunsenLayerNormConfig {
                d_model: num_features,
                ..config
            }
            .into(),
            Self::Rms(config) => RmsNormConfig {
                d_model: num_features,
                ..config
            }
            .into(),
            Self::EvoS0(config) => EvoNormS0Config {
                num_features,
                ..config
            }
            .into(),
            Self::ChannelLayer(config) => Self::ChannelLayer(BunsenLayerNormConfig {
                d_model: num_features,
                ..config
            }),
            Self::ChannelRms(config) => Self::ChannelRms(RmsNormConfig {
                d_model: num_features,
                ..config
            }),
        }
    }

    /// The features it normalizes; 0 for [`Identity`](Self::Identity).
    pub fn num_features(&self) -> usize {
        match self {
            Self::Identity => 0,
            Self::Batch(config) => config.num_features,
            Self::Group(config) => config.num_channels,
            Self::Layer(config) | Self::ChannelLayer(config) => config.d_model,
            Self::Rms(config) | Self::ChannelRms(config) => config.d_model,
            Self::EvoS0(config) => config.num_features,
        }
    }

    /// The axis its features lie on; `None` for
    /// [`Identity`](Self::Identity), which has none.
    pub fn axis(&self) -> Option<NormAxis> {
        match self {
            Self::Identity => None,
            Self::Layer(_) | Self::Rms(_) => Some(NormAxis::Last),
            Self::Batch(_)
            | Self::Group(_)
            | Self::EvoS0(_)
            | Self::ChannelLayer(_)
            | Self::ChannelRms(_) => Some(NormAxis::Channel),
        }
    }

    /// Checks that it fits a channels-first map, for `owner`'s `field`.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause, for a [`Last`](NormAxis::Last) norm
    /// ([`Layer`](Self::Layer), [`Rms`](Self::Rms)): its channels-first form is
    /// [`ChannelLayer`](Self::ChannelLayer) or [`ChannelRms`](Self::ChannelRms).
    pub fn try_check_channels_first(
        &self,
        owner: &'static str,
        field: &'static str,
    ) -> BunsenResult<()> {
        if self.axis() == Some(NormAxis::Last) {
            return Err(ConstraintError::custom(
                owner,
                field,
                "a last-axis norm (layer, RMS) on a channels-first map normalizes over its last \
                 spatial axis; use its channel form (ChannelLayer, ChannelRms)",
            )
            .into());
        }
        Ok(())
    }
}

/// A normalization layer: burn's, behind bunsen's seam (the
/// [module docs](super)).
#[derive(Module, Debug)]
pub enum BunsenNormalization {
    /// No normalization.
    Identity(Identity),

    /// burn's [`BatchNorm`].
    Batch(BatchNorm),

    /// burn's [`GroupNorm`], over a `[batch, channels, ...]` input.
    Group(GroupNorm),

    /// A layer norm: burn's `LayerNorm`'s parameters, under bunsen's forward
    /// ([`LayerNorm::forward`]).
    Layer(LayerNorm),

    /// burn's [`RmsNorm`]'s parameters, under bunsen's forward
    /// ([`forward`](Self::forward)).
    Rms(RmsNorm),

    /// `EvoNorm-S0`, over a `[batch, channels, ...]` input; its activation
    /// its own.
    EvoS0(EvoNormS0),

    /// [`Layer`](Self::Layer) over the channel axis (axis 1) of a
    /// `[batch, channels, ...]` input.
    ChannelLayer(LayerNorm),

    /// [`Rms`](Self::Rms) over the channel axis (axis 1) of a
    /// `[batch, channels, ...]` input.
    ChannelRms(RmsNorm),
}

impl From<RmsNorm> for BunsenNormalization {
    fn from(layer: RmsNorm) -> Self {
        Self::Rms(layer)
    }
}

impl From<BatchNorm> for BunsenNormalization {
    fn from(layer: BatchNorm) -> Self {
        Self::Batch(layer)
    }
}

impl From<GroupNorm> for BunsenNormalization {
    fn from(layer: GroupNorm) -> Self {
        Self::Group(layer)
    }
}

impl BunsenNormalization {
    /// `input`, normalized; in `input`'s dtype.
    ///
    /// [`Rms`](Self::Rms) and [`Layer`](Self::Layer) normalize over the last
    /// axis, an f16 or bf16 input in f32, their parameters cast to match;
    /// [`ChannelRms`](Self::ChannelRms) and
    /// [`ChannelLayer`](Self::ChannelLayer) are the same over axis 1. The
    /// other kinds are burn's forwards.
    pub fn forward<const D: usize>(
        &self,
        input: Tensor<D>,
    ) -> Tensor<D> {
        match self {
            Self::Identity(norm) => norm.forward(input),
            Self::Batch(norm) => norm.forward(input),
            Self::Group(norm) => norm.forward(input),
            Self::Layer(norm) => norm.forward(input),
            Self::Rms(norm) => rms_forward(norm, input),
            Self::EvoS0(norm) => norm.forward(input),
            Self::ChannelLayer(norm) => norm.forward(input.swap_dims(1, D - 1)).swap_dims(1, D - 1),
            Self::ChannelRms(norm) => {
                rms_forward(norm, input.swap_dims(1, D - 1)).swap_dims(1, D - 1)
            }
        }
    }

    /// `input`, normalized as [`forward`](Self::forward) normalizes it, in
    /// `input`'s dtype, but computed in `dtype` where the kind can be:
    /// - a [`Batch`](Self::Batch) norm computes in `dtype` as it is when its
    ///   parameters are placed in `dtype`; else, outside training, with its
    ///   statistics and affine cast to `dtype` for the call; in training (on an
    ///   autodiff device), where a step updates its statistics, in its
    ///   parameters' dtype;
    /// - any other kind computes in its parameters' dtype ([`Rms`](Self::Rms)
    ///   and [`Layer`](Self::Layer) widen a half input there themselves).
    ///
    /// Either way the input is cast to the dtype computed in and the result
    /// cast back, rounding once: a norm never sees an input of another dtype
    /// than its parameters', which burn would compute as garbage.
    pub fn forward_at<const D: usize>(
        &self,
        input: Tensor<D>,
        dtype: DType,
    ) -> Tensor<D> {
        let in_dtype = input.dtype();
        let own = crate::burner::module::module_float_dtype(self).map(DType::from);
        match self {
            Self::Batch(norm) if !input.device().is_autodiff() && own != Some(dtype) => {
                let device = input.device();
                let at = |t: Tensor<1>| t.to_device(&device).cast(dtype);
                burn::tensor::module::batch_norm(
                    input.cast(dtype),
                    at(norm.gamma.val()),
                    at(norm.beta.val()),
                    at(norm.running_mean.value()),
                    at(norm.running_var.value()),
                    norm.epsilon,
                )
                .cast(in_dtype)
            }
            Self::Batch(_) if own == Some(dtype) => self.forward(input.cast(dtype)).cast(in_dtype),
            // Any other kind; or a batch norm in training whose parameters are
            // in another dtype, which computes (and updates its statistics) in
            // theirs.
            _ => match own {
                Some(own) if own != in_dtype => self.forward(input.cast(own)).cast(in_dtype),
                _ => self.forward(input),
            },
        }
    }

    /// The axis its features lie on; `None` for
    /// [`Identity`](Self::Identity), which has none.
    pub fn axis(&self) -> Option<NormAxis> {
        match self {
            Self::Identity(_) => None,
            Self::Layer(_) | Self::Rms(_) => Some(NormAxis::Last),
            Self::Batch(_)
            | Self::Group(_)
            | Self::EvoS0(_)
            | Self::ChannelLayer(_)
            | Self::ChannelRms(_) => Some(NormAxis::Channel),
        }
    }

    /// The features it normalizes; 0 for [`Identity`](Self::Identity).
    pub fn num_features(&self) -> usize {
        match self {
            Self::Identity(_) => 0,
            Self::Batch(norm) => norm.gamma.shape()[0],
            Self::Group(norm) => norm.num_channels,
            Self::Layer(norm) | Self::ChannelLayer(norm) => norm.gamma.shape()[0],
            Self::Rms(norm) | Self::ChannelRms(norm) => norm.gamma.shape()[0],
            Self::EvoS0(norm) => norm.num_features(),
        }
    }

    /// The epsilon it adds to the variance; `None` for
    /// [`Identity`](Self::Identity).
    pub fn epsilon(&self) -> Option<f64> {
        match self {
            Self::Identity(_) => None,
            Self::Batch(norm) => Some(norm.epsilon),
            Self::Group(norm) => Some(norm.epsilon),
            Self::Layer(norm) | Self::ChannelLayer(norm) => Some(norm.epsilon),
            Self::Rms(norm) | Self::ChannelRms(norm) => Some(norm.epsilon),
            Self::EvoS0(norm) => Some(norm.epsilon),
        }
    }

    /// The float dtype of its parameters; `None` for
    /// [`Identity`](Self::Identity) and a group norm without an affine.
    pub fn param_dtype(&self) -> Option<FloatDType> {
        let gamma = match self {
            Self::Identity(_) => return None,
            Self::Batch(norm) => norm.gamma.val(),
            Self::Group(norm) => norm.gamma.as_ref()?.val(),
            Self::Layer(norm) | Self::ChannelLayer(norm) => norm.gamma.val(),
            Self::Rms(norm) | Self::ChannelRms(norm) => norm.gamma.val(),
            Self::EvoS0(norm) => norm.weight.val(),
        };
        Some(FloatDType::from(gamma.dtype()))
    }
}

/// bunsen's RMS forward over the last axis: a half input normalized in f32 and
/// narrowed before the gain.
fn rms_forward<const D: usize>(
    norm: &RmsNorm,
    input: Tensor<D>,
) -> Tensor<D> {
    let dtype = input.dtype();
    RmsNormOptions::default()
        .with_eps(norm.epsilon as f32)
        .with_widen_input(Some(FloatDType::F32))
        .with_widen_sum(None)
        .norm(input)
        * norm.gamma.val().cast(dtype).unsqueeze()
}

impl<const D: usize> Forward1Module<Tensor<D>> for BunsenNormalization {
    type Output = Tensor<D>;

    /// [`BunsenNormalization::forward`].
    fn forward(
        &self,
        input: Tensor<D>,
    ) -> Tensor<D> {
        BunsenNormalization::forward(self, input)
    }
}

impl InputDTypes for BunsenNormalization {
    /// Its parameters' dtype, or f32 for [`Identity`](Self::Identity).
    fn preferred_dtype(&self) -> FloatDType {
        self.param_dtype().unwrap_or(FloatDType::F32)
    }

    /// Every float dtype: it computes a half input in f32, and returns the
    /// input's dtype.
    fn accepts_dtype(
        &self,
        _dtype: FloatDType,
    ) -> bool {
        true
    }
}

impl ResultDType for BunsenNormalization {
    /// The input's.
    fn result_dtype(
        &self,
        input: FloatDType,
    ) -> FloatDType {
        input
    }
}

#[cfg(test)]
mod tests {
    use burn::{
        nn::norm::NormalizationConfig,
        tensor::{
            DType,
            Tolerance,
        },
    };
    use serial_test::serial;

    use super::*;
    use crate::{
        burner::module::DTypeMapper,
        errors::testing::ErrorMatcher,
        support::testing::{
            cpu_device,
            matching::TensorMatcher,
        },
    };

    fn input(device: &Device) -> Tensor<2> {
        Tensor::from_data(
            [[0.5f32, -1.25, 2.0, 3.5], [-0.75, 4.0, 1.5, -2.25]],
            (device, DType::F32),
        )
    }

    /// In f32, the RMS forward is burn's.
    #[test]
    #[serial]
    fn test_rms_f32_is_burns() {
        let device = cpu_device();
        let config = RmsNormConfig::new(4);
        let BunsenNormalization::Rms(norm) =
            BunsenNormalizationConfig::from(config.clone()).init(&device)
        else {
            unreachable!()
        };
        let ours = BunsenNormalization::Rms(norm.clone()).forward(input(&device));
        let burns = norm.forward(input(&device));
        ours.into_data()
            .assert_approx_eq::<f32>(&burns.into_data(), Tolerance::absolute(1e-6));
    }

    /// A bf16 input is normalized in f32 and narrowed once: within bf16's
    /// rounding of the f32 result, and the output is bf16.
    #[test]
    #[serial]
    fn test_rms_half_input_computes_in_f32() {
        let device = cpu_device();
        let norm = BunsenNormalizationConfig::from(RmsNormConfig::new(4)).init(&device);
        let reference = norm.forward(input(&device));
        let half = norm.forward(input(&device).cast(DType::BF16));
        TensorMatcher::close_to(&reference, Tolerance::absolute(2e-2))
            .dtype(DType::BF16)
            .assert(&half);
    }

    /// A gain kept in f32 meets a bf16 input in the input's dtype: no mixed
    /// op (which burn-flex would refuse), and the output is bf16.
    #[test]
    #[serial]
    fn test_rms_f32_gain_with_half_input() {
        let device = cpu_device();
        let norm = BunsenNormalizationConfig::from(RmsNormConfig::new(4)).init(&device);
        assert_eq!(norm.param_dtype(), Some(FloatDType::F32));
        let out = norm.forward(input(&device).cast(DType::BF16));
        assert_eq!(out.dtype(), DType::BF16);

        let half = norm.map(&mut DTypeMapper::new(DType::BF16));
        assert_eq!(half.preferred_dtype(), FloatDType::BF16);
        assert_eq!(half.forward(input(&device)).dtype(), DType::F32);
        assert_eq!(half.result_dtype(FloatDType::F32), FloatDType::F32);
    }

    /// The kinds and their features, as burn's wrapper has them.
    #[test]
    #[serial]
    fn test_kinds_and_features() {
        let device = cpu_device();
        let identity = BunsenNormalizationConfig::Identity;
        assert_eq!(identity.clone().with_num_features(8).num_features(), 0);
        let x = input(&device);
        identity
            .init(&device)
            .forward(x.clone())
            .into_data()
            .assert_eq(&x.clone().into_data(), true);
        for config in [
            BunsenNormalizationConfig::from(LayerNormConfig::new(0)),
            BunsenNormalizationConfig::from(RmsNormConfig::new(0)),
            BunsenNormalizationConfig::from(BatchNormConfig::new(0)),
            BunsenNormalizationConfig::from(GroupNormConfig::new(2, 0)),
        ] {
            let config = config.with_num_features(4);
            assert_eq!(config.num_features(), 4);
            assert_eq!(config.init(&device).num_features(), 4);
        }
        let layer = BunsenNormalizationConfig::from(LayerNormConfig::new(4)).init(&device);
        assert_eq!(
            layer.forward(x.clone().cast(DType::BF16)).dtype(),
            DType::BF16
        );
    }

    /// The channel forms are their last-axis forms over axis 1: the same
    /// values as moving the channels last, normalizing, and moving them back.
    #[test]
    #[serial]
    fn test_channel_forms_normalize_axis_1() {
        let device = cpu_device();
        let x = crate::support::testing::seeded_tensor::<4>(
            7,
            [2, 3, 4, 5],
            burn::tensor::Distribution::Default,
            &device,
        );
        for (channel, last) in [
            (
                BunsenNormalizationConfig::ChannelLayer(BunsenLayerNormConfig::new(3)),
                BunsenNormalizationConfig::Layer(BunsenLayerNormConfig::new(3)),
            ),
            (
                BunsenNormalizationConfig::ChannelRms(RmsNormConfig::new(3)),
                BunsenNormalizationConfig::Rms(RmsNormConfig::new(3)),
            ),
        ] {
            assert_eq!(channel.axis(), Some(NormAxis::Channel));
            assert_eq!(last.axis(), Some(NormAxis::Last));
            let channel = channel.init(&device);
            assert_eq!(channel.axis(), Some(NormAxis::Channel));
            assert_eq!(channel.num_features(), 3);
            let expected = last
                .init(&device)
                .forward(x.clone().swap_dims(1, 3))
                .swap_dims(1, 3);
            channel
                .forward(x.clone())
                .into_data()
                .assert_eq(&expected.into_data(), true);
        }
    }

    /// Every kind but layer and RMS lies on the channel axis, and fits a
    /// channels-first map; layer and RMS are refused there.
    #[test]
    fn test_axes_and_channels_first_check() {
        assert_eq!(BunsenNormalizationConfig::Identity.axis(), None);
        for config in [
            BunsenNormalizationConfig::Identity,
            BatchNormConfig::new(4).into(),
            GroupNormConfig::new(2, 4).into(),
            BunsenNormalizationConfig::ChannelLayer(BunsenLayerNormConfig::new(4)),
            BunsenNormalizationConfig::ChannelRms(RmsNormConfig::new(4)),
        ] {
            config.try_check_channels_first("Owner", "norm").unwrap();
        }
        for config in [
            BunsenNormalizationConfig::from(LayerNormConfig::new(4)),
            RmsNormConfig::new(4).into(),
        ] {
            ErrorMatcher::constraint()
                .assert_err(&config.try_check_channels_first("Owner", "norm"));
        }
    }

    /// The layer norm is burn's in f32.
    #[test]
    #[serial]
    fn test_layer_matches_burn() {
        let device = cpu_device();
        let config = LayerNormConfig::new(4);
        let ours = BunsenNormalizationConfig::from(config.clone()).init(&device);
        let burns = config.init(&device);
        let x = input(&device);
        ours.forward(x.clone()).into_data().assert_approx_eq::<f32>(
            &burns.forward(x.clone()).into_data(),
            Tolerance::absolute(1e-6),
        );
    }

    /// The layer norm computes a bf16 input in f32 with an f32 gain (which
    /// burn's own refuses on flex), close to burn's f32 result, returned in
    /// bf16.
    #[test]
    #[serial]
    fn test_layer_widens_a_half_input() {
        let device = cpu_device();
        let config = LayerNormConfig::new(4);
        let ours = BunsenNormalizationConfig::from(config.clone()).init(&device);
        let burns = config.init(&device);
        let x = input(&device);
        let half = ours.forward(x.clone().cast(DType::BF16));
        TensorMatcher::close_to(&burns.forward(x), Tolerance::absolute(2e-2))
            .dtype(DType::BF16)
            .assert(&half);
    }

    /// A config's serde form is burn's `NormalizationConfig`'s, so saved
    /// configs read either way.
    #[test]
    fn test_serde_form_is_burns() {
        for (ours, burns) in [
            (
                BunsenNormalizationConfig::Identity,
                NormalizationConfig::Identity,
            ),
            (
                RmsNormConfig::new(16).with_epsilon(1e-6).into(),
                RmsNormConfig::new(16).with_epsilon(1e-6).into(),
            ),
            (
                LayerNormConfig::new(8).into(),
                LayerNormConfig::new(8).into(),
            ),
            (
                BatchNormConfig::new(3).into(),
                BatchNormConfig::new(3).into(),
            ),
            (
                GroupNormConfig::new(32, 64).into(),
                GroupNormConfig::new(32, 64).into(),
            ),
        ] {
            let ours = serde_json::to_value(&ours).unwrap();
            assert_eq!(ours, serde_json::to_value(&burns).unwrap());
            let _: BunsenNormalizationConfig = serde_json::from_value(ours).unwrap();
        }
    }

    /// A group norm is burn's: its meta, and its forward.
    #[test]
    #[serial]
    fn test_group_is_burns() {
        let device = cpu_device();
        let config = GroupNormConfig::new(2, 0);
        let ours = BunsenNormalizationConfig::from(config.clone())
            .with_num_features(4)
            .init(&device);
        assert_eq!(ours.num_features(), 4);
        assert_eq!(ours.epsilon(), Some(1e-5));
        assert_eq!(ours.param_dtype(), Some(FloatDType::F32));
        let burns = GroupNormConfig::new(2, 4).init(&device);
        let x: Tensor<3> = input(&device).reshape([1, 4, 2]);
        ours.forward(x.clone())
            .into_data()
            .assert_approx_eq::<f32>(&burns.forward(x).into_data(), Tolerance::absolute(1e-6));
    }

    /// Channels a group norm's groups don't split are an error from
    /// `try_init`, not a panic.
    #[test]
    #[serial]
    fn test_group_checks_its_groups() {
        let device = cpu_device();
        let config = GroupNormConfig::new(2, 0);
        let odd: BunsenResult<BunsenNormalization> = BunsenNormalizationConfig::from(config)
            .with_num_features(5)
            .try_init(&device);
        ErrorMatcher::constraint()
            .constraint_on("GroupNormConfig", "num_channels")
            .message_contains("5 is not a multiple of num_groups (2)")
            .assert_err(&odd);
    }

    /// A batch norm of an f16 input at f32 is the f32 batch norm of the same
    /// f16-rounded operands, rounded to f16 once, value for value, its
    /// parameters placed in f16 or in f32; an f32 input's is
    /// [`forward`](BunsenNormalization::forward)'s. Its
    /// statistics are random, so a misplaced one shows.
    #[test]
    #[serial]
    fn test_batch_norm_at_f32_rounds_once() {
        use burn::{
            module::Param,
            tensor::Distribution,
        };

        use crate::{
            burner::dtypes::{
                DTypeUsage,
                dtype_usage,
            },
            support::testing::{
                performance_device,
                seeded_tensor,
            },
        };
        let device = performance_device();
        if !dtype_usage(&device, DType::F16).contains(DTypeUsage::Arithmetic) {
            return;
        }
        // Two norms, never one cloned and mapped: a clone shares its running
        // statistics, which a mapper rewrites in place.
        let norm = |dtype: DType| {
            // Each value made in f32, then rounded to f16, then cast.
            let param = |seed: u64, make: fn(Tensor<1>) -> Tensor<1>| {
                make(seeded_tensor::<1>(
                    seed,
                    [16],
                    Distribution::Default,
                    &device,
                ))
                .cast(DType::F16)
                .cast(dtype)
            };
            let mut norm = BatchNormConfig::new(16).with_epsilon(1e-3).init(&device);
            norm.gamma = Param::from_tensor(param(1, |t| t + 0.5));
            norm.beta = Param::from_tensor(param(2, |t| t));
            norm.running_mean = burn::module::RunningState::new(param(3, |t| t));
            norm.running_var = burn::module::RunningState::new(param(4, |t| t.abs() + 0.1));
            BunsenNormalization::Batch(norm)
        };
        let (wide, half) = (norm(DType::F32), norm(DType::F16));
        let x = seeded_tensor::<4>(5, [2, 16, 6, 5], Distribution::Default, &device)
            .cast(DType::F16)
            .cast(DType::F32);

        let expected = wide.forward(x.clone()).cast(DType::F16);
        let got = half.forward_at(x.clone().cast(DType::F16), DType::F32);
        assert_eq!(got.dtype(), DType::F16);
        assert_eq!(got.into_data(), expected.clone().into_data());
        // Placed in f32, the same norm computes as it is, rounding once.
        assert_eq!(
            wide.forward_at(x.clone().cast(DType::F16), DType::F32)
                .into_data(),
            expected.clone().into_data()
        );
        assert_eq!(
            wide.forward_at(x.clone(), DType::F32).into_data(),
            wide.forward(x).into_data()
        );
    }
}
