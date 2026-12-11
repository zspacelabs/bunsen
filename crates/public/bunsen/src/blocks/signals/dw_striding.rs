//! [`DwStridingSubsampling`]: depthwise-striding subsampling.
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
    nn::{
        Linear,
        LinearConfig,
        PaddingConfig2d,
        conv::Conv2dConfig,
    },
    tensor::Device,
};

use crate::{
    blocks::conv::{
        ConvBlock2d,
        ConvBlock2dConfig,
    },
    burner::module::{
        ModuleInit,
        Rekey,
        TensorLoadTransform,
    },
    errors::{
        BunsenResult,
        ConstraintError,
        Rule,
    },
    ops::transformers::attention::length_mask,
};

/// How [`DwStridingSubsampling`] flattens its last convolution's output,
/// `[channels, n_freq]` per frame, into the vector its projection reads.
///
/// A layout choice with a loading consequence: the projection's weight
/// columns follow the flatten, so a checkpoint flattened the other way loads
/// through a key map that permutes them
/// ([`DwStridingSubsamplingMeta::reflatten_from`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum DwStridingFlattenOrder {
    /// Channels outer, frequencies inner.
    #[default]
    ChannelsFreqs,

    /// Frequencies outer, channels inner.
    FreqsChannels,
}

/// Common meta for [`DwStridingSubsampling`] and
/// [`DwStridingSubsamplingConfig`], and the key-map helpers that follow from
/// it.
///
/// ## Discussion
///
/// [`sequential_rekey`](Self::sequential_rekey) reads the keys a `PyTorch`
/// `nn.Sequential` of the layers gives them, and
/// [`reflatten_from`](Self::reflatten_from)'s `[out, in]` weight is
/// `PyTorch`'s layout.
pub trait DwStridingSubsamplingMeta {
    /// The mel channels it reads.
    fn n_mels(&self) -> usize;

    /// The convolution channel count.
    fn channels(&self) -> usize;

    /// The output width.
    fn d_model(&self) -> usize;

    /// The number of strided stages.
    fn n_stages(&self) -> usize;

    /// The time (and frequency) reduction: `2^n_stages`.
    fn factor(&self) -> usize {
        1 << self.n_stages()
    }

    /// The output length for an input of `len` frames.
    ///
    /// Each stage is a kernel-3, stride-2 convolution padded by one on each
    /// side, so it maps `len` to `(len - 1) / 2 + 1`.
    fn output_len(
        &self,
        len: usize,
    ) -> usize {
        (0..self.n_stages()).fold(len, |len, _| if len == 0 { 0 } else { (len - 1) / 2 + 1 })
    }

    /// The frequency bins left after subsampling.
    fn n_freq_out(&self) -> usize;

    /// How the last convolution's output is flattened for the projection.
    fn flatten(&self) -> DwStridingFlattenOrder;

    /// A flat list of its layers' tensors, `{prefix}{k}.*` with `k` a layer's
    /// index in the list, onto its module paths, relative to it: `0` the stem's
    /// convolution, then each stage's depthwise and pointwise convolutions, the
    /// activations between them counted. An activation's index, or one past the
    /// stages, is dropped; anything else is kept as it is.
    fn sequential_rekey(
        &self,
        prefix: &'static str,
    ) -> Rekey {
        let n_stages = self.n_stages();
        Rekey::keep_rest().custom(move |name| {
            let (k, param) = name.strip_prefix(prefix)?.split_once('.')?;
            let module = k
                .parse()
                .ok()
                .and_then(|k| DwStridingSubsampling::module_path(k, n_stages));
            Some(module.map(|module| format!("{module}.{param}")))
        })
    }

    /// `rekey`, and, when `from`, the order a checkpoint flattens in, is not
    /// this one's, the projection's weight (`linear.weight`) permuted to
    /// match: in the checkpoint's `[out, in]` layout, `[d_model, a * b]` to
    /// `[d_model, b * a]`.
    fn reflatten_from(
        &self,
        from: DwStridingFlattenOrder,
        rekey: Rekey,
    ) -> Rekey {
        if from == self.flatten() {
            return rekey;
        }
        let (c, f) = (self.channels(), self.n_freq_out());
        let (a, b) = match from {
            DwStridingFlattenOrder::ChannelsFreqs => (c, f),
            DwStridingFlattenOrder::FreqsChannels => (f, c),
        };
        rekey.transform("linear.weight", TensorLoadTransform::regroup_columns(a, b))
    }
}

/// Config for [`DwStridingSubsampling`].
///
/// Implements [`DwStridingSubsamplingMeta`].
#[derive(Config, Debug)]
pub struct DwStridingSubsamplingConfig {
    /// The feature (mel) count of the input.
    pub n_mels: usize,

    /// The convolution channel count.
    pub channels: usize,

    /// The output width.
    pub d_model: usize,

    /// The number of strided stages: 3 for 8x subsampling.
    #[config(default = 3)]
    pub n_stages: usize,

    /// How the last convolution's output is flattened for the projection.
    #[config(default = "DwStridingFlattenOrder::ChannelsFreqs")]
    pub flatten: DwStridingFlattenOrder,
}

impl DwStridingSubsamplingMeta for DwStridingSubsamplingConfig {
    fn n_mels(&self) -> usize {
        self.n_mels
    }

    fn channels(&self) -> usize {
        self.channels
    }

    fn d_model(&self) -> usize {
        self.d_model
    }

    fn n_stages(&self) -> usize {
        self.n_stages
    }

    fn n_freq_out(&self) -> usize {
        self.output_len(self.n_mels)
    }

    fn flatten(&self) -> DwStridingFlattenOrder {
        self.flatten
    }
}

impl ModuleInit<DwStridingSubsampling> for DwStridingSubsamplingConfig {
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<DwStridingSubsampling> {
        if self.n_stages == 0 {
            return Err(ConstraintError::new(
                "DwStridingSubsamplingConfig",
                "n_stages",
                Rule::ZeroOrEmpty,
            )
            .into());
        }
        let c = self.channels;
        let strided = |c_in: usize, groups: usize| {
            Conv2dConfig::new([c_in, c], [3, 3])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .with_groups(groups)
        };
        let stem = ConvBlock2dConfig::new(strided(1, 1)).try_init(device)?;
        let mut stages = Vec::with_capacity(self.n_stages - 1);
        for _ in 1..self.n_stages {
            stages.push(DwStridingStage {
                depthwise: ConvBlock2dConfig::new(strided(c, c))
                    .with_act(None)
                    .try_init(device)?,
                pointwise: ConvBlock2dConfig::new(Conv2dConfig::new([c, c], [1, 1]))
                    .try_init(device)?,
            });
        }
        Ok(DwStridingSubsampling {
            stem,
            stages,
            linear: LinearConfig::new(c * self.n_freq_out(), self.d_model).init(device),
            n_mels: self.n_mels,
            flatten: self.flatten,
        })
    }
}

/// One later stage of [`DwStridingSubsampling`]: a strided depthwise
/// convolution, then a pointwise convolution and `ReLU`.
#[derive(Module, Debug)]
pub struct DwStridingStage {
    /// Kernel 3, stride 2, one group per channel; no activation.
    pub depthwise: ConvBlock2d,

    /// Kernel 1, then `ReLU`.
    pub pointwise: ConvBlock2d,
}

/// Depthwise-striding subsampling: `n_stages`
/// stride-2 convolutions over time and frequency, then a projection of the
/// flattened channels and remaining frequencies to `d_model`.
///
/// The first stage is a full 3x3 convolution from one channel and `ReLU`; each
/// later one is a [`DwStridingStage`].
///
/// Padding frames are zeroed after every convolution, so a batch of
/// different-length inputs computes what each would alone.
///
/// Built by [`DwStridingSubsamplingConfig`].
/// Implements [`DwStridingSubsamplingMeta`].
///
/// ## Discussion
///
/// This is the `FastConformer`'s subsampling: Rybakov et al. (2023), "Fast
/// Conformer"; `NeMo` names it `dw_striding`.
#[derive(Module, Debug)]
pub struct DwStridingSubsampling {
    /// The first stage: kernel 3, stride 2, `1 -> channels`, then `ReLU`.
    pub stem: ConvBlock2d,

    /// The later stages.
    pub stages: Vec<DwStridingStage>,

    /// `channels * n_freq_out -> d_model`.
    pub linear: Linear,

    /// The mel channels it reads: what `n_freq_out` rounds up from.
    #[module(skip)]
    pub n_mels: usize,

    /// How the last convolution's output is flattened for the projection.
    #[module(skip)]
    pub flatten: DwStridingFlattenOrder,
}

impl DwStridingSubsamplingMeta for DwStridingSubsampling {
    fn n_mels(&self) -> usize {
        self.n_mels
    }

    fn channels(&self) -> usize {
        self.stem.conv.weight.dims()[0]
    }

    fn d_model(&self) -> usize {
        self.linear.weight.dims()[1]
    }

    fn n_stages(&self) -> usize {
        self.stages.len() + 1
    }

    fn n_freq_out(&self) -> usize {
        self.linear.weight.dims()[0] / self.channels()
    }

    fn flatten(&self) -> DwStridingFlattenOrder {
        self.flatten
    }
}

impl DwStridingSubsampling {
    /// The stem or stage module a flat `ModuleList` index names, under
    /// [`DwStridingSubsampling`]'s layout: `0` is the stem's convolution; from
    /// `2`, each stage is a depthwise convolution, a pointwise convolution and
    /// an activation, in threes. `None` for an activation, or past the stages.
    fn module_path(
        k: usize,
        n_stages: usize,
    ) -> Option<String> {
        match k {
            0 => Some("stem.conv".to_string()),
            k if k >= 2 && (k - 2) / 3 + 1 < n_stages => match (k - 2) % 3 {
                0 => Some(format!("stages.{}.depthwise.conv", (k - 2) / 3)),
                1 => Some(format!("stages.{}.pointwise.conv", (k - 2) / 3)),
                _ => None,
            },
            _ => None,
        }
    }

    /// Subsamples features.
    ///
    /// # Arguments
    /// * `features` - `[batch, n_mels, time]`.
    /// * `lengths` - each item's valid frame count, `batch` of them; `None`
    ///   means every item fills `time`.
    ///
    /// # Returns
    /// `[batch, output_len(time), d_model]`, and each item's output length.
    pub fn forward(
        &self,
        features: Tensor<3>,
        lengths: Option<&[usize]>,
    ) -> (Tensor<3>, Vec<usize>) {
        let [batch, _, time] = features.dims();
        let device = features.device();
        let mut lengths: Vec<usize> = match lengths {
            Some(lengths) => {
                assert_eq!(lengths.len(), batch, "one length per batch item");
                lengths.to_vec()
            }
            None => vec![time; batch],
        };
        let step = |lengths: &mut Vec<usize>| {
            for len in lengths.iter_mut() {
                *len = if *len == 0 { 0 } else { (*len - 1) / 2 + 1 };
            }
        };
        let masked = |x: Tensor<4>, lengths: &[usize]| {
            let t = x.dims()[2];
            x * length_mask(lengths, t, &device)
                .float()
                .reshape([batch as i32, 1, t as i32, 1])
        };

        // [batch, 1, time, n_mels]: time and frequency as image axes.
        let mut x = features.swap_dims(1, 2).unsqueeze_dim::<4>(1);
        x = self.stem.forward(x);
        step(&mut lengths);
        x = masked(x, &lengths);
        for stage in &self.stages {
            x = stage.depthwise.forward(x);
            step(&mut lengths);
            x = masked(x, &lengths);
            x = masked(stage.pointwise.forward(x), &lengths);
        }

        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            ["batch", "channels", "time", "n_freq"],
            &x.dims(),
            &[
                ("batch", batch),
                ("channels", self.channels()),
                ("time", self.output_len(time)),
                ("n_freq", self.n_freq_out()),
            ],
        );
        let [_, c, t, f] = x.dims();
        let x = match self.flatten {
            DwStridingFlattenOrder::ChannelsFreqs => x.swap_dims(1, 2).reshape([batch, t, c * f]),
            DwStridingFlattenOrder::FreqsChannels => {
                x.permute([0, 2, 3, 1]).reshape([batch, t, f * c])
            }
        };
        let y = self.linear.forward(x);

        #[cfg(any(debug_assertions, test))]
        crate::contracts::assert_shape_contract_periodically!(
            ["batch", "time", "d_model"],
            &y.dims(),
            &[
                ("batch", batch),
                ("time", self.output_len(time)),
                ("d_model", self.d_model()),
            ],
        );

        (y, lengths)
    }
}

#[cfg(test)]
mod tests {
    use serial_test::serial;

    use super::*;
    use crate::support::testing::{
        assert_meta,
        cpu_device,
    };

    /// Three stride-2 stages subsample by 8 in time and frequency; the config
    /// and the module agree on the meta, and the forward's frames and lengths
    /// are `output_len`'s.
    #[test]
    #[serial]
    fn test_meta() {
        let config = DwStridingSubsamplingConfig::new(24, 4, 16);
        assert_eq!(config.factor(), 8);
        assert_eq!(config.n_freq_out(), 3);
        assert_eq!(config.output_len(53), 7);
        assert_eq!(config.output_len(37), 5);
        assert_eq!(config.output_len(8), 1);
        assert_eq!(config.output_len(0), 0);

        let module: DwStridingSubsampling = config.init(&cpu_device());
        assert_eq!(module.n_mels(), 24);
        assert_meta!([config, module] agree => n_mels, channels, d_model, n_stages, n_freq_out);

        let (y, lengths) =
            module.forward(Tensor::zeros([2, 24, 53], &cpu_device()), Some(&[53, 37]));
        assert_eq!(y.dims(), [2, 7, 16]);
        assert_eq!(lengths, [7, 5]);
    }
}
