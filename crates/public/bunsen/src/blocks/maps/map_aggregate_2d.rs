//! `MapAggregate2d`: an aggregation over a chain of steps.

use alloc::{
    string::ToString,
    vec,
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
        conv::{
            ConvBlock2d,
            ConvBlock2dConfig,
            ConvBlock2dMeta,
        },
        images::attention::FrameSelfAttention,
        maps::{
            FrameAttentionRun,
            MapSeq2d,
            MapSeq2dConfig,
            MapSeq2dMeta,
        },
    },
    burner::module::ModuleInit,
    errors::{
        BunsenResult,
        ConstraintError,
        ResultContext,
        Rule,
    },
    ops::drop::DropBlockOptions,
};

/// [`MapAggregate2d`] Meta: an aggregation's channels and geometry, read
/// from its entry's geometry conv and its fuse.
///
/// Implemented by [`MapAggregate2dConfig`] and [`MapAggregate2d`].
pub trait MapAggregate2dMeta {
    /// The entry's conv that sets its geometry: its one conv, or the chain's
    /// projection.
    fn entry_conv(&self) -> &dyn ConvBlock2dMeta;

    /// The conv block over the concatenation.
    fn fuse_conv(&self) -> &dyn ConvBlock2dMeta;

    /// The input channels: the entry's.
    fn in_channels(&self) -> usize {
        self.entry_conv().in_channels()
    }

    /// The output channels: the fuse's.
    fn out_channels(&self) -> usize {
        self.fuse_conv().out_channels()
    }

    /// The stride: the entry's, then the fuse's (the chain keeps the size).
    fn stride(&self) -> [usize; 2] {
        let [a, b] = self.entry_conv().stride();
        let [c, d] = self.fuse_conv().stride();
        [a * c, b * d]
    }

    /// Predicts the output resolution for an input resolution.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) if the input has
    /// no legal output.
    fn try_output_resolution(
        &self,
        input_resolution: [usize; 2],
    ) -> BunsenResult<[usize; 2]> {
        let split = self.entry_conv().try_output_resolution(input_resolution)?;
        self.fuse_conv().try_output_resolution(split)
    }
}

/// How a [`MapAggregate2d`]'s entry splits its input into a bypass and the
/// chain's input.
#[derive(Config, Debug)]
// One per aggregation: the projections' size costs nothing worth a box.
#[allow(clippy::large_enum_variant)]
pub enum MapAggregateEntryConfig {
    /// One conv block; the first half of its output channels is the bypass,
    /// the second half the chain's input.
    Halves(ConvBlock2dConfig),

    /// Two conv blocks of the input: the chain's input and the bypass.
    Projections(MapAggregateProjectionsConfig),

    /// One conv block, all of it the chain's input; no bypass.
    Whole(ConvBlock2dConfig),
}

/// [`MapAggregateProjections`] Config: the two projections of a
/// [`MapAggregateEntryConfig::Projections`] entry.
#[derive(Config, Debug)]
pub struct MapAggregateProjectionsConfig {
    /// The projection to the chain's input.
    pub chain: ConvBlock2dConfig,

    /// The projection to the bypass.
    pub bypass: ConvBlock2dConfig,
}

/// Which of the chain's maps a [`MapAggregate2d`] keeps for its
/// concatenation.
#[derive(Config, Debug, Copy, PartialEq, Eq)]
pub enum MapAggregateKeep {
    /// The chain's input, then every step's output, in order.
    All,

    /// The last step's output.
    Last,
}

/// Where a [`MapAggregate2d`]'s bypass goes in its concatenation.
#[derive(Config, Debug, Copy, PartialEq, Eq)]
pub enum MapAggregateOrder {
    /// The bypass, then the kept chain maps.
    BypassFirst,

    /// The kept chain maps, then the bypass.
    ChainFirst,
}

/// [`MapAggregate2d`] Config: `fuse(cat(bypass, kept(chain(c))))`, where the
/// entry splits the input `x` into the bypass and the chain's input `c`.
///
/// Implements [`MapAggregate2dMeta`].
#[derive(Config, Debug)]
pub struct MapAggregate2dConfig {
    /// The entry: the split into the bypass and the chain's input.
    pub entry: MapAggregateEntryConfig,

    /// The chain: steps that keep the chain's input's size.
    pub chain: MapSeq2dConfig,

    /// Which chain maps are kept.
    #[config(default = "MapAggregateKeep::All")]
    pub keep: MapAggregateKeep,

    /// Where the bypass goes in the concatenation.
    #[config(default = "MapAggregateOrder::BypassFirst")]
    pub order: MapAggregateOrder,

    /// The conv block over the concatenation.
    pub fuse: ConvBlock2dConfig,
}

impl MapAggregateEntryConfig {
    /// The input channels.
    pub fn in_channels(&self) -> usize {
        match self {
            Self::Halves(c) | Self::Whole(c) => c.in_channels(),
            Self::Projections(p) => p.chain.in_channels(),
        }
    }

    /// The bypass's channels and the chain input's.
    pub fn split_channels(&self) -> [usize; 2] {
        match self {
            Self::Halves(c) => [c.out_channels() / 2; 2],
            Self::Projections(p) => [p.bypass.out_channels(), p.chain.out_channels()],
            Self::Whole(c) => [0, c.out_channels()],
        }
    }

    /// The conv block that sets the geometry: the one conv, or the chain's
    /// projection.
    fn geometry(&self) -> &ConvBlock2dConfig {
        match self {
            Self::Halves(c) | Self::Whole(c) => c,
            Self::Projections(p) => &p.chain,
        }
    }
}

impl MapAggregate2dMeta for MapAggregate2dConfig {
    fn entry_conv(&self) -> &dyn ConvBlock2dMeta {
        self.entry.geometry()
    }

    fn fuse_conv(&self) -> &dyn ConvBlock2dMeta {
        &self.fuse
    }
}

impl MapAggregate2dConfig {
    /// The channels of the concatenation: the bypass's and the kept chain
    /// maps'.
    pub fn concat_channels(&self) -> usize {
        let [bypass, chain_in] = self.entry.split_channels();
        let kept = match self.keep {
            MapAggregateKeep::All => {
                let mut running = chain_in;
                let mut total = chain_in;
                for step in self.chain.step_metas() {
                    running = step.out_channels_for(running);
                    total += running;
                }
                total
            }
            MapAggregateKeep::Last => self.chain.out_channels_for(chain_in),
        };
        bypass + kept
    }

    /// Checks the aggregation's shape: an even split for halves; two
    /// projections of one input and geometry; a valid chain that takes the
    /// chain input's channels and keeps its size; and a fuse that takes the
    /// concatenation's channels.
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause, naming the field.
    pub fn try_validate(&self) -> BunsenResult<()> {
        const OWNER: &str = "MapAggregate2dConfig";
        match &self.entry {
            MapAggregateEntryConfig::Halves(c) if c.out_channels() % 2 != 0 => {
                return Err(ConstraintError::custom(
                    OWNER,
                    "entry",
                    "halves of an odd number of channels",
                )
                .into());
            }
            MapAggregateEntryConfig::Projections(p)
                if p.chain.in_channels() != p.bypass.in_channels()
                    || p.chain.stride() != p.bypass.stride()
                    || p.chain.kernel_size() != p.bypass.kernel_size()
                    || p.chain.padding() != p.bypass.padding() =>
            {
                return Err(ConstraintError::custom(
                    OWNER,
                    "entry",
                    "projections of different inputs or geometries",
                )
                .into());
            }
            _ => {}
        }
        let [_, chain_in] = self.entry.split_channels();
        self.chain
            .try_resident_at(OWNER, "chain".into(), chain_in)?;
        let concat = self.concat_channels();
        if self.fuse.in_channels() != concat {
            return Err(ConstraintError::new(
                OWNER,
                "fuse",
                Rule::Relation {
                    lhs: (
                        "the fuse's in_channels".into(),
                        self.fuse.in_channels().to_string(),
                    ),
                    op: "==",
                    rhs: ("the concatenation's channels".into(), concat.to_string()),
                },
            )
            .into());
        }
        Ok(())
    }
}

impl ModuleInit<MapAggregate2d> for MapAggregate2dConfig {
    /// Builds the entry, the chain and the fuse.
    ///
    /// # Errors
    ///
    /// As [`try_validate`](MapAggregate2dConfig::try_validate), and as the
    /// parts' `try_init`.
    fn try_init(
        &self,
        device: &Device,
    ) -> BunsenResult<MapAggregate2d> {
        self.try_validate()?;
        let entry = match &self.entry {
            MapAggregateEntryConfig::Halves(c) => MapAggregateEntry::Halves(c.try_init(device)?),
            MapAggregateEntryConfig::Projections(p) => {
                MapAggregateEntry::Projections(MapAggregateProjections {
                    chain: p.chain.try_init(device)?,
                    bypass: p.bypass.try_init(device)?,
                })
            }
            MapAggregateEntryConfig::Whole(c) => MapAggregateEntry::Whole(c.try_init(device)?),
        };
        Ok(MapAggregate2d {
            entry,
            chain: self.chain.try_init(device).context("chain")?,
            keep: self.keep,
            order: self.order,
            fuse: self.fuse.try_init(device)?,
        })
    }
}

/// A [`MapAggregate2d`]'s entry: the split of its input into a bypass and
/// the chain's input.
#[derive(Module, Debug)]
// One per aggregation: the projections' size costs nothing worth a box.
#[allow(clippy::large_enum_variant)]
pub enum MapAggregateEntry {
    /// One conv block, its output's channel halves the bypass and the chain's
    /// input.
    Halves(ConvBlock2d),

    /// Two conv blocks: the chain's input and the bypass.
    Projections(MapAggregateProjections),

    /// One conv block, all of it the chain's input.
    Whole(ConvBlock2d),
}

/// The two projections of a [`MapAggregateEntry::Projections`] entry.
#[derive(Module, Debug)]
pub struct MapAggregateProjections {
    /// The projection to the chain's input.
    pub chain: ConvBlock2d,

    /// The projection to the bypass.
    pub bypass: ConvBlock2d,
}

impl MapAggregateEntry {
    /// The input channels.
    pub fn in_channels(&self) -> usize {
        match self {
            Self::Halves(c) | Self::Whole(c) => c.in_channels(),
            Self::Projections(p) => p.chain.in_channels(),
        }
    }

    /// The conv block that sets the geometry.
    fn geometry(&self) -> &ConvBlock2d {
        match self {
            Self::Halves(c) | Self::Whole(c) => c,
            Self::Projections(p) => &p.chain,
        }
    }

    /// The bypass, when there is one, and the chain's input.
    ///
    /// # Arguments
    ///
    /// - `input`: `[batch, in_channels, height, width]`.
    pub fn forward(
        &self,
        input: Tensor<4>,
    ) -> (Option<Tensor<4>>, Tensor<4>) {
        match self {
            Self::Halves(c) => {
                let mut halves = c.forward(input).chunk(2, 1);
                let chain = halves.pop().expect("two halves");
                (halves.pop(), chain)
            }
            Self::Projections(p) => (
                Some(p.bypass.forward(input.clone())),
                p.chain.forward(input),
            ),
            Self::Whole(c) => (None, c.forward(input)),
        }
    }
}

/// An aggregation over a chain of steps: the entry splits the input into a
/// bypass and the chain's input; the chain runs; the bypass and the chain
/// maps it keeps (all of them, from its input on, or the last) are
/// concatenated in the stated order; and a conv block fuses them.
///
/// Built by [`MapAggregate2dConfig`].
/// Implements [`MapAggregate2dMeta`].
///
/// ## Discussion
///
/// - A cross-stage block of residual units is halves, a chain of residual
///   steps, keep all, bypass first.
/// - A cross-stage block that projects twice and keeps the chain's last map is
///   projections, keep last, chain first.
/// - A serial pooling pyramid is a whole entry and a chain of stride-1 max
///   pools, keep all.
///
/// ## Architecture
#[doc = architecture_doc!("map_algebra/summary")]
///
/// See [The Map Algebra][mp:map_algebra] for the rest: cross-stage
/// aggregation (CSPNet's split and merge, the entries, what is kept and in
/// which order, and the YOLO line's blocks as aggregations), with the steps,
/// sequences, residuals and drops around it.
///
/// [mp:map_algebra]: https://zspacelabs.ai/bunsen/book/modelopedia/d-maps.html
#[derive(Module, Debug)]
pub struct MapAggregate2d {
    /// The entry.
    pub entry: MapAggregateEntry,

    /// The chain.
    pub chain: MapSeq2d,

    /// Which chain maps are kept.
    #[module(skip)]
    pub keep: MapAggregateKeep,

    /// Where the bypass goes in the concatenation.
    #[module(skip)]
    pub order: MapAggregateOrder,

    /// The conv block over the concatenation.
    pub fuse: ConvBlock2d,
}

impl MapAggregate2dMeta for MapAggregate2d {
    fn entry_conv(&self) -> &dyn ConvBlock2dMeta {
        self.entry.geometry()
    }

    fn fuse_conv(&self) -> &dyn ConvBlock2dMeta {
        &self.fuse
    }
}

impl MapAggregate2d {
    /// Applies the aggregation.
    ///
    /// # Arguments
    ///
    /// - `input`: `[batch, in_channels, height, width]`.
    ///
    /// # Returns
    ///
    /// `[batch, out_channels, out_height, out_width]`.
    pub fn forward(
        &self,
        input: Tensor<4>,
    ) -> Tensor<4> {
        self.forward_with_frame_attention(input, &mut FrameSelfAttention::forward)
    }

    /// Applies the aggregation, each frame attention in its chain run by
    /// `attend` ([`MapSeq2d::forward_with_frame_attention`]).
    ///
    /// # Arguments
    ///
    /// - `input`: `[batch, in_channels, height, width]`.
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
        let (bypass, chain_in) = self.entry.forward(input);
        let kept = match self.keep {
            MapAggregateKeep::All => {
                let mut kept = vec![chain_in.clone()];
                kept.extend(
                    self.chain
                        .forward_taps_with_frame_attention(chain_in, attend),
                );
                kept
            }
            MapAggregateKeep::Last => {
                vec![self.chain.forward_with_frame_attention(chain_in, attend)]
            }
        };
        let parts: Vec<Tensor<4>> = match self.order {
            MapAggregateOrder::BypassFirst => bypass.into_iter().chain(kept).collect(),
            MapAggregateOrder::ChainFirst => kept.into_iter().chain(bypass).collect(),
        };
        self.fuse.forward(Tensor::cat(parts, 1))
    }

    /// The aggregation with its chain's drops set to `options`
    /// ([`MapSeq2d::with_drop_block`]).
    pub fn with_drop_block(
        self,
        options: &DropBlockOptions,
    ) -> Self {
        Self {
            chain: self.chain.with_drop_block(options),
            ..self
        }
    }
}

#[cfg(test)]
mod tests {
    use burn::{
        nn::{
            BatchNormConfig,
            PaddingConfig2d,
            conv::Conv2dConfig,
            pool::MaxPool2dConfig,
        },
        tensor::Distribution,
    };
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::{
            activation::BunsenActivationConfig,
            maps::{
                MapResidual2dConfig,
                MapStep2dConfig,
            },
        },
        errors::testing::ErrorMatcher,
        support::testing::{
            ROUNDING,
            assert_meta,
            assert_tensors_close,
            cpu_device,
            expect_variant,
            seeded_tensor,
        },
    };

    /// A `k x k` conv block at stride 1, padded `k / 2`, with a batch norm
    /// and a `SiLU`.
    fn conv(
        channels: [usize; 2],
        kernel: usize,
    ) -> ConvBlock2dConfig {
        let pad = kernel / 2;
        ConvBlock2dConfig::new(
            Conv2dConfig::new(channels, [kernel, kernel])
                .with_padding(PaddingConfig2d::Explicit(pad, pad, pad, pad))
                .with_bias(false),
        )
        .with_norm(Some(BatchNormConfig::new(0).into()))
        .with_act(Some(BunsenActivationConfig::Silu))
        .match_norm_features()
    }

    /// A residual pair of `3x3` conv blocks on `channels`, through `mid`.
    fn pair(
        channels: usize,
        mid: usize,
    ) -> MapStep2dConfig {
        MapStep2dConfig::Residual(MapResidual2dConfig::new(MapSeq2dConfig::convs(vec![
            conv([channels, mid], 3),
            conv([mid, channels], 3),
        ])))
    }

    fn input(channels: usize) -> Tensor<4> {
        seeded_tensor::<4>(
            23,
            [2, channels, 6, 7],
            Distribution::Default,
            &cpu_device(),
        )
    }

    /// Halves, keep all, bypass first: `fuse(cat(a, b, u1(b), u2(u1(b))))`
    /// for `[a, b]` the entry's halves; the config and the module answer the
    /// meta alike.
    #[test]
    #[serial]
    fn test_halves_keep_all() {
        let config = MapAggregate2dConfig::new(
            MapAggregateEntryConfig::Halves(conv([6, 8], 1)),
            MapSeq2dConfig::new(vec![pair(4, 4), pair(4, 4)]),
            conv([16, 5], 1),
        );
        assert_eq!(config.concat_channels(), 16);
        let agg: MapAggregate2d = config.init(&cpu_device());
        let x = input(6);

        expect_variant!(let MapAggregateEntry::Halves(entry) = &agg.entry);
        let y = entry.forward(x.clone());
        let a = y.clone().narrow(1, 0, 4);
        let b = y.narrow(1, 4, 4);
        let u1 = agg.chain.steps[0].forward(b.clone());
        let u2 = agg.chain.steps[1].forward(u1.clone());
        let expected = agg.fuse.forward(Tensor::cat(vec![a, b, u1, u2], 1));

        assert_tensors_close(&agg.forward(x), &expected, ROUNDING);
        assert_meta!([config, agg] => { in_channels: 6, out_channels: 5, stride: [1, 1] });
    }

    /// Projections, keep last, chain first: `fuse(cat(chain(p(x)), q(x)))`.
    #[test]
    #[serial]
    fn test_projections_keep_last_chain_first() {
        let config = MapAggregate2dConfig::new(
            MapAggregateEntryConfig::Projections(MapAggregateProjectionsConfig::new(
                conv([6, 3], 1),
                conv([6, 3], 1),
            )),
            MapSeq2dConfig::new(vec![pair(3, 3), pair(3, 3)]),
            conv([6, 6], 1),
        )
        .with_keep(MapAggregateKeep::Last)
        .with_order(MapAggregateOrder::ChainFirst);
        assert_eq!(config.concat_channels(), 6);
        let agg: MapAggregate2d = config.init(&cpu_device());
        let x = input(6);

        expect_variant!(let MapAggregateEntry::Projections(p) = &agg.entry);
        let chain = agg.chain.forward(p.chain.forward(x.clone()));
        let bypass = p.bypass.forward(x.clone());
        let expected = agg.fuse.forward(Tensor::cat(vec![chain, bypass], 1));

        assert_tensors_close(&agg.forward(x), &expected, ROUNDING);
    }

    /// A whole entry, a chain of stride-1 max pools, keep all (a serial
    /// pooling pyramid): `fuse(cat(c, p(c), p(p(c)), p(p(p(c)))))`.
    #[test]
    #[serial]
    fn test_whole_pooling_chain() {
        let pool = || {
            MapStep2dConfig::MaxPool(
                MaxPool2dConfig::new([5, 5])
                    .with_strides([1, 1])
                    .with_padding(PaddingConfig2d::Explicit(2, 2, 2, 2)),
            )
        };
        let config = MapAggregate2dConfig::new(
            MapAggregateEntryConfig::Whole(conv([6, 3], 1)),
            MapSeq2dConfig::new(vec![pool(), pool(), pool()]),
            conv([12, 6], 1),
        );
        assert_eq!(config.concat_channels(), 12);
        let agg: MapAggregate2d = config.init(&cpu_device());
        let x = input(6);

        expect_variant!(let MapAggregateEntry::Whole(entry) = &agg.entry);
        let c = entry.forward(x.clone());
        let mut parts = vec![c.clone()];
        parts.extend(agg.chain.forward_taps(c));
        let expected = agg.fuse.forward(Tensor::cat(parts, 1));

        assert_tensors_close(&agg.forward(x.clone()), &expected, ROUNDING);
        assert_eq!(
            agg.try_output_resolution([6, 7]).unwrap(),
            [6, 7],
            "the chain keeps the size"
        );
    }

    /// An odd split, mismatched projections, a chain on the wrong channels,
    /// a striding chain and a fuse on the wrong channels are `Constraint`.
    #[test]
    fn test_illegal_shapes() {
        let chain = || MapSeq2dConfig::new(vec![pair(4, 4)]);
        let halves = |out: usize| MapAggregateEntryConfig::Halves(conv([6, out], 1));

        ErrorMatcher::constraint()
            .constraint_on("MapAggregate2dConfig", "entry")
            .assert_err(
                &MapAggregate2dConfig::new(halves(7), chain(), conv([11, 5], 1)).try_validate(),
            );
        ErrorMatcher::constraint()
            .constraint_on("MapAggregate2dConfig", "entry")
            .assert_err(
                &MapAggregate2dConfig::new(
                    MapAggregateEntryConfig::Projections(MapAggregateProjectionsConfig::new(
                        conv([6, 4], 1),
                        conv([6, 4], 3),
                    )),
                    chain(),
                    conv([12, 5], 1),
                )
                .try_validate(),
            );
        ErrorMatcher::constraint()
            .constraint_on("MapAggregate2dConfig", "chain")
            .assert_err(
                &MapAggregate2dConfig::new(halves(6), chain(), conv([9, 5], 1)).try_validate(),
            );
        let strided = MapSeq2dConfig::new(vec![MapStep2dConfig::MaxPool(
            MaxPool2dConfig::new([2, 2]).with_strides([2, 2]),
        )]);
        ErrorMatcher::constraint()
            .constraint_on("MapAggregate2dConfig", "chain")
            .assert_err(
                &MapAggregate2dConfig::new(halves(8), strided, conv([12, 5], 1)).try_validate(),
            );
        let err = MapAggregate2dConfig::new(halves(8), chain(), conv([10, 5], 1))
            .try_validate()
            .unwrap_err();
        ErrorMatcher::constraint()
            .constraint_on("MapAggregate2dConfig", "fuse")
            .assert(&err);
        assert!(err.to_string().contains("12"), "{err}");
    }
}

/// The aggregation held to the reference's pooling aggregation, on the seeded
/// toy `validation/tools/agpl/gen_yolo_det_toy_fixtures.py` writes.
#[cfg(all(test, feature = "store"))]
mod reference_tests {
    use alloc::vec;

    use burn::nn::{
        BatchNormConfig,
        PaddingConfig2d,
        conv::Conv2dConfig,
        pool::MaxPool2dConfig,
    };
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::{
            activation::BunsenActivationConfig,
            maps::MapStep2dConfig,
        },
        burner::module::Rekey,
        support::testing::{
            ToyFixture,
            assert_io_close,
            guarded_performance_device,
            testdata,
        },
    };

    /// A `1x1` conv block, batch norm at the `YOLOv8` detection checkpoints'
    /// epsilon (`1e-3`), `SiLU`.
    fn conv(channels: [usize; 2]) -> ConvBlock2dConfig {
        ConvBlock2dConfig::new(Conv2dConfig::new(channels, [1, 1]).with_bias(false))
            .with_norm(Some(BatchNormConfig::new(0).with_epsilon(1e-3).into()))
            .with_act(Some(BunsenActivationConfig::Silu))
            .match_norm_features()
    }

    /// `YOLOv8`'s pooling aggregation, 32 channels to 24: a whole entry to 16,
    /// three chained `5x5` stride-1 max pools padded 2, keep all, a fuse
    /// from 64. The reference's names: `cv1` the entry, `cv2` the fuse.
    #[test]
    #[serial]
    fn test_pooling_aggregation_is_the_references() {
        let (device, _memory) = guarded_performance_device();
        let mut fixture = ToyFixture::load(
            testdata!("yolo/toy_v8_pooling_aggregation.safetensors"),
            &device,
        );
        let pool = || {
            MapStep2dConfig::MaxPool(
                MaxPool2dConfig::new([5, 5])
                    .with_strides([1, 1])
                    .with_padding(PaddingConfig2d::Explicit(2, 2, 2, 2)),
            )
        };
        let mut agg: MapAggregate2d = MapAggregate2dConfig::new(
            MapAggregateEntryConfig::Whole(conv([32, 16])),
            MapSeq2dConfig::new(vec![pool(), pool(), pool()]),
            conv([64, 24]),
        )
        .init(&device);
        let loaded = Rekey::keep_rest()
            .rename("cv1.conv.", "entry.conv.")
            .rename("cv1.bn.", "entry.norm.")
            .rename("cv2.conv.", "fuse.conv.")
            .rename("cv2.bn.", "fuse.norm.")
            .apply_as(&mut agg, fixture.take_weights(), None)
            .expect("load the reference's weights");
        assert!(loaded.unused.is_empty(), "unused: {:?}", loaded.unused);
        let y = agg.forward(fixture.io("x"));
        assert_io_close("pooling aggregation", y, fixture.io::<4>("y"));
    }
}
