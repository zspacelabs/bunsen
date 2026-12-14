//! The dense-prediction seam: named sets of maps from an image model.

use alloc::{
    format,
    string::String,
    vec::Vec,
};

use burn::Tensor;

use super::encoder::ImageEncoder;
use crate::{
    blocks::images::models::dense_prediction::{
        DensePredictionMeta,
        DensePredictionModel,
    },
    errors::{
        BunsenError,
        BunsenResult,
        WithOkOrPanic,
    },
};

/// One named output of a dense model: its raw maps, each at its stride (a
/// tower set's one per level; a prototype set's one at its own).
#[derive(Debug, Clone)]
pub struct DenseMapSet {
    /// What the set predicts (`"boxes"`, `"classes"`).
    pub name: String,

    /// Its raw maps, finest first, `[batch, channels, h_m, w_m]`.
    pub maps: Vec<Tensor<4>>,

    /// Each map's stride, `[height, width]`: the input's size over its own.
    pub strides: Vec<[usize; 2]>,
}

impl DenseMapSet {
    /// The set's one map: a set of one map (a prototype set's, a semantic
    /// segmenter's class logits, a depth map).
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Arguments
    /// - `what`: what the set is (`"depth"`), naming it in the error.
    ///
    /// # Errors
    /// [`InvalidResource`](crate::errors::BunsenErrorKind::InvalidResource)
    /// for a set of other than one map: the model is not what its card says.
    pub fn try_into_single(
        self,
        what: &str,
    ) -> BunsenResult<Tensor<4>> {
        let [map]: [Tensor<4>; 1] = self.maps.try_into().map_err(|maps: Vec<_>| {
            BunsenError::invalid_resource(format!("a {what} set of one map, not {}", maps.len()))
        })?;
        Ok(map)
    }
}

/// A dense model's outputs: named sets of raw maps, each with its maps'
/// strides, for a decoder to turn into predictions.
#[derive(Debug, Clone)]
pub struct DenseMaps {
    /// The sets, in the model's order.
    pub sets: Vec<DenseMapSet>,
}

impl DenseMaps {
    /// The set named `name`.
    pub fn set(
        &self,
        name: &str,
    ) -> Option<&DenseMapSet> {
        self.sets.iter().find(|s| s.name == name)
    }

    /// The set named `name`, taken out of the outputs: its maps and their
    /// strides, which a decoder reads together.
    pub fn take(
        &mut self,
        name: &str,
    ) -> Option<DenseMapSet> {
        let i = self.sets.iter().position(|s| s.name == name)?;
        Some(self.sets.remove(i))
    }

    /// The set named `name`, taken out of the outputs, as
    /// [`take`](Self::take).
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Errors
    /// [`InvalidResource`](crate::errors::BunsenErrorKind::InvalidResource)
    /// for a name of no set: the model is not what its card says.
    pub fn try_take(
        &mut self,
        name: &str,
    ) -> BunsenResult<DenseMapSet> {
        self.take(name)
            .ok_or_else(|| BunsenError::invalid_resource(format!("the model has no {name:?} maps")))
    }
}

/// An image model that predicts densely: at every position of its maps,
/// through named sets of raw maps ([`DenseMaps`]), each at its strides. A
/// detector is one; what its maps mean is the decoder's, outside the model.
///
/// Object-safe, as [`ImageEncoder`] is, so a tool holds a
/// `Box<dyn ImageDensePredictor>` from any kit.
pub trait ImageDensePredictor: ImageEncoder {
    /// The sets' names, in order.
    fn dense_set_names(&self) -> Vec<String>;

    /// The strides of the set named `name`'s maps, `[height, width]`;
    /// `None` for a name of no set.
    fn dense_set_strides(
        &self,
        name: &str,
    ) -> Option<Vec<[usize; 2]>>;

    /// The raw maps of a normalised `[batch, channels, height, width]`
    /// batch; each side a multiple of the coarsest stride.
    fn forward_dense(
        &self,
        images: Tensor<4>,
    ) -> DenseMaps;
}

/// The generic dense model: its heads' sets.
impl ImageDensePredictor for DensePredictionModel {
    fn dense_set_names(&self) -> Vec<String> {
        self.set_names().into_iter().map(String::from).collect()
    }

    fn dense_set_strides(
        &self,
        name: &str,
    ) -> Option<Vec<[usize; 2]>> {
        let at = self.set_names().iter().position(|n| *n == name)?;
        self.try_set_strides().ok()?.into_iter().nth(at)
    }

    fn forward_dense(
        &self,
        images: Tensor<4>,
    ) -> DenseMaps {
        let names = self.dense_set_names();
        // A built model's: its config validated them.
        let strides = self.try_set_strides().ok_or_panic();
        let sets = names
            .into_iter()
            .zip(self.forward(images))
            .zip(strides)
            .map(|((name, maps), strides)| DenseMapSet {
                name,
                maps,
                strides,
            })
            .collect();
        DenseMaps { sets }
    }
}

#[cfg(test)]
mod tests {
    use alloc::{
        string::ToString,
        vec,
    };

    use burn::{
        nn::{
            BatchNormConfig,
            PaddingConfig2d,
            conv::Conv2dConfig,
        },
        tensor::Distribution,
    };
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::{
            activation::BunsenActivationConfig,
            conv::ConvBlock2dConfig,
            images::{
                heads::{
                    PyramidTowerHeadConfig,
                    PyramidTowerSetConfig,
                },
                models::{
                    classifier_head::ClassifierHeadConfig,
                    conv_net::ConvNetStructureConfig,
                    dense_prediction::{
                        DenseBackbone,
                        DenseBackboneConfig,
                        DenseHeadConfig,
                        DensePredictionStructureConfig,
                    },
                },
                pyramid::{
                    PyramidDirection,
                    PyramidFusionConfig,
                    PyramidPassConfig,
                    PyramidResampleConfig,
                    PyramidStepConfig,
                },
            },
            maps::MapSeq2dConfig,
        },
        burner::module::ModuleInit,
        errors::testing::ErrorMatcher,
        kits::images::support::encoder::ImageFeatures,
        support::testing::{
            ROUNDING,
            assert_tensors_close,
            cpu_device,
            expect_variant,
            seeded_tensor,
        },
    };

    fn conv(
        channels: [usize; 2],
        kernel: usize,
        stride: usize,
    ) -> MapSeq2dConfig {
        let pad = kernel / 2;
        MapSeq2dConfig::convs(vec![
            ConvBlock2dConfig::new(
                Conv2dConfig::new(channels, [kernel, kernel])
                    .with_stride([stride, stride])
                    .with_padding(PaddingConfig2d::Explicit(pad, pad, pad, pad))
                    .with_bias(false),
            )
            .with_norm(Some(BatchNormConfig::new(0).into()))
            .with_act(Some(BunsenActivationConfig::Silu))
            .match_norm_features(),
        ])
    }

    /// A stem to 4 at stride 2, stages to 8 and 16 (strides 4, 8), tapped at
    /// both, one top-down step to 6, a box set (3) and a class set (2).
    fn model() -> DensePredictionModel {
        DensePredictionStructureConfig::new(
            DenseBackboneConfig::ConvNet(ConvNetStructureConfig::new(
                conv([3, 4], 3, 2),
                vec![conv([4, 8], 3, 2), conv([8, 16], 3, 2)],
                ClassifierHeadConfig::new(16, 0),
            )),
            vec![1, 2],
            PyramidFusionConfig::new(
                vec![8, 16],
                vec![PyramidPassConfig::new(
                    PyramidDirection::TopDown,
                    vec![PyramidStepConfig::new(
                        PyramidResampleConfig::nearest(2),
                        conv([16 + 8, 6], 1, 1),
                    )],
                )],
            ),
            vec![DenseHeadConfig::Towers(PyramidTowerHeadConfig::new(
                vec![6, 16],
                vec![
                    PyramidTowerSetConfig::new(
                        "boxes".to_string(),
                        vec![conv([6, 3], 1, 1), conv([16, 3], 1, 1)],
                    ),
                    PyramidTowerSetConfig::new(
                        "classes".to_string(),
                        vec![conv([6, 2], 1, 1), conv([16, 2], 1, 1)],
                    ),
                ],
            ))],
        )
        .init(&cpu_device())
    }

    /// The dense outputs are the model's raw maps under their sets' names,
    /// each set with its maps' strides (a tower set's the levels'); a set
    /// taken is gone, and a set of two maps is not a single map; its
    /// features are the backbone's last stage.
    #[test]
    #[serial]
    fn test_dense_model_seam() {
        let model = model();
        let predictor: &dyn ImageDensePredictor = &model;
        let images = seeded_tensor::<4>(3, [1, 3, 16, 24], Distribution::Default, &cpu_device());

        assert_eq!(predictor.input_channels(), 3);
        assert_eq!(predictor.dense_set_names(), vec!["boxes", "classes"]);
        assert_eq!(
            predictor.dense_set_strides("classes"),
            Some(vec![[4, 4], [8, 8]])
        );
        assert_eq!(predictor.dense_set_strides("masks"), None);

        let mut dense = predictor.forward_dense(images.clone());
        let expected = model.forward(images.clone());
        assert_eq!(dense.set("classes").unwrap().maps.len(), 2);
        let boxes = dense.take("boxes").unwrap();
        assert_eq!(boxes.strides, vec![[4, 4], [8, 8]]);
        assert!(dense.set("boxes").is_none());
        ErrorMatcher::invalid_resource()
            .message_contains("no \"boxes\" maps")
            .assert_err(&dense.try_take("boxes"));
        let classes = dense.try_take("classes").unwrap();
        ErrorMatcher::invalid_resource()
            .message_contains("a class set of one map, not 2")
            .assert_err(&classes.clone().try_into_single("class"));
        let one = DenseMapSet {
            maps: classes.maps[..1].to_vec(),
            ..classes
        };
        assert_eq!(one.try_into_single("class").unwrap().dims(), [1, 2, 4, 6]);
        for (map, want) in boxes.maps.into_iter().zip(&expected[0]) {
            assert_tensors_close(&map, want, ROUNDING);
        }

        let DenseBackbone::ConvNet(net) = &model.backbone;
        expect_variant!(
            let ImageFeatures::Spatial(features) = predictor.forward_features(images.clone()),
            "a map",
        );
        assert_tensors_close(
            &features,
            &net.stage_maps(images.clone()).pop().unwrap(),
            ROUNDING,
        );
        assert_eq!(predictor.forward_intermediates(images).len(), 3);
    }
}
