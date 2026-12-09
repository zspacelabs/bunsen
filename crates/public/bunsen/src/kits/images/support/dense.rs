//! The dense-prediction seam: per-level maps from an image model.

use alloc::{
    string::String,
    vec::Vec,
};

use burn::Tensor;

use super::encoder::ImageEncoder;
use crate::blocks::images::models::dense_prediction::{
    DensePredictionMeta,
    DensePredictionModel,
};

/// One named output of a dense model: a raw map per level.
#[derive(Debug, Clone)]
pub struct DenseMapSet {
    /// What the set predicts (`"boxes"`, `"classes"`).
    pub name: String,

    /// Its raw map per level, finest first, `[batch, channels, h_l, w_l]`.
    pub maps: Vec<Tensor<4>>,
}

/// A dense model's outputs: named sets of per-level raw maps, and each
/// level's stride, for a decoder to turn into predictions.
#[derive(Debug, Clone)]
pub struct DenseMaps {
    /// The sets, in the model's order.
    pub sets: Vec<DenseMapSet>,

    /// Each level's stride, `[height, width]`, finest first.
    pub strides: Vec<[usize; 2]>,
}

impl DenseMaps {
    /// The set named `name`.
    pub fn set(
        &self,
        name: &str,
    ) -> Option<&DenseMapSet> {
        self.sets.iter().find(|s| s.name == name)
    }

    /// The maps of the set named `name`, taken out of the outputs.
    pub fn take(
        &mut self,
        name: &str,
    ) -> Option<Vec<Tensor<4>>> {
        let i = self.sets.iter().position(|s| s.name == name)?;
        Some(self.sets.remove(i).maps)
    }
}

/// An image model that predicts densely: at every position of a feature
/// pyramid's levels, through named sets of raw maps ([`DenseMaps`]). A
/// detector is one; what its maps mean is the decoder's, outside the model.
///
/// Object-safe, as [`ImageEncoder`] is, so a tool holds a
/// `Box<dyn ImageDensePredictor>` from any kit.
pub trait ImageDensePredictor: ImageEncoder {
    /// The sets' names, in order.
    fn dense_set_names(&self) -> Vec<String>;

    /// Each level's stride, `[height, width]`, finest first.
    fn dense_strides(&self) -> Vec<[usize; 2]>;

    /// The raw maps of a normalised `[batch, channels, height, width]`
    /// batch; each side a multiple of the coarsest stride.
    fn forward_dense(
        &self,
        images: Tensor<4>,
    ) -> DenseMaps;
}

/// The generic dense model: its tower head's sets.
impl ImageDensePredictor for DensePredictionModel {
    fn dense_set_names(&self) -> Vec<String> {
        self.set_names().into_iter().map(String::from).collect()
    }

    fn dense_strides(&self) -> Vec<[usize; 2]> {
        self.level_strides()
    }

    fn forward_dense(
        &self,
        images: Tensor<4>,
    ) -> DenseMaps {
        let names = self.dense_set_names();
        let sets = names
            .into_iter()
            .zip(self.forward(images))
            .map(|(name, maps)| DenseMapSet { name, maps })
            .collect();
        DenseMaps {
            sets,
            strides: self.level_strides(),
        }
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
        tensor::{
            Distribution,
            Tolerance,
        },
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
                        DensePredictionConfig,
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
        kits::images::support::encoder::ImageFeatures,
        support::testing::{
            cpu_device,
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
        DensePredictionConfig::new(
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
                        PyramidResampleConfig::Nearest(2),
                        conv([16 + 8, 6], 1, 1),
                    )],
                )],
            ),
            PyramidTowerHeadConfig::new(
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
            ),
        )
        .init(&cpu_device())
    }

    /// The dense outputs are the model's raw maps under their sets' names,
    /// with the levels' strides; its features are the backbone's last stage.
    #[test]
    #[serial]
    fn test_dense_model_seam() {
        let model = model();
        let predictor: &dyn ImageDensePredictor = &model;
        let images = seeded_tensor::<4>(3, [1, 3, 16, 24], Distribution::Default, &cpu_device());

        assert_eq!(predictor.input_channels(), 3);
        assert_eq!(predictor.dense_set_names(), vec!["boxes", "classes"]);
        assert_eq!(predictor.dense_strides(), vec![[4, 4], [8, 8]]);

        let mut dense = predictor.forward_dense(images.clone());
        assert_eq!(dense.strides, vec![[4, 4], [8, 8]]);
        let expected = model.forward(images.clone());
        assert_eq!(dense.set("classes").unwrap().maps.len(), 2);
        let boxes = dense.take("boxes").unwrap();
        assert!(dense.set("boxes").is_none());
        for (map, want) in boxes.into_iter().zip(&expected[0]) {
            map.into_data()
                .assert_approx_eq::<f32>(&want.clone().into_data(), Tolerance::default());
        }

        let DenseBackbone::ConvNet(net) = &model.backbone;
        let ImageFeatures::Spatial(features) = predictor.forward_features(images.clone()) else {
            panic!("a map");
        };
        features.into_data().assert_approx_eq::<f32>(
            &net.stage_maps(images.clone()).pop().unwrap().into_data(),
            Tolerance::default(),
        );
        assert_eq!(predictor.forward_intermediates(images).len(), 3);
    }
}
