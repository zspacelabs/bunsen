//! The dense-prediction seam: named sets of maps from an image model.

use alloc::{
    format,
    string::String,
    vec::Vec,
};

use burn::Tensor;
use num_rational::Ratio;

use super::encoder::ImageEncoder;
use crate::{
    blocks::images::models::dense_prediction::{
        DenseFrameCache,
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

    /// Each map's stride, `[height, width]`: the input's size over its own,
    /// exactly (a fraction for a map finer than a whole stride). A driver
    /// that reads whole strides (a box decoder's anchor grid) takes them
    /// through [`try_integral_strides`](Self::try_integral_strides).
    pub strides: Vec<[Ratio<usize>; 2]>,
}

impl DenseMapSet {
    /// The maps' strides as whole numbers, `[height, width]`, for a driver
    /// that reads them so: a detector's box maps, whose anchor grid steps by
    /// whole pixels.
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Errors
    /// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed)
    /// for a fractional stride: the model is not what its card says.
    pub fn try_integral_strides(&self) -> BunsenResult<Vec<[usize; 2]>> {
        self.strides
            .iter()
            .map(|stride| {
                if stride.iter().all(Ratio::is_integer) {
                    Ok(stride.map(|s| s.to_integer()))
                } else {
                    Err(BunsenError::malformed(format!(
                        "the {:?} maps at whole strides, not [{}, {}]",
                        self.name, stride[0], stride[1]
                    )))
                }
            })
            .collect()
    }

    /// The set's one map: a set of one map (a prototype set's, a semantic
    /// segmenter's class logits, a depth map).
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Arguments
    /// - `what`: what the set is (`"depth"`), naming it in the error.
    ///
    /// # Errors
    /// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed)
    /// for a set of other than one map: the model is not what its card says.
    pub fn try_into_single(
        self,
        what: &str,
    ) -> BunsenResult<Tensor<4>> {
        let [map]: [Tensor<4>; 1] = self.maps.try_into().map_err(|maps: Vec<_>| {
            BunsenError::malformed(format!("a {what} set of one map, not {}", maps.len()))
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
    /// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed)
    /// for a name of no set: the model is not what its card says.
    pub fn try_take(
        &mut self,
        name: &str,
    ) -> BunsenResult<DenseMapSet> {
        self.take(name)
            .ok_or_else(|| BunsenError::malformed(format!("the model has no {name:?} maps")))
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

    /// The strides of the set named `name`'s maps, `[height, width]`,
    /// exactly (as [`DenseMapSet::strides`]); `None` for a name of no set.
    fn dense_set_strides(
        &self,
        name: &str,
    ) -> Option<Vec<[Ratio<usize>; 2]>>;

    /// The multiple each side of the input must be, `[height, width]`: its
    /// backbone's (a conv net's coarsest stride, a vision encoder's patch
    /// size).
    fn dense_input_multiple(&self) -> [usize; 2];

    /// The raw maps of a normalised `[batch, channels, height, width]`
    /// batch; each side a multiple of the
    /// [`dense_input_multiple`](Self::dense_input_multiple).
    fn forward_dense(
        &self,
        images: Tensor<4>,
    ) -> DenseMaps;

    /// The frames of one clip, for a model that mixes a clip's frames (a
    /// video model's window): its batch is then clips of that many images,
    /// clip by clip. `None`, the default, for a model of single images.
    fn dense_frames(&self) -> Option<usize> {
        None
    }

    /// [`forward_dense`](Self::forward_dense), the batch run `chunk` images
    /// at a time where the model can (a video model's per-frame parts), for
    /// a smaller peak of memory: the same maps. The default runs the batch
    /// whole.
    ///
    /// # Panics
    ///
    /// May panic when `chunk` is 0.
    fn forward_dense_chunked(
        &self,
        images: Tensor<4>,
        chunk: usize,
    ) -> DenseMaps {
        let _ = chunk;
        self.forward_dense(images)
    }

    /// The raw maps of one frame of each of a batch of streams, after its
    /// earlier frames, for a model that mixes a clip's frames: its frame
    /// attentions attend over `history`'s caches, then the frame's own
    /// ([`DensePredictionModel::forward_streaming`]). Returns the maps and
    /// the frame's cache, for the frames after it.
    ///
    /// The default, for a model of single images, is
    /// [`forward_dense`](Self::forward_dense) and an empty cache.
    ///
    /// # Arguments
    ///
    /// - `images`: a normalised `[streams, channels, height, width]` batch, a
    ///   frame of each stream.
    /// - `history`: the caches of the frames it attends to, oldest first; fewer
    ///   than the model's [`dense_frames`](Self::dense_frames).
    ///
    /// # Panics
    ///
    /// The default, for a model with [`dense_frames`](Self::dense_frames):
    /// such a model streams by its own frame attentions. As the model's
    /// streaming forward, for a history of other caches.
    fn forward_dense_streaming(
        &self,
        images: Tensor<4>,
        history: &[&DenseFrameCache],
    ) -> (DenseMaps, DenseFrameCache) {
        assert!(
            self.dense_frames().is_none(),
            "a model of clips of frames streams through its own frame attentions"
        );
        let _ = history;
        (self.forward_dense(images), DenseFrameCache::default())
    }
}

/// The generic dense model: its heads' sets.
impl ImageDensePredictor for DensePredictionModel {
    fn dense_set_names(&self) -> Vec<String> {
        self.set_names().into_iter().map(String::from).collect()
    }

    fn dense_set_strides(
        &self,
        name: &str,
    ) -> Option<Vec<[Ratio<usize>; 2]>> {
        let at = self.set_names().iter().position(|n| *n == name)?;
        self.try_set_strides().ok()?.into_iter().nth(at)
    }

    fn dense_input_multiple(&self) -> [usize; 2] {
        self.input_multiple()
    }

    fn forward_dense(
        &self,
        images: Tensor<4>,
    ) -> DenseMaps {
        self.dense_maps(self.forward(images))
    }

    /// The fusion's window ([`try_frames`](DensePredictionMeta::try_frames)).
    fn dense_frames(&self) -> Option<usize> {
        // A built model's: its config validated it.
        self.try_frames().ok_or_panic()
    }

    /// [`forward_chunked`](DensePredictionModel::forward_chunked): the
    /// backbone, the reassemble and the heads in chunks, the fusion whole.
    fn forward_dense_chunked(
        &self,
        images: Tensor<4>,
        chunk: usize,
    ) -> DenseMaps {
        self.dense_maps(self.forward_chunked(images, chunk))
    }

    /// [`forward_streaming`](DensePredictionModel::forward_streaming): the
    /// fusion's frame attentions over the history's caches.
    fn forward_dense_streaming(
        &self,
        images: Tensor<4>,
        history: &[&DenseFrameCache],
    ) -> (DenseMaps, DenseFrameCache) {
        let (maps, cache) = self.forward_streaming(images, history);
        (self.dense_maps(maps), cache)
    }
}

impl DensePredictionModel {
    /// The heads' maps, `[set][map]`, as [`DenseMaps`]: each set under its
    /// name, with its maps' strides.
    fn dense_maps(
        &self,
        maps: Vec<Vec<Tensor<4>>>,
    ) -> DenseMaps {
        // A built model's: its config validated them.
        let strides = self.try_set_strides().ok_or_panic();
        let sets = self
            .dense_set_names()
            .into_iter()
            .zip(maps)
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

    use burn::tensor::Distribution;
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::images::{
            heads::{
                PyramidTowerHeadConfig,
                PyramidTowerSetConfig,
            },
            models::dense_prediction::{
                DenseBackbone,
                DenseHeadConfig,
                testing::{
                    toy_conv,
                    toy_dense_structure,
                },
            },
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

    /// [`toy_dense_structure`] with a box set (3) and a class set (2).
    fn model() -> DensePredictionModel {
        toy_dense_structure(vec![DenseHeadConfig::Towers(PyramidTowerHeadConfig::new(
            vec![6, 16],
            vec![
                PyramidTowerSetConfig::new(
                    "boxes".to_string(),
                    vec![toy_conv([6, 3], 1, 1), toy_conv([16, 3], 1, 1)],
                ),
                PyramidTowerSetConfig::new(
                    "classes".to_string(),
                    vec![toy_conv([6, 2], 1, 1), toy_conv([16, 2], 1, 1)],
                ),
            ],
        ))])
        .init(&cpu_device())
    }

    /// The dense outputs are the model's raw maps under their sets' names,
    /// each set with its maps' strides (a tower set's the levels'); a set
    /// taken is gone, and a set of two maps is not a single map; chunked,
    /// the same maps; a model of single images has no frames; its features
    /// are the backbone's last stage.
    #[test]
    #[serial]
    fn test_dense_model_seam() {
        let model = model();
        let predictor: &dyn ImageDensePredictor = &model;
        let images = seeded_tensor::<4>(3, [1, 3, 16, 24], Distribution::Default, &cpu_device());

        let levels = vec![[4, 4].map(Ratio::from), [8, 8].map(Ratio::from)];
        assert_eq!(predictor.input_channels(), 3);
        assert_eq!(predictor.dense_input_multiple(), [8, 8]);
        assert_eq!(predictor.dense_set_names(), vec!["boxes", "classes"]);
        assert_eq!(predictor.dense_set_strides("classes"), Some(levels.clone()));
        assert_eq!(predictor.dense_set_strides("masks"), None);

        let mut dense = predictor.forward_dense(images.clone());
        let expected = model.forward(images.clone());
        assert_eq!(dense.set("classes").unwrap().maps.len(), 2);
        let boxes = dense.take("boxes").unwrap();
        assert_eq!(boxes.strides, levels);
        assert_eq!(boxes.try_integral_strides().unwrap(), vec![[4, 4], [8, 8]]);
        assert!(dense.set("boxes").is_none());
        ErrorMatcher::malformed()
            .message_contains("no \"boxes\" maps")
            .assert_err(&dense.try_take("boxes"));
        let classes = dense.try_take("classes").unwrap();
        ErrorMatcher::malformed()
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
        assert_eq!(predictor.dense_frames(), None);
        let batch = seeded_tensor::<4>(4, [3, 3, 16, 24], Distribution::Default, &cpu_device());
        let whole = predictor.forward_dense(batch.clone());
        let chunked = predictor.forward_dense_chunked(batch, 2);
        for (set, want) in chunked.sets.iter().zip(&whole.sets) {
            assert_eq!((&set.name, &set.strides), (&want.name, &want.strides));
            for (map, want) in set.maps.iter().zip(&want.maps) {
                assert_tensors_close(map, want, ROUNDING);
            }
        }

        expect_variant!(
            let DenseBackbone::ConvNet(net) = &model.backbone,
            "a conv net backbone",
        );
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

    /// A set's whole strides read as whole numbers; a fractional one is
    /// `Malformed`, naming the set and the stride.
    #[test]
    fn test_integral_strides() {
        let set = |strides| DenseMapSet {
            name: "depth".to_string(),
            maps: vec![],
            strides,
        };
        assert_eq!(
            set(vec![[Ratio::from(8), Ratio::new(32, 2)]])
                .try_integral_strides()
                .unwrap(),
            vec![[8, 16]]
        );
        ErrorMatcher::malformed()
            .message_contains("\"depth\" maps at whole strides, not [7/2, 7/2]")
            .assert_err(&set(vec![[Ratio::new(14, 4); 2]]).try_integral_strides());
    }
}
