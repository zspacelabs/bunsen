//! A dense prediction model's streaming forward, a frame at a time.

use alloc::vec::Vec;

use burn::prelude::Tensor;

use super::DensePredictionModel;
use crate::blocks::images::{
    attention::FrameSelfAttentionCache,
    pyramid::PyramidFusionMeta,
};

/// One frame's cache at every frame attention of a [`DensePredictionModel`],
/// for its streaming forward
/// ([`forward_streaming`](DensePredictionModel::forward_streaming)): what
/// the frames after it attend to.
///
/// It is a [`FrameSelfAttentionCache`] per frame attention of the model's
/// fusion, in their forward order
/// ([`frame_windows`](PyramidFusionMeta::frame_windows)). Its tensors are
/// handles: a clone shares their memory.
///
/// ## Architecture
#[doc = architecture_doc!("frame_attention/summary")]
///
/// See [Frame Attention][mp:frame_attention] for the rest: attention across
/// frames, the block, clips and windows, re-fed keyframes, and the
/// streaming frame cache: what a frame reads, and why its normed inputs are
/// cached.
///
/// [mp:frame_attention]: https://zspacelabs.ai/bunsen/book/modelopedia/d-frames.html
/// [ref:chen2025vda]: https://arxiv.org/abs/2501.12375
/// [ref:guo2024animatediff]: https://arxiv.org/abs/2307.04725
#[derive(Debug, Clone, Default)]
pub struct DenseFrameCache {
    /// Each frame attention's cache of the frame, in forward order.
    pub sites: Vec<FrameSelfAttentionCache>,
}

impl DensePredictionModel {
    /// [`forward`](Self::forward) on one frame of each of a batch of streams,
    /// after its earlier frames: each frame attention of the fusion
    /// attends over `history`'s caches at it, then the frame's own
    /// ([`FrameSelfAttention::forward_streaming`](crate::blocks::images::attention::FrameSelfAttention::forward_streaming)).
    /// Everything else (the backbone, the reassemble, the fusion's other
    /// steps, the heads) sees the frame alone, as in
    /// [`forward`](Self::forward).
    ///
    /// Which earlier frames a frame attends to is the caller's: a
    /// driver keeps the caches this returns and hands back the ones it
    /// picks. A model with no frame attentions returns its
    /// [`forward`](Self::forward) and an empty cache.
    ///
    /// # Arguments
    ///
    /// - `images`: `[streams, in_channels, height, width]`, a frame of each
    ///   stream, as [`forward`](Self::forward)'s images.
    /// - `history`: the caches of the frames it attends to, oldest first: at
    ///   most the window's
    ///   [frames](crate::blocks::images::models::dense_prediction::DensePredictionMeta::try_frames)
    ///   less one, each of a frame of the same streams and size.
    ///
    /// # Returns
    ///
    /// The heads' raw maps of the frame, as [`forward`](Self::forward)'s,
    /// and its cache, for the frames after it.
    ///
    /// # Panics
    ///
    /// As [`forward`](Self::forward); when a cache in `history` is not of
    /// this model's frame attentions, or of frames of these streams and
    /// size; when `history` holds the window's frames or more.
    pub fn forward_streaming(
        &self,
        images: Tensor<4>,
        history: &[&DenseFrameCache],
    ) -> (Vec<Vec<Tensor<4>>>, DenseFrameCache) {
        let sites = self.fusion.frame_windows().len();
        for (f, cache) in history.iter().enumerate() {
            assert_eq!(
                cache.sites.len(),
                sites,
                "history[{f}]: a cache of each of the model's {sites} frame attentions"
            );
        }
        let [_, _, height, width] = images.dims();
        let levels = self.forward_reassembled(images);
        let mut caches: Vec<FrameSelfAttentionCache> = Vec::with_capacity(sites);
        let levels = self
            .fusion
            .forward_with_frame_attention(levels, &mut |attention, x| {
                let site = caches.len();
                let past: Vec<&FrameSelfAttentionCache> =
                    history.iter().map(|h| &h.sites[site]).collect();
                let (y, cache) = attention.forward_streaming(x, &past);
                caches.push(cache);
                y
            });
        assert_eq!(
            caches.len(),
            sites,
            "the fusion's forward meets each of its frame attentions once"
        );
        let maps = self
            .heads
            .iter()
            .flat_map(|h| h.forward(levels.clone(), [height, width]))
            .collect();
        (maps, DenseFrameCache { sites: caches })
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
                DenseHeadConfig,
                testing::{
                    toy_conv,
                    toy_dense_structure,
                },
            },
        },
        burner::module::ModuleInit,
        support::testing::{
            IDENTICAL,
            assert_tensors_close,
            cpu_device,
            seeded_tensor,
        },
    };

    /// A model with no frame attentions streams as it runs: its forward,
    /// and an empty cache.
    #[test]
    #[serial]
    fn test_streaming_without_frame_attentions_is_forward() {
        let model: DensePredictionModel =
            toy_dense_structure(vec![DenseHeadConfig::Towers(PyramidTowerHeadConfig::new(
                vec![6, 16],
                vec![PyramidTowerSetConfig::new(
                    "classes".to_string(),
                    vec![toy_conv([6, 2], 1, 1), toy_conv([16, 2], 1, 1)],
                )],
            ))])
            .init(&cpu_device());
        let images = seeded_tensor::<4>(3, [2, 3, 16, 24], Distribution::Default, &cpu_device());
        let (maps, cache) = model.forward_streaming(images.clone(), &[]);
        assert!(cache.sites.is_empty());
        let expected = model.forward(images);
        assert_eq!(maps.len(), expected.len());
        for (set, want) in maps.iter().zip(&expected) {
            for (map, want) in set.iter().zip(want) {
                assert_tensors_close(map, want, IDENTICAL);
            }
        }
    }
}
