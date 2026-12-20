//! A clip's inputs through a video depth model a frame at a time.

use alloc::{
    string::ToString,
    vec,
    vec::Vec,
};

use burn::{
    Tensor,
    config::Config,
};

use super::windows::ClipInputCheck;
use crate::{
    blocks::images::models::dense_prediction::DenseFrameCache,
    errors::{
        BunsenError,
        BunsenErrorCategory,
        BunsenResult,
        ConstraintError,
        ForeignResultExt,
        Rule,
    },
    kits::images::{
        depth::driver::DepthMap,
        support::{
            card::{
                ImageDepthCard,
                ImageModelCard,
            },
            dense::ImageDensePredictor,
            transform::ImageGeometry,
        },
    },
    ops::images::source_maps::try_maps_to_source,
};

/// Video Depth Anything's streaming `gap` for its window of 32 frames: in
/// steady state a frame attends to the frame this many before it, beside
/// the first frame and the last 29. Upstream derives it from the windowed
/// schedule's settings: `(32 - 10) · 2 - 1 - (10 - 8)`, the window, its
/// overlap and its blend.
pub const VIDEO_DEPTH_STREAM_GAP: usize = 41;

/// The owner of the streaming driver's rules on its inputs, in their errors.
const OWNER: &str = "try_stream_video_depth";

/// How the streaming video depth driver keeps its cache: Video Depth
/// Anything's streaming mode (`video_depth_stream.py`) by default.
///
/// The driver keeps a list of frame caches ([`DenseFrameCache`]). After the
/// first frame it holds the model's
/// [`dense_frames`](ImageDensePredictor::dense_frames) copies of that
/// frame's cache, as if the clip had held still before it; each later
/// frame's cache is appended. Each frame attends to the list's first two
/// entries and its last `frames - 3`, `frames - 1` caches in all. Once a
/// frame's index plus `frames` passes `gap + 1`, the list's second entry is
/// dropped after each frame, so the list holds at most `gap + 1` caches. In
/// steady state a frame attends to the first frame, the frame `gap` before
/// it, and the `frames - 3` before it.
#[derive(Config, Debug, PartialEq)]
pub struct VideoDepthStreamConfig {
    /// How far back the far frame a frame attends to is, in steady state:
    /// at least `frames - 2`, so the list holds the `frames - 1` caches a
    /// frame attends to.
    #[config(default = "VIDEO_DEPTH_STREAM_GAP")]
    pub gap: usize,
}

impl VideoDepthStreamConfig {
    /// Checks the config against a window of `frames`.
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), with a
    /// [`ConstraintError`] cause, for a window under 3 frames (the first
    /// frame, the far frame and the last ones), or a
    /// [`gap`](Self::gap) under `frames - 2`.
    pub fn try_validate(
        &self,
        frames: usize,
    ) -> BunsenResult<()> {
        const CONFIG: &str = "VideoDepthStreamConfig";
        if frames < 3 {
            return Err(ConstraintError::out_of_range(
                CONFIG,
                "frames",
                frames,
                ">= 3 (the first frame, the far frame, the last frames)",
            )
            .into());
        }
        if self.gap + 2 < frames {
            return Err(ConstraintError::new(
                CONFIG,
                "gap",
                Rule::Relation {
                    lhs: ("gap".into(), self.gap.to_string()),
                    op: ">=",
                    rhs: ("frames - 2".into(), (frames - 2).to_string()),
                },
            )
            .into());
        }
        Ok(())
    }
}

/// The streaming driver's frame caches, kept by a [`VideoDepthStreamConfig`]'s
/// schedule: which earlier frames' caches each frame attends to, and which
/// are kept.
///
/// [`history`](Self::history) is what the next frame attends to; its cache
/// is then [`push`](Self::push)ed. The list holds at most `gap + 1` caches,
/// the first frame's copies counted (they share their tensors).
///
/// ## Architecture
#[doc = architecture_doc!("frame_attention/summary")]
///
/// See [Frame Attention][mp:frame_attention] for the rest: attention across
/// frames, the block, clips and windows, re-fed keyframes, and this
/// schedule: the first frame's copies, the far frame, the recent ones, and
/// the table row each takes.
///
/// [mp:frame_attention]: https://zspacelabs.ai/bunsen/book/modelopedia/d-frames.html
/// [ref:chen2025vda]: https://arxiv.org/abs/2501.12375
/// [ref:guo2024animatediff]: https://arxiv.org/abs/2307.04725
#[derive(Debug, Clone)]
pub struct VideoDepthStreamCaches {
    frames: usize,
    gap: usize,
    caches: Vec<DenseFrameCache>,
    pushed: usize,
}

impl VideoDepthStreamCaches {
    /// The caches of a stream through a model of a window of `frames`, by
    /// `config`'s schedule.
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Errors
    ///
    /// [`VideoDepthStreamConfig::try_validate`]'s.
    pub fn try_new(
        frames: usize,
        config: &VideoDepthStreamConfig,
    ) -> BunsenResult<Self> {
        config.try_validate(frames)?;
        Ok(Self {
            frames,
            gap: config.gap,
            caches: Vec::new(),
            pushed: 0,
        })
    }

    /// The frames whose caches were pushed.
    pub fn frames_pushed(&self) -> usize {
        self.pushed
    }

    /// The caches held: the list's length.
    pub fn len(&self) -> usize {
        self.caches.len()
    }

    /// Whether no cache is held: before the first frame.
    pub fn is_empty(&self) -> bool {
        self.caches.is_empty()
    }

    /// The caches the next frame attends to, oldest first: the list's first
    /// two and its last `frames - 3`, `frames - 1` in all; none before the
    /// first frame.
    pub fn history(&self) -> Vec<&DenseFrameCache> {
        let n = self.caches.len();
        if n == 0 {
            return Vec::new();
        }
        self.caches[..2]
            .iter()
            .chain(&self.caches[n - (self.frames - 3)..])
            .collect()
    }

    /// Keeps the next frame's cache: the first frame's as `frames` copies,
    /// each later one appended; then, once the frame's index plus `frames`
    /// passes `gap + 1`, the list's second entry dropped.
    pub fn push(
        &mut self,
        cache: DenseFrameCache,
    ) {
        if self.caches.is_empty() {
            self.caches = vec![cache; self.frames];
        } else {
            self.caches.push(cache);
        }
        if self.pushed + self.frames > self.gap + 1 {
            self.caches.remove(1);
        }
        self.pushed += 1;
    }
}

/// Video Depth Anything's streaming mode, one frame at a time: each frame's
/// depth map as soon as it is in, its frame attentions over cached earlier
/// frames (`infer_video_depth_one`).
///
/// Each frame runs through the model alone, with the caches of the earlier
/// frames it attends to ([`VideoDepthStreamCaches`]), and its map goes back
/// to the source's size by the card's resize: no alignment and no blend.
/// The streamer holds at most `gap + 1` frame caches, never the frames.
///
/// Built by [`try_new`](Self::try_new); [`try_stream_video_depth`] wraps it
/// as an iterator.
pub struct VideoDepthStreamer<'a> {
    model: &'a dyn ImageDensePredictor,
    depth: ImageDepthCard,
    caches: VideoDepthStreamCaches,
    check: ClipInputCheck,
}

impl<'a> VideoDepthStreamer<'a> {
    /// A streamer of `model`'s depth, by `card` and `config`.
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Errors
    ///
    /// - [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for a
    ///   card with no depth task, or a model of single images;
    /// - [`VideoDepthStreamConfig::try_validate`]'s for the model's window.
    pub fn try_new(
        model: &'a dyn ImageDensePredictor,
        card: &ImageModelCard,
        config: &VideoDepthStreamConfig,
    ) -> BunsenResult<Self> {
        let depth = card.try_depth()?.clone();
        let frames = model.dense_frames().ok_or_else(|| {
            BunsenError::unsupported(
                "a video depth model, of clips of frames; this one takes single images \
                 (`try_estimate_depth`)",
            )
        })?;
        Ok(Self {
            model,
            depth,
            caches: VideoDepthStreamCaches::try_new(frames, config)?,
            check: ClipInputCheck::new(OWNER),
        })
    }

    /// The frames streamed so far.
    pub fn frames_streamed(&self) -> usize {
        self.caches.frames_pushed()
    }

    /// The frame caches held ([`VideoDepthStreamCaches::len`]).
    pub fn caches_held(&self) -> usize {
        self.caches.len()
    }

    /// The depth map of the clip's next frame.
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Arguments
    ///
    /// - `input`: the frame's `[channels, height, width]` model input.
    /// - `geometry`: where the frame landed in its input; every frame's the
    ///   same.
    ///
    /// # Returns
    ///
    /// The frame's [`DepthMap`], at its source's size, of the card's
    /// [`DepthKind`](crate::kits::images::support::card::DepthKind).
    ///
    /// # Errors
    ///
    /// On which the streamer is unchanged:
    /// - [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for a
    ///   frame of another geometry or input size than the clip's first, an
    ///   input not of its geometry's size, or a geometry [`try_maps_to_source`]
    ///   refuses;
    /// - [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported) for a
    ///   geometry of a cropped image (a depth map covers the whole source);
    /// - [`ImageDepthCard::try_take_depth_map`]'s.
    pub fn try_push_frame(
        &mut self,
        input: Tensor<3>,
        geometry: ImageGeometry,
    ) -> BunsenResult<DepthMap> {
        let mut check = self.check;
        check.try_check(self.frames_streamed(), &input, geometry)?;
        let [_, height, width] = input.dims();
        let frame = geometry.frame([height, width], geometry.try_uncropped_offset("depth map")?);
        let (dense, cache) = self
            .model
            .forward_dense_streaming(input.unsqueeze_dim(0), &self.caches.history());
        let map = self.depth.try_take_depth_map(dense)?;
        let [_, _, h, w] = map.dims();
        let values = try_maps_to_source(map.reshape([1, h, w]), &frame, self.depth.resize)?
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .or_category(BunsenErrorCategory::Invariant, "reading a depth map")?;
        let map = DepthMap::try_new(frame.size, values)?;
        self.check = check;
        self.caches.push(cache);
        Ok(map)
    }
}

/// A clip's depth maps, one per frame, in order, each yielded as soon as its
/// frame is read: the iterator [`try_stream_video_depth`] and
/// `try_stream_video_depth_frames` return.
///
/// Each item is a frame's [`DepthMap`], at its source's size, of the card's
/// [`DepthKind`](crate::kits::images::support::card::DepthKind). After an
/// error (an input's, the model's), it ends.
pub struct VideoDepthStreamEstimates<'a, I> {
    streamer: VideoDepthStreamer<'a>,
    inputs: I,
    done: bool,
}

impl<I> VideoDepthStreamEstimates<'_, I> {
    /// The frames streamed so far.
    pub fn frames_streamed(&self) -> usize {
        self.streamer.frames_streamed()
    }

    /// The frame caches held; at most the config's `gap + 1`.
    pub fn caches_held(&self) -> usize {
        self.streamer.caches_held()
    }
}

impl<I> Iterator for VideoDepthStreamEstimates<'_, I>
where
    I: Iterator<Item = BunsenResult<(Tensor<3>, ImageGeometry)>>,
{
    type Item = BunsenResult<DepthMap>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let item = self
            .inputs
            .next()?
            .and_then(|(input, geometry)| self.streamer.try_push_frame(input, geometry));
        self.done = item.is_err();
        Some(item)
    }
}

/// The depth maps of a clip's model inputs, a frame at a time, through a
/// video depth model's frame attentions over cached earlier frames: Video
/// Depth Anything's streaming mode (`infer_video_depth_one`), one map per
/// frame as soon as it is in.
///
/// See the [errors convention](crate::errors#convention-try_x-and-x).
///
/// # Arguments
///
/// - `model`: the video depth model: one of clips of frames
///   ([`dense_frames`](ImageDensePredictor::dense_frames)).
/// - `card`: its card; its [`try_depth`](ImageModelCard::try_depth) task names
///   the depth set, its kind and its resize to the source.
/// - `inputs`: the clip's frames, in order, one at a time: each its `[channels,
///   height, width]` model input and its [`ImageGeometry`], every frame's the
///   same.
/// - `config`: the cache's schedule.
///
/// # Returns
///
/// The frames' depth maps, one per input ([`VideoDepthStreamEstimates`]).
///
/// # Errors
///
/// Up front, [`VideoDepthStreamer::try_new`]'s. Then, as an item (the last):
/// an input's error, or [`VideoDepthStreamer::try_push_frame`]'s.
///
/// # Example
///
/// A tensor's frames, `[frames, channels, height, width]`, all of one
/// geometry:
///
/// ```rust,ignore
/// let inputs = images.iter_dim(0).map(|x| Ok((x.squeeze_dim(0), geometry)));
/// for map in try_stream_video_depth(&model, &card, inputs, &VideoDepthStreamConfig::new())? {
///     show(map?);
/// }
/// ```
pub fn try_stream_video_depth<'a, I>(
    model: &'a dyn ImageDensePredictor,
    card: &ImageModelCard,
    inputs: I,
    config: &VideoDepthStreamConfig,
) -> BunsenResult<VideoDepthStreamEstimates<'a, I::IntoIter>>
where
    I: IntoIterator<Item = BunsenResult<(Tensor<3>, ImageGeometry)>>,
{
    Ok(VideoDepthStreamEstimates {
        streamer: VideoDepthStreamer::try_new(model, card, config)?,
        inputs: inputs.into_iter(),
        done: false,
    })
}

#[cfg(test)]
mod tests {
    use burn::tensor::Tensor;

    use super::*;
    use crate::{
        blocks::images::attention::FrameSelfAttentionCache,
        errors::testing::ErrorMatcher,
        support::testing::cpu_device,
    };

    /// The default is Video Depth Anything's: a gap of 41, for its window of
    /// 32.
    #[test]
    fn test_the_default_is_upstreams() {
        let config = VideoDepthStreamConfig::new();
        assert_eq!(config.gap, 41);
        assert_eq!(
            VIDEO_DEPTH_STREAM_GAP,
            (32 - 10) * 2 - 1 - (10 - 8),
            "upstream's derivation from its window, overlap and blend"
        );
        config.try_validate(32).unwrap();
    }

    /// A window under 3 frames, or a gap under `frames - 2`, is refused,
    /// naming the field; a gap of `frames - 2` passes.
    #[test]
    fn test_validate_refusals() {
        let config = VideoDepthStreamConfig::new();
        ErrorMatcher::constraint()
            .constraint_on("VideoDepthStreamConfig", "frames")
            .assert_err(&config.try_validate(2));
        ErrorMatcher::constraint()
            .constraint_on("VideoDepthStreamConfig", "gap")
            .message_contains("gap (29) must be >= frames - 2 (30)")
            .assert_err(&config.clone().with_gap(29).try_validate(32));
        config.with_gap(30).try_validate(32).unwrap();
    }

    /// A cache marked with its frame's index.
    fn marked(frame: usize) -> DenseFrameCache {
        DenseFrameCache {
            sites: vec![FrameSelfAttentionCache {
                tokens: vec![
                    Tensor::<1>::from_floats([frame as f32], &cpu_device()).reshape([1, 1, 1]),
                ],
            }],
        }
    }

    /// The frame a marked cache is of.
    fn mark(cache: &DenseFrameCache) -> usize {
        cache.sites[0].tokens[0].clone().into_scalar::<f32>() as usize
    }

    /// Upstream's frame lists, transcribed (`infer_video_depth_one`'s
    /// `frame_id_list`): the frames each frame attends to, for a window of
    /// `frames` and `gap`, over `count` frames.
    fn upstream_histories(
        frames: usize,
        gap: usize,
        count: usize,
    ) -> Vec<Vec<usize>> {
        let mut ids: Vec<usize> = Vec::new();
        let mut out = Vec::new();
        for id in 0..count {
            if id == 0 {
                out.push(Vec::new());
                ids.extend(vec![0; frames - 1]);
            } else {
                let n = ids.len();
                out.push(
                    ids[..2]
                        .iter()
                        .chain(&ids[n - (frames - 3)..])
                        .copied()
                        .collect(),
                );
            }
            ids.push(id);
            if id + frames > gap + 1 {
                ids.remove(1);
            }
        }
        out
    }

    /// The caches each frame attends to are upstream's, at Video Depth
    /// Anything's window and gap and at the tightest gap of a small window;
    /// the list holds at most `gap + 1`.
    #[test]
    fn test_the_schedule_is_upstreams() {
        for (frames, gap, count) in [(32, 41, 60), (5, 3, 12), (4, 6, 15)] {
            let config = VideoDepthStreamConfig::new().with_gap(gap);
            let mut caches = VideoDepthStreamCaches::try_new(frames, &config).unwrap();
            assert!(caches.is_empty());
            for (k, want) in upstream_histories(frames, gap, count)
                .into_iter()
                .enumerate()
            {
                let history: Vec<usize> = caches.history().into_iter().map(mark).collect();
                assert_eq!(history, want, "frames {frames}, gap {gap}: frame {k}");
                assert!(k == 0 || history.len() == frames - 1);
                caches.push(marked(k));
                assert!(caches.len() <= gap + 1);
            }
            assert_eq!(caches.frames_pushed(), count);
            assert_eq!(
                caches.len(),
                (gap + 1).max(frames - 1).min(frames + count - 1)
            );
        }
        // In steady state: the first frame, the frame `gap` back, the last
        // `frames - 3`.
        let steady = upstream_histories(32, 41, 60).pop().unwrap();
        let mut want = vec![0, 59 - 41];
        want.extend(59 - 29..59);
        assert_eq!(steady, want);
    }
}
