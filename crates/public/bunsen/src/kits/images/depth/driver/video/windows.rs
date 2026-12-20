//! A clip's model inputs as windows, and the windowed run over them.

use alloc::{
    boxed::Box,
    collections::VecDeque,
    format,
    vec::Vec,
};

use burn::Tensor;
use num_traits::{
    AsPrimitive,
    Float,
};

use super::{
    VideoDepthConfig,
    VideoDepthStitcher,
};
use crate::{
    errors::{
        BunsenResult,
        ConstraintError,
    },
    kits::images::support::{
        source_map::SourceMap,
        transform::ImageGeometry,
    },
};

/// The owner of the driver's rules on its inputs, in their errors.
pub(super) const OWNER: &str = "try_estimate_video_depth";

/// A clip's inputs held to its first: each of its geometry's input size, and
/// of the first's geometry and size.
#[derive(Debug, Clone, Copy)]
pub(super) struct ClipInputCheck {
    owner: &'static str,
    first: Option<(ImageGeometry, [usize; 3])>,
}

impl ClipInputCheck {
    /// A check of a clip's inputs, `owner` the driver whose rule an error
    /// names.
    pub fn new(owner: &'static str) -> Self {
        Self { owner, first: None }
    }

    /// The clip's first input's geometry, once one is checked.
    pub fn geometry(&self) -> Option<ImageGeometry> {
        self.first.map(|(geometry, _)| geometry)
    }

    /// Checks the clip's input `index`, `[channels, height, width]`: of its
    /// geometry's input size, and of the first input's geometry and size
    /// (the first is the clip's).
    ///
    /// # Errors
    ///
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint) for an
    /// input not of its geometry's size, or of another geometry or size than
    /// the first.
    pub fn try_check(
        &mut self,
        index: usize,
        input: &Tensor<3>,
        geometry: ImageGeometry,
    ) -> BunsenResult<()> {
        let dims = input.dims();
        if dims[1..] != geometry.input {
            return Err(ConstraintError::custom(
                self.owner,
                format!("inputs[{index}]"),
                format!(
                    "an input of its geometry's size {:?}, not {:?}",
                    geometry.input,
                    &dims[1..]
                ),
            )
            .into());
        }
        let (first, first_dims) = *self.first.get_or_insert((geometry, dims));
        if (geometry, dims) != (first, first_dims) {
            return Err(ConstraintError::custom(
                self.owner,
                format!("inputs[{index}]"),
                format!(
                    "a clip's frames share one geometry and input size: frame 0's \
                     {first:?} ({first_dims:?}), not {geometry:?} ({dims:?})"
                ),
            )
            .into());
        }
        Ok(())
    }
}

/// One window of a clip: its `[frames, channels, height, width]` model
/// inputs, and the clip's geometry.
pub(super) struct VideoDepthWindow {
    /// The window's model inputs.
    pub images: Tensor<4>,

    /// Where each frame landed in its input: the clip's one geometry.
    pub geometry: ImageGeometry,
}

/// A clip's model inputs, read one at a time, as windows: the first window
/// the first `frames` frames, each later one the last's inputs at the
/// keyframes, then the next `step` frames; a window past the clip's end
/// filled with its last frame repeated. A window starts on each multiple of
/// `step` below the clip's length.
///
/// It holds one window's inputs at a time, and the keyframes' between
/// windows: never the clip.
pub(super) struct VideoDepthWindows<I> {
    inputs: I,
    frames: usize,
    keyframes: Vec<usize>,
    step: usize,
    keys: Vec<Tensor<3>>,
    last: Option<Tensor<3>>,
    check: ClipInputCheck,
    read: usize,
    ended: bool,
    windows: usize,
}

impl<I> VideoDepthWindows<I>
where
    I: Iterator<Item = BunsenResult<(Tensor<3>, ImageGeometry)>>,
{
    /// The windows of `inputs`, of `frames` each, by `config`'s schedule
    /// (validated for `frames`).
    pub fn new(
        inputs: I,
        frames: usize,
        config: &VideoDepthConfig,
    ) -> Self {
        Self {
            inputs,
            frames,
            keyframes: config.keyframes.clone(),
            step: config.step(frames),
            keys: Vec::new(),
            last: None,
            check: ClipInputCheck::new(OWNER),
            read: 0,
            ended: false,
            windows: 0,
        }
    }

    /// The clip's frames read so far: every frame of the windows made, but
    /// the fill.
    pub fn frames_read(&self) -> usize {
        self.read
    }

    /// The next window, or `None` once the clip has no frame from the next
    /// window's start on.
    ///
    /// # Errors
    ///
    /// An input's error; [`Constraint`](crate::errors::BunsenErrorCategory::Constraint)
    /// for a frame of another geometry, or another input size, than the
    /// clip's first frame's, or an input not of its geometry's size.
    pub fn try_next_window(&mut self) -> BunsenResult<Option<VideoDepthWindow>> {
        if self.windows > 0 && self.read <= self.windows * self.step {
            return Ok(None);
        }
        let mut window = core::mem::take(&mut self.keys);
        while window.len() < self.frames {
            match self.try_read()? {
                Some(input) => window.push(input),
                None => match &self.last {
                    Some(last) => window.push(last.clone()),
                    None => return Ok(None),
                },
            }
        }
        self.keys = self.keyframes.iter().map(|&k| window[k].clone()).collect();
        self.windows += 1;
        let geometry = self.check.geometry().expect("a window holds a frame");
        Ok(Some(VideoDepthWindow {
            images: Tensor::stack(window, 0),
            geometry,
        }))
    }

    /// The clip's next input, checked against its first; `None` at its end.
    fn try_read(&mut self) -> BunsenResult<Option<Tensor<3>>> {
        if self.ended {
            return Ok(None);
        }
        let Some(item) = self.inputs.next() else {
            self.ended = true;
            return Ok(None);
        };
        let (input, geometry) = item?;
        self.check.try_check(self.read, &input, geometry)?;
        self.read += 1;
        self.last = Some(input.clone());
        Ok(Some(input))
    }
}

/// A window's depth maps from its inputs: one per frame, in order, at the
/// source's size.
pub(super) type VideoDepthWindowRun<'a, T> =
    dyn FnMut(VideoDepthWindow) -> BunsenResult<Vec<SourceMap<T>>> + 'a;

/// The windowed run: a clip's windows through `run`, stitched, each frame's
/// depth yielded once it is final, the fill dropped. It reads a window's
/// frames only when the frames before them are all yielded.
///
/// After an error (an input's, a window's run, the stitching), it ends.
pub(super) struct VideoDepthRun<'a, I, T> {
    windows: VideoDepthWindows<I>,
    run: Box<VideoDepthWindowRun<'a, T>>,
    stitcher: VideoDepthStitcher<T>,
    ready: VecDeque<SourceMap<T>>,
    next: usize,
    done: bool,
}

impl<'a, I, T> VideoDepthRun<'a, I, T>
where
    I: Iterator<Item = BunsenResult<(Tensor<3>, ImageGeometry)>>,
    T: Float + AsPrimitive<f64>,
    f64: AsPrimitive<T>,
{
    /// The run of `windows` through `run`, stitched by `stitcher`.
    pub fn new(
        windows: VideoDepthWindows<I>,
        run: Box<VideoDepthWindowRun<'a, T>>,
        stitcher: VideoDepthStitcher<T>,
    ) -> Self {
        Self {
            windows,
            run,
            stitcher,
            ready: VecDeque::new(),
            next: 0,
            done: false,
        }
    }

    /// The clip's frames read so far, the fill aside.
    pub fn frames_read(&self) -> usize {
        self.windows.frames_read()
    }

    /// Runs the next window, queueing its final frames; at the clip's end,
    /// queues the stitcher's tail.
    fn try_advance(&mut self) -> BunsenResult<()> {
        let finals = match self.windows.try_next_window()? {
            Some(window) => {
                let maps = (self.run)(window)?;
                self.stitcher.try_push_window(maps)?
            }
            None => {
                self.done = true;
                self.stitcher.take_tail()
            }
        };
        // A frame past the clip's last read is the fill's.
        for map in finals {
            if self.next < self.windows.frames_read() {
                self.ready.push_back(map);
            }
            self.next += 1;
        }
        Ok(())
    }
}

impl<I, T> Iterator for VideoDepthRun<'_, I, T>
where
    I: Iterator<Item = BunsenResult<(Tensor<3>, ImageGeometry)>>,
    T: Float + AsPrimitive<f64>,
    f64: AsPrimitive<T>,
{
    type Item = BunsenResult<SourceMap<T>>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(map) = self.ready.pop_front() {
                return Some(Ok(map));
            }
            if self.done {
                return None;
            }
            if let Err(e) = self.try_advance() {
                self.done = true;
                return Some(Err(e));
            }
        }
    }
}
