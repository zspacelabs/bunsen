//! [`VideoDepthTask`], `video depth`'s task.

use bunsen_app::choose::ModelExample;

use crate::images::{
    ImageTask,
    ImagesTaskKind,
};

/// `video depth`: the depth kits' builds, chosen as `images depth` chooses
/// them, a video depth model by default
/// ([`ImageTask::VideoDepth`]). A build of single images is refused when it
/// loads.
#[derive(Debug)]
pub struct VideoDepthTask;

impl ImagesTaskKind for VideoDepthTask {
    const COMMAND: &'static str = "video depth";
    const EXAMPLES: &'static [ModelExample] = &[
        ModelExample {
            model: "video-depth-anything-small",
            what: "Video Depth Anything Small, relative depth over clips of 32 frames",
        },
        ModelExample {
            model: "metric-video-depth-anything-small",
            what: "its metric fine-tune, depth in metres",
        },
    ];
    const TASK: ImageTask = ImageTask::VideoDepth;
}

#[cfg(test)]
mod tests {
    use bunsen::kits::images::depth::depth_anything::pretrained::DEFAULT_VIDEO_DEPTH_ANYTHING_MODEL;

    use super::*;
    use crate::{
        images::ImagesDepthTask,
        support::ModelTask,
    };

    /// The menu is `images depth`'s builds under `video depth`, and nothing
    /// named chooses Video Depth Anything Small.
    #[test]
    fn test_the_default_is_a_video_model() {
        let menu = VideoDepthTask::menu(None).unwrap();
        assert_eq!(menu.command, "video depth");
        assert_eq!(menu.default, DEFAULT_VIDEO_DEPTH_ANYTHING_MODEL);
        assert_eq!(
            menu.universe(),
            ImagesDepthTask::menu(None).unwrap().universe()
        );
        let choice = VideoDepthTask::choose(None, &[], &Default::default(), None).unwrap();
        assert_eq!(choice.spec(), DEFAULT_VIDEO_DEPTH_ANYTHING_MODEL);
        assert_eq!(choice.kind, "depth_anything");
    }
}
