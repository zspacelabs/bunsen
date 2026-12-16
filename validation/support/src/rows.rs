//! A row's name in a test path.

/// A model id's segment in a test path, and an image row's fixture name:
/// its last `/` part, `-` and `.` as `_` (`qwen3-0.6b` is `qwen3_0_6b`,
/// `timm/resnet50.a1_in1k` is `resnet50_a1_in1k`), and the `@` of a row at a
/// revision as `__` (`m-base@stage1-step1` is `m_base__stage1_step1`).
///
/// `cargo validate` selects a model's tests by it, so a crate's test path
/// for a row is this segment.
pub fn segment(model: &str) -> String {
    model
        .rsplit('/')
        .next()
        .unwrap_or(model)
        .replace('@', "__")
        .replace(['-', '.'], "_")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_segment() {
        assert_eq!(segment("qwen3-0.6b"), "qwen3_0_6b");
        assert_eq!(segment("openai/base"), "base");
        assert_eq!(
            segment("mistralai/voxtral-mini-4b-realtime-2602"),
            "voxtral_mini_4b_realtime_2602"
        );
        assert_eq!(segment("sortformer-v2.1"), "sortformer_v2_1");
        assert_eq!(segment("timm/resnet50.a1_in1k"), "resnet50_a1_in1k");
        assert_eq!(
            segment("olmicro-275m-base@stage1-step0100000"),
            "olmicro_275m_base__stage1_step0100000"
        );
    }
}
