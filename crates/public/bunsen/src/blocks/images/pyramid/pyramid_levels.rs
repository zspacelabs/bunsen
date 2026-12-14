use burn::prelude::Tensor;

/// Checks the pyramid `levels` a consumer is given against the channels it
/// takes, `in_channels`, one entry per level, finest first: always, that
/// there is one level per entry (a consumer indexes by level); in debug and
/// test builds, each level's channels. A release build leaves a channel
/// mismatch to the first conv that reads the level.
///
/// `owner` names the consumer in the panic message.
///
/// # Panics
///
/// On a level count other than `in_channels.len()`; in debug and test
/// builds, on a level whose channels differ from its entry's.
pub fn assert_pyramid_levels(
    owner: &str,
    levels: &[Tensor<4>],
    in_channels: &[usize],
) {
    assert_eq!(
        levels.len(),
        in_channels.len(),
        "{owner} takes {} levels",
        in_channels.len()
    );
    #[cfg(any(debug_assertions, test))]
    for (x, &channels) in levels.iter().zip(in_channels) {
        crate::contracts::assert_shape_contract!(
            ["batch", "channels", "height", "width"],
            &x.dims(),
            &[("channels", channels)]
        );
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;
    use crate::support::testing::cpu_device;

    /// Levels with the channels the consumer takes pass.
    #[test]
    fn test_matching_levels_pass() {
        let device = cpu_device();
        let levels = vec![
            Tensor::<4>::zeros([1, 4, 8, 8], &device),
            Tensor::<4>::zeros([1, 6, 4, 4], &device),
        ];
        assert_pyramid_levels("Consumer", &levels, &[4, 6]);
    }

    /// A level count other than the consumer's panics, naming it.
    #[test]
    #[should_panic(expected = "Consumer takes 2 levels")]
    fn test_a_level_count_mismatch_panics() {
        let device = cpu_device();
        let levels = vec![Tensor::<4>::zeros([1, 4, 8, 8], &device)];
        assert_pyramid_levels("Consumer", &levels, &[4, 6]);
    }

    /// In a test build, a level of other channels panics.
    #[test]
    #[should_panic]
    fn test_a_channel_mismatch_panics_under_test() {
        let device = cpu_device();
        let levels = vec![
            Tensor::<4>::zeros([1, 4, 8, 8], &device),
            Tensor::<4>::zeros([1, 5, 4, 4], &device),
        ];
        assert_pyramid_levels("Consumer", &levels, &[4, 6]);
    }
}
