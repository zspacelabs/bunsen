/// Represents the configuration of a tone generator.
#[derive(Debug)]
pub enum ToneConfig {
    /// Tone configured by number of samples.
    Samples(usize),

    /// Tone configured by its duration at a sample rate.
    Duration {
        /// The duration of the tone in seconds.
        seconds: f32,

        /// The sample rate the duration is counted at, in Hz; the tone
        /// itself is built at 16 kHz.
        sample_rate: f32,
    },
}

impl ToneConfig {
    /// Returns the number of samples in the tone.
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        match self {
            ToneConfig::Samples(samples) => *samples,
            ToneConfig::Duration {
                seconds,
                sample_rate,
            } => (*seconds * *sample_rate) as usize,
        }
    }

    /// Returns the samples of the tone.
    pub fn build(&self) -> Vec<f32> {
        let samples = self.len();
        (0..samples)
            .map(|i| {
                let t = i as f32 / samples as f32;
                let s = 2.0 * core::f32::consts::PI * i as f32 / 16_000.0;
                (core::f32::consts::PI * t).sin()
                    * ((440.0 * s).sin() + 0.3 * (1_730.0 * s).sin())
                    * 0.4
            })
            .collect()
    }
}

/// `samples` of a `hz` tone at `sample_rate`, amplitude 0.3, under a
/// deterministic noise of amplitude 0.05: speech-like enough to exercise a
/// front end's every bin, and the same on every run.
pub fn noisy_tone(
    samples: usize,
    sample_rate: usize,
    hz: f32,
) -> Vec<f32> {
    (0..samples)
        .map(|n| {
            let t = n as f32 / sample_rate as f32;
            0.3 * (2.0 * core::f32::consts::PI * hz * t).sin()
                + 0.05 * (((n * 7919) % 1009) as f32 / 504.5 - 1.0)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::support::testing::assert_close_to_vec;

    /// The tone and its noise: bounded by their amplitudes, and the same on
    /// every call.
    #[test]
    fn test_noisy_tone() {
        let a = noisy_tone(1_000, 16_000, 300.0);
        assert_eq!(a.len(), 1_000);
        assert!(a.iter().all(|x| x.abs() <= 0.35), "{a:?}");
        assert_eq!(a, noisy_tone(1_000, 16_000, 300.0));
        // Sample 0: no tone, and the noise's `0 / 504.5 - 1`.
        assert_eq!(a[0], -0.05);
    }

    /// `ToneConfig::Duration` builds the same tone as `ToneConfig::Samples` of
    /// the matching length.
    #[test]
    fn test_duration() {
        let a = ToneConfig::Samples(32_000).build();
        let b = ToneConfig::Duration {
            seconds: 2.0,
            sample_rate: 16_000.0,
        }
        .build();

        assert_eq!(a.len(), 32_000);
        assert_close_to_vec(&a, &b, 0.001);
    }
}
