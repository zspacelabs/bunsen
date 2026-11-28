//! Testing support for TTS drivers: [`check_stream_is_synthesis`], the check
//! every engine's driver passes, that streaming a request is synthesizing it.

use crate::{
    kits::speech::tts::driver::{
        TtsChunkPolicy,
        TtsDriver,
        TtsEngine,
        TtsRequest,
        TtsSpeech,
    },
    support::testing::assert_close_to_vec,
};

/// Streams `request` through `driver`, in chunks as large as the driver
/// makes them and then one at a time, and checks each stream is the
/// synthesis: the same takes, and samples within `abs` of the synthesis's.
/// Returns the synthesis, for the caller's own checks.
///
/// # Panics
/// When a call fails, or a stream differs from the synthesis.
#[track_caller]
pub fn check_stream_is_synthesis<E: TtsEngine>(
    driver: &TtsDriver<E>,
    request: &TtsRequest,
    abs: f32,
) -> TtsSpeech {
    let whole = driver.synthesize(request).expect("the synthesis");
    for chunks in [TtsChunkPolicy::new(), TtsChunkPolicy::new().with_max(1)] {
        let mut stream = driver.stream(request, chunks).expect("the stream");
        let streamed = TtsSpeech::from_stream(&mut stream).expect("the streamed speech");
        assert_eq!(streamed.takes, whole.takes, "{chunks:?}: the takes");
        assert_close_to_vec(&streamed.samples, &whole.samples, abs);
    }
    whole
}
