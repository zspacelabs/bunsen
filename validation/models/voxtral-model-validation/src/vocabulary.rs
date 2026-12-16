//! bunsen's tekken vocabulary and transcript parser on `transformers`'
//! decodes: the published `tekken.json`, no model.

use bunsen::kits::{
    speech::asr::voxtral::{
        VoxtralTokenLayoutConfig,
        VoxtralTranscript,
        interop::mistral_common::voxtral_token_layout_config,
    },
    support::mistral_common::interop::TekkenMirror,
};

use super::*;

/// The published row's `tekken.json`, fetched into the weights cache alone.
fn tekken_json() -> String {
    use bunsen::{
        data::resources::ResourceSet,
        kits::speech::asr::voxtral::pretrained::{
            DEFAULT_VOXTRAL_MODEL,
            VOCABULARY,
            default_voxtral_factory,
        },
    };
    let (_, row) = default_voxtral_factory()
        .expect("the voxtral factory")
        .lookup(DEFAULT_VOXTRAL_MODEL)
        .expect("the published row");
    let mut map = ResourceSet::new(row.resource_set().name.clone());
    map.insert(
        row.resource_set()
            .try_get(VOCABULARY)
            .expect("its vocabulary")
            .clone(),
    );
    let loaded = weights_cache().load(&map).expect("fetch tekken.json");
    let path = loaded.try_path(VOCABULARY).expect("the fetched file");
    std::fs::read_to_string(path).expect("read tekken.json")
}

mod voxtral_mini_4b_realtime_2602 {
    use super::*;

    /// The published `tekken.json` lays the stream out as the processor did,
    /// and the ids `transformers` decoded read back as its text.
    #[test]
    fn transcripts_read_as_transformers_text() {
        let json = tekken_json();
        let vocab = TekkenMirror::from_json(&json)
            .and_then(|m| m.tekken_vocabulary())
            .unwrap();
        assert_eq!(vocab.vocab_size(), 131_072);
        assert_eq!(vocab.special_id("[STREAMING_PAD]"), Some(32));
        let layout = voxtral_token_layout_config(&TekkenMirror::from_json(&json).unwrap())
            .unwrap()
            .init();
        assert_eq!(layout.config(), &VoxtralTokenLayoutConfig::new());
        for window in speech_reference().windows {
            assert_eq!(layout.prompt(), window.prompt_ids);
            let transcript = VoxtralTranscript::parse(window.ids, &layout, &vocab).unwrap();
            assert_eq!(transcript.text, window.text.trim());
            assert!(!transcript.words.is_empty());
        }
    }
}
