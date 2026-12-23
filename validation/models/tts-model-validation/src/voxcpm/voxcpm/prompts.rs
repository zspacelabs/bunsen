//! bunsen's prompt layout over the release's tokenizer against caramel.py's
//! ids, without the weights.

use std::path::PathBuf;

use bunsen::{
    data::resources::ResourceSet,
    kits::speech::tts::voxcpm::{
        VoxCpmPromptConfig,
        pretrained::{
            TOKENIZER,
            default_caramel_factory,
        },
    },
};

use super::*;
use crate::voxcpm::voxcpm::fixtures::{
    PROMPT_CASES,
    PROMPTS,
};

/// The release's tokenizer, from the weights cache, without its weights.
fn release_tokenizer() -> PathBuf {
    let (_, pretrained) = default_caramel_factory()
        .lookup(MODEL)
        .unwrap_or_else(|e| panic!("{MODEL}: {e}"));
    let mut map = ResourceSet::new(pretrained.resource_set().name.clone());
    map.insert(pretrained.resource_set().get(TOKENIZER).unwrap().clone());
    let loaded = weights_cache()
        .load(&map)
        .unwrap_or_else(|e| panic!("{MODEL}: {e}"));
    loaded.try_path(TOKENIZER).unwrap().to_path_buf()
}

mod caramel_2 {
    use super::*;

    /// Each case's ids, the BOS, the tone's instruction in parentheses, the
    /// text split at the pause tags, then the audio start, are
    /// `CaramelTokenizer.encode`'s; a release tone is its instruction, any
    /// other tone free text.
    #[test]
    fn prompts() {
        let tokenizer = BunsenTokenizer::from_file(&release_tokenizer()).unwrap();
        let prompt = VoxCpmPromptConfig::caramel();
        let fixture = FixtureFile::load(PROMPTS);
        for case in PROMPT_CASES {
            let facts = fixture.prompt(case);
            let instruction = facts
                .tone
                .as_deref()
                .map(|tone| caramel_tone(tone).unwrap_or(tone));
            let ids = prompt.ids(&tokenizer, &facts.text, instruction).unwrap();
            assert_eq!(ids, fixture.ints(&format!("{case}.ids")), "{case}");
        }
    }
}
