use clap::Parser;

use crate::speech::{
    SpeechCommandGroup,
    transcribe::{
        AsrFamily,
        Mode,
        presets,
        shell_line,
        whisper::WhisperFlags,
    },
};

/// `speech`'s commands alone, as `bunsen-tool speech` parses them.
#[derive(clap::Parser, Debug)]
struct Args {
    #[command(flatten)]
    speech: SpeechCommandGroup,
}

/// `argv` after `speech`, parsed.
fn parse(argv: &[&str]) -> Result<Args, clap::Error> {
    Args::try_parse_from([&["speech"], argv].concat())
}

const FAMILIES: [&str; 4] = ["parakeet", "qwen3-asr", "voxtral", "whisper"];

/// `transcribe` lists and runs each family's models under `--family`; the
/// family subgroups are gone.
#[test]
fn test_transcribe_families_parse() {
    parse(&["transcribe", "list"]).unwrap();
    for family in FAMILIES {
        parse(&["transcribe", "list", "--family", family]).unwrap();
        parse(&["transcribe", "run", "--family", family, "a.wav"]).unwrap();
        assert!(parse(&["transcribe", "family", family, "transcribe", "a.wav"]).is_err());
    }
    assert!(parse(&["transcribe", "list", "--family", "silero"]).is_err());
    // `--family` names the model in place of a preset's need.
    for flag in [
        &["--preset", "en"][..],
        &["--speech", "en"],
        &["--task", "translate"],
        &["--quality", "fast"],
        &["--language", "de"],
    ] {
        let argv = [
            &["transcribe", "run", "--family", "whisper"],
            flag,
            &["a.wav"],
        ]
        .concat();
        assert!(parse(&argv).is_err(), "{flag:?}");
    }
}

/// `diarize`'s commands: its presets and its outputs, one at a time.
#[test]
fn test_diarize_parses() {
    parse(&["diarize", "list"]).unwrap();
    parse(&[
        "diarize",
        "fetch",
        "nvidia/sortformer/nemotron-3-diarization",
    ])
    .unwrap();
    parse(&[
        "diarize",
        "run",
        "--preset",
        "very-low,dihard3",
        "--format",
        "rttm",
        "a.wav",
    ])
    .unwrap();
    // Its latency and post-processing are the model's presets, not flags.
    for flag in ["--latency", "--postprocess"] {
        assert!(
            parse(&["diarize", "run", flag, "low", "a.wav"]).is_err(),
            "{flag}"
        );
    }
    // `--format` is one form; the forms' old flags are gone.
    assert!(parse(&["diarize", "run", "--format", "yml", "a.wav"]).is_err());
    for flag in ["--rttm", "--json"] {
        assert!(parse(&["diarize", "run", flag, "a.wav"]).is_err(), "{flag}");
    }
    assert!(parse(&["diarize", "run"]).is_err());
    assert!(parse(&["diarize", "transcribe", "a.wav"]).is_err());
}

/// Every family diarizes: `--diarize` alone is the default model, and never
/// takes the file that follows it.
#[test]
fn test_every_family_diarizes() {
    for family in FAMILIES {
        let parsed = parse(&[
            "transcribe",
            "run",
            "--family",
            family,
            "--diarize",
            "a.wav",
        ])
        .unwrap();
        let debug = format!("{parsed:?}");
        assert!(
            debug.contains("nvidia/sortformer/nemotron-3-diarization"),
            "{debug}"
        );
        assert!(debug.contains("\"a.wav\""), "{debug}");
        parse(&[
            "transcribe",
            "run",
            "--family",
            family,
            "--diarize=nvidia/sortformer/nemotron-3-diarization[very-low]",
            "--format",
            "rttm",
            "a.wav",
        ])
        .unwrap();
        assert!(
            parse(&[
                "transcribe",
                "run",
                "--family",
                family,
                "--format",
                "rttm",
                "a.wav"
            ])
            .is_err(),
            "{family}: --format rttm without --diarize"
        );
        assert!(
            parse(&[
                "transcribe",
                "run",
                "--family",
                family,
                "--diarize",
                "--diarize-latency",
                "low",
                "a.wav"
            ])
            .is_err(),
            "{family}: --diarize-latency"
        );
    }
}

/// Whisper's own: its paths, a checkpoint path, and `inspect`; its
/// policy is the model's (`--model 'openai/whisper/tiny{timestamps: true}'`).
/// Its paths parse on any family's command, and are refused on another
/// family's model when it runs.
#[test]
fn test_whisper_flags() {
    parse(&[
        "transcribe",
        "run",
        "--family",
        "whisper",
        "--vocab",
        "v.tiktoken",
        "--upstream-cache-dir",
        "/tmp/w",
        "--model",
        "ckpt.pt",
        "a.wav",
    ])
    .unwrap();
    parse(&["transcribe", "inspect", "openai/whisper/tiny"]).unwrap();

    let none = WhisperFlags::default();
    let vocab = WhisperFlags {
        vocab: Some("v.tiktoken".into()),
        ..Default::default()
    };
    for family in AsrFamily::ALL {
        none.check_family(family).unwrap();
    }
    vocab.check_family(AsrFamily::Whisper).unwrap();
    let error = vocab.check_family(AsrFamily::Parakeet).unwrap_err();
    assert!(
        error.to_string().contains("--vocab is Whisper's"),
        "{error}"
    );
}

/// The policy flags are gone from every family: each family's policy is its
/// model's patch.
#[test]
fn test_policy_is_the_models() {
    for (family, flag) in [
        ("whisper", "--beam-size=1"),
        ("whisper", "--timestamps"),
        ("whisper", "--max-tokens=100"),
        ("whisper", "--prompt-carry=false"),
        ("whisper", "--fallback=false"),
        ("parakeet", "--window-seconds=20"),
        ("qwen3-asr", "--window-seconds=20"),
        ("voxtral", "--window-seconds=20"),
        ("voxtral", "--delay-ms=960"),
        ("parakeet", "--batch=2"),
    ] {
        assert!(
            parse(&["transcribe", "run", "--family", family, flag, "a.wav"]).is_err(),
            "{family} {flag}"
        );
    }
    parse(&[
        "transcribe",
        "run",
        "--family",
        "parakeet",
        "--model",
        "fermion/phonon-2{window_seconds: 20}",
        "a.wav",
    ])
    .unwrap();
}

/// `fetch` takes at least one name, of `--family` or the family that lists
/// it; every family takes an emission, and listens live under any.
#[test]
fn test_fetch_emission_and_live() {
    parse(&["transcribe", "fetch", "--verify", "a", "b"]).unwrap();
    assert!(parse(&["transcribe", "fetch"]).is_err());
    for family in FAMILIES {
        parse(&["transcribe", "fetch", "--family", family, "--verify", "a"]).unwrap();
        parse(&[
            "transcribe",
            "run",
            "--family",
            family,
            "--emission",
            "conservative",
            "a.wav",
        ])
        .unwrap();
        #[cfg(feature = "live")]
        parse(&[
            "transcribe",
            "live",
            "--family",
            family,
            "--emission",
            "drafting",
            "--chunk-ms",
            "100",
            "--seconds",
            "5",
        ])
        .unwrap();
    }
}

/// The presets' commands parse.
#[test]
fn test_presets_parse() {
    parse(&["transcribe", "run", "a.wav"]).unwrap();
    parse(&[
        "transcribe",
        "run",
        "--preset",
        "multi",
        "--language",
        "de",
        "--emission",
        "conservative",
        "--chunk-ms",
        "500",
        "--diarize",
        "--format",
        "json",
        "a.wav",
        "b.wav",
    ])
    .unwrap();
    assert!(parse(&["transcribe", "run"]).is_err());
    // The slots: the engine's model and the VAD.
    parse(&[
        "transcribe",
        "run",
        "--model",
        "fermion/phonon-1",
        "--vad",
        "silero/vad-16k[silero]",
        "a.wav",
    ])
    .unwrap();
    parse(&[
        "transcribe",
        "run",
        "--family",
        "whisper",
        "--vad",
        "silero/vad-16k[silero]",
        "a.wav",
    ])
    .unwrap();
    // `--opt` is gone: a model's settings are its expression's.
    assert!(parse(&["transcribe", "run", "--opt", "beam-size=1", "a.wav"]).is_err());
    #[cfg(feature = "live")]
    parse(&[
        "transcribe",
        "live",
        "--preset",
        "translate-en",
        "--model",
        "openai/whisper/small[translate]{timestamps: true}",
        "--seconds",
        "5",
    ])
    .unwrap();
    for argv in [
        &["presets"][..],
        &["presets", "list"],
        &["presets", "show"],
        &["presets", "show", "en", "multi"],
        &["presets", "fetch", "--verify", "en"],
        // Every command takes the logging flags.
        &["presets", "list", "-v", "--ts"],
        &["presets", "show", "-q", "en"],
        &["presets", "fetch", "-v", "en"],
    ] {
        parse(&[&["transcribe"], argv].concat()).unwrap();
    }
    assert!(parse(&["transcribe", "presets", "fetch"]).is_err());
    // `profiles` and `--profile` are gone, with no alias.
    assert!(parse(&["transcribe", "profiles"]).is_err());
    assert!(parse(&["transcribe", "run", "--profile", "en", "a.wav"]).is_err());
}

/// Each recipe's family command line, as `presets show` prints it, parses
/// as that command: `--family`'s.
#[test]
fn test_preset_command_lines_parse() {
    for preset in presets() {
        for mode in [Mode::Offline, Mode::Live] {
            #[cfg(not(feature = "live"))]
            if mode == Mode::Live {
                continue;
            }
            let resolved = preset.resolve(mode, None).unwrap();
            let mut line = resolved.command_line();
            if mode == Mode::Offline {
                line.push("a.wav".into());
            }
            // `bunsen-tool speech ...`: `speech`'s own parser takes `speech`
            // as the program name, so the line parses from its second word.
            assert_eq!(line[..3], ["bunsen-tool", "speech", "transcribe"]);
            let parsed = Args::try_parse_from(&line[1..])
                .unwrap_or_else(|e| panic!("{}: {e}", shell_line(&line)));
            let debug = format!("{parsed:?}");
            assert!(debug.contains("family: Some("), "{debug}");
        }
    }
}

/// `--format` is stdout's form without `--publish`: `--publish` alone takes
/// none, and the two together are refused.
#[test]
fn test_format_or_publish() {
    let publish = "[{type: stdout, format: jsonl}]";
    parse(&["transcribe", "run", "--publish", publish, "a.wav"]).unwrap();
    parse(&["transcribe", "live", "--format", "json"]).unwrap();
    assert!(
        parse(&[
            "transcribe",
            "run",
            "--publish",
            publish,
            "--format",
            "json",
            "a.wav"
        ])
        .is_err()
    );
}
