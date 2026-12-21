//! `bunsen-tool`: bunsen's models on the command line, a command group per
//! kit area: `bunsen-tool images` runs the image tasks, and `bunsen-tool
//! video` those over a video's frames; `bunsen-tool language`
//! chats, continues a text with a base model, and answers typed questions
//! about a context; `bunsen-tool speech` transcribes, says who spoke when, and
//! speaks a text. Beside them, the utilities: `bunsen-tool text` normalizes
//! text on its own; `bunsen-tool cache <path|list|clear>` manages the weights
//! cache every command loads through; `bunsen-tool summary` lists the builds
//! it runs, in brief; `bunsen-tool devices` lists the backends and their
//! devices; `bunsen-tool catalog` imports build catalogs, and dumps, browses,
//! resolves and selects over them.

use std::process::ExitCode;

use bunsen::errors::BunsenResult;
use bunsen_app::{
    cache::CacheCommand,
    catalog::{
        CatalogCommand,
        CatalogExtArgs,
    },
    error_exit::{
        ErrorExit,
        ReportArgs,
        verbose_in,
    },
};
#[cfg(feature = "speech")]
use bunsen_tool::speech;
use bunsen_tool::{
    devices::DevicesCommand,
    images::ImagesCommandGroup,
    language::LanguageCommandGroup,
    summary::SummaryCommand,
    text::TextCommandGroup,
    video::VideoCommandGroup,
};
use clap::{
    CommandFactory,
    FromArgMatches,
    Parser,
};

/// bunsen's models on the command line.
///
/// A command group per kit area: `bunsen-tool images` classifies images,
/// computes their features, finds the objects in them, labels their pixels and
/// estimates their depth; `bunsen-tool video` estimates the depth of a
/// video's frames, or shows a camera's as it captures; `bunsen-tool language`
/// chats with a Qwen3, Qwen3.5, Gemma, Llama, Llama 3.2 Vision (text only),
/// nanochat or `OLMoE` checkpoint,
/// continues a text with a base model, and answers typed questions about a
/// context with a Laya decision model; `bunsen-tool speech` transcribes speech,
/// by preset or by model family, says who spoke when, and speaks a text with
/// ZONOS3-Mini or Qwen3-TTS. Beside them, the utilities: `bunsen-tool text`
/// normalizes text on its own; `bunsen-tool cache` manages the weights cache
/// every command loads through; `bunsen-tool summary` lists the builds it runs,
/// in brief; `bunsen-tool devices` lists the backends and their devices;
/// `bunsen-tool catalog` browses, resolves and selects over the model catalog.
///
/// `--catalog-ext-path` and `--catalog-ext-yaml`, before the command, extend
/// the catalog every command reads: a model outside the built-in catalog is a
/// build of an extension.
///
/// A failure prints a brief report: what failed, what the command was doing,
/// the causes and any advice. A bug, or any failure under `-v` (before the
/// command, or a command's own), prints the full report, with the source
/// locations. The exit code is sysexits-style: 64 a bad flag value, 65 bad
/// data, 66 a name or file that is not there, 69 unsupported, 70 a bug, 71 a
/// host failure, 75 a temporary failure, 78 a setting refuses it.
#[derive(Parser, Debug)]
#[command(author, version)]
struct Args {
    #[command(flatten)]
    catalog_ext: CatalogExtArgs,

    #[command(flatten)]
    report: ReportArgs,

    #[clap(subcommand)]
    command: Command,
}

#[derive(clap::Subcommand, Debug)]
enum Command {
    /// Images: classification, features, objects, pixel classes and depth.
    ///
    /// One command group per task: top classes (`images classify`), pooled
    /// features (`images embed`), objects (`images detect`), a class per pixel
    /// (`images segment`) and a depth per pixel (`images depth`), each with
    /// its checkpoints.
    Images(ImagesCommandGroup),

    /// Video: depth over a video's frames.
    ///
    /// One command group per task over a video's frames: a depth per pixel of
    /// each frame, consistent from frame to frame, of a saved video or a live
    /// camera (`video depth`).
    Video(VideoCommandGroup),

    /// Language models: chat, text continuation and typed decisions.
    ///
    /// One command group per task: a chat (`language chat`), a text continued
    /// by a base model (`language generate`), and typed questions about a
    /// context answered by a Laya decision model (`language decide`), each with
    /// its checkpoints.
    Language(Box<LanguageCommandGroup>),

    /// Speech: to text, who spoke when, and from text.
    ///
    /// One command group per task: speech to text, by a preset or a family's
    /// model (`speech transcribe`), who spoke when (`speech diarize`), and text
    /// to speech with ZONOS3-Mini or Qwen3-TTS (`speech speak`), each with its
    /// models.
    #[cfg(feature = "speech")]
    Speech(Box<speech::SpeechCommandGroup>),

    /// Text normalization on its own: what TTS speaks and WER compares.
    ///
    /// A text through normalizers in order, to stdout (`text normalize`), and
    /// the normalizers this build has (`text normalizers`).
    Text(TextCommandGroup),

    /// The weights cache every command loads through.
    ///
    /// Where it is, what it holds (each file under its resource's full name:
    /// `qwen/qwen3/qwen3-0.6b/checkpoint`), and clearing it by name (`qwen`,
    /// `openai/whisper`).
    Cache(CacheCommand),

    /// The model catalog: browse it, resolve builds, select them.
    ///
    /// bunsen's built-in catalog, with any `--catalog-ext-path` and
    /// `--catalog-ext-yaml` extensions imported over it, as every command
    /// reads it: the state as a directory view (`tree`), each catalog as
    /// written (`dump`), one entry (`show`), a resolved build (`resolve`), and
    /// selection pipelines, each stage explained (`select`).
    Catalog(CatalogCommand),

    /// The builds this binary runs, in brief: by command, contract and
    /// publisher.
    ///
    /// One section per command that runs builds (`asr`, `tts`, `chat`,
    /// `generate`, `decide`, and `images classify`, `detect`, `segment` and
    /// `depth`); in each, the builds by contract, then by publisher, each by
    /// its full name with its size, dtypes, preset axes (the default starred)
    /// and aliases, and its description wrapped below it.
    Summary(SummaryCommand),

    /// The backends this build can run on and their default devices, as YAML or
    /// JSON.
    ///
    /// Each backend's default device, and what the device does with each float
    /// dtype (store, compute, accelerate); with `--audio`, the host's audio
    /// inputs and outputs instead.
    Devices(DevicesCommand),
}

/// Runs the command; a failure is printed as its report, brief unless it is
/// a bug or `-v` asks for the full one, with the names nearest a name a table
/// does not have as help, and the process exits with the error's code
/// ([`ErrorExit`]).
fn main() -> ExitCode {
    // A load keeps the converted copy of the weights it read, and uses it
    // next time, unless `--converted-weights false`.
    let matches = bunsen_app::cache::converted_weights_by_default(Args::command()).get_matches();
    let args = match Args::from_arg_matches(&matches) {
        Ok(args) => args,
        Err(error) => error.exit(),
    };
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => ErrorExit::new(error, verbose_in(&matches)).print(),
    }
}

/// Runs the command `args`.
fn run(args: &Args) -> BunsenResult<()> {
    bunsen_app::logging::add_target_prefix(env!("CARGO_CRATE_NAME"));
    // Before anything reads the catalog: every load sees the extensions.
    args.catalog_ext.install()?;
    match &args.command {
        Command::Images(cmd) => cmd.run(),
        Command::Video(cmd) => cmd.run(),
        Command::Language(cmd) => cmd.run(),
        #[cfg(feature = "speech")]
        Command::Speech(cmd) => cmd.run(),
        Command::Text(cmd) => cmd.run(),
        Command::Cache(cmd) => cmd.run(),
        Command::Catalog(cmd) => cmd.run(bunsen::data::catalog::process_stack()?),
        Command::Summary(cmd) => cmd.run(),
        Command::Devices(cmd) => cmd.run(),
    }
}

#[cfg(test)]
mod tests {
    use bunsen::support::testing::expect_variant;

    use super::*;

    /// The flags of every subcommand are well formed.
    #[test]
    fn test_cli_is_well_formed() {
        Args::command().debug_assert();
    }

    /// `language`'s commands parse: `decide`'s, `generate`'s and `chat`'s;
    /// the old top-level commands are gone.
    #[test]
    fn test_language_parses() {
        for argv in [
            &[
                "bunsen-tool",
                "language",
                "decide",
                "run",
                "--model",
                "laya-multilingual",
                "--format",
                "json",
                "req.yml",
            ][..],
            &["bunsen-tool", "language", "decide", "run"],
            &["bunsen-tool", "language", "decide", "list", "--urls"],
            &["bunsen-tool", "language", "decide", "fetch", "laya"],
            &["bunsen-tool", "language", "generate", "run", "Once"],
            &[
                "bunsen-tool",
                "language",
                "generate",
                "run",
                "--family",
                "llama",
                "Once",
            ],
            &[
                "bunsen-tool",
                "language",
                "generate",
                "list",
                "--family",
                "olmo",
            ],
            &[
                "bunsen-tool",
                "language",
                "generate",
                "fetch",
                "olmicro-275m-base",
            ],
            &["bunsen-tool", "language", "chat", "run", "hi"],
            &[
                "bunsen-tool",
                "language",
                "chat",
                "list",
                "--family",
                "qwen3",
            ],
        ] {
            Args::try_parse_from(argv).unwrap_or_else(|e| panic!("{argv:?}: {e}"));
        }
        for old in ["decide", "generate", "chat"] {
            assert!(
                Args::try_parse_from(["bunsen-tool", old, "list"]).is_err(),
                "{old}"
            );
        }
    }

    /// `images classify`'s and `images embed`'s commands parse; the old
    /// top-level commands are gone.
    #[test]
    fn test_classify_and_embed_parse() {
        for argv in [
            &[
                "bunsen-tool",
                "images",
                "classify",
                "run",
                "--model",
                "torchvision/resnet50",
                "-k",
                "3",
                "--format",
                "json",
                "cat.jpg",
                "dog.png",
            ][..],
            &["bunsen-tool", "images", "classify", "run", "cat.jpg"],
            &["bunsen-tool", "images", "classify", "list", "--urls"],
            &[
                "bunsen-tool",
                "images",
                "classify",
                "fetch",
                "timm/resnet50.a1_in1k",
            ],
            &[
                "bunsen-tool",
                "images",
                "embed",
                "run",
                "-o",
                "f.safetensors",
                "cat.jpg",
            ],
        ] {
            Args::try_parse_from(argv).unwrap_or_else(|e| panic!("{argv:?}: {e}"));
        }
        // The image files are checked when the run starts, after `--model list`
        // and `--select-help`, which need none.
        Args::try_parse_from([
            "bunsen-tool",
            "images",
            "classify",
            "run",
            "--model",
            "list",
        ])
        .unwrap();
        for top in ["classify", "embed", "detect", "segment", "depth"] {
            assert!(Args::try_parse_from(["bunsen-tool", top, "run", "cat.jpg"]).is_err());
        }
    }

    /// The dense image tasks' commands parse: each one's run (with its own
    /// flags, bare, and `--model list` with no image), `list --urls` and
    /// `fetch`; each output file flag needs its directory and the directory
    /// its files.
    #[test]
    fn test_dense_tasks_parse() {
        // (task, a run's own flags, a fetched model, flags refused alone)
        let tasks: [(&str, &[&str], &str, &[&[&str]]); 3] = [
            (
                "detect",
                &[
                    "--model",
                    "ultralytics/yolov8s",
                    "--confidence",
                    "0.5",
                    "--overlap",
                    "0.6",
                    "--max-detections",
                    "10",
                    "--mode",
                    "suppression",
                ],
                "ultralytics/yolov8n",
                &[
                    &["--masks", "pngs"],
                    &["--masks", "label-map"],
                    &["--mask-dir", "out"],
                ],
            ),
            (
                "segment",
                &[
                    "--model",
                    "ultralytics/yolo26s-sem",
                    "--maps",
                    "index,overlay",
                    "--map-dir",
                    "out",
                ],
                "ultralytics/yolo26n-sem",
                &[&["--maps", "color"], &["--map-dir", "out"]],
            ),
            (
                "depth",
                &[
                    "--model",
                    "ultralytics/yolo26s-depth",
                    "--maps",
                    "png16,raw,color",
                    "--map-dir",
                    "out",
                ],
                "ultralytics/yolo26n-depth",
                &[&["--maps", "color"], &["--map-dir", "out"]],
            ),
        ];
        let parse = |argv: Vec<&str>| Args::try_parse_from(argv);
        for (task, flags, model, refused) in tasks {
            let head = vec!["bunsen-tool", "images", task];
            for argv in [
                [
                    &head[..],
                    &["run"],
                    flags,
                    &["--format", "json", "a.jpg", "b.png"],
                ]
                .concat(),
                [&head[..], &["run", "a.jpg"]].concat(),
                [&head[..], &["list", "--urls"]].concat(),
                [&head[..], &["fetch", model]].concat(),
            ] {
                parse(argv.clone()).unwrap_or_else(|e| panic!("{argv:?}: {e}"));
            }
            parse([&head[..], &["run", "--model", "list"]].concat()).unwrap();
            for alone in refused {
                let argv = [&head[..], &["run"], alone, &["a.jpg"]].concat();
                assert!(parse(argv).is_err(), "{task} {alone:?}");
            }
        }
        // A detector's segmentation masks: a label map in a directory, or
        // polygons, which need none.
        for argv in [
            &[
                "--model",
                "ultralytics/yolo26n-seg",
                "--masks",
                "label-map",
                "--mask-dir",
                "out",
            ][..],
            &["--masks", "polygons"],
        ] {
            let argv = [
                &["bunsen-tool", "images", "detect", "run"],
                argv,
                &["bus.jpg"],
            ]
            .concat();
            parse(argv.clone()).unwrap_or_else(|e| panic!("{argv:?}: {e}"));
        }
    }

    /// `video depth run` parses: frames as a directory or files, its mode,
    /// frame chunk and map files; `--maps` and `--map-dir` need each other, a
    /// frame chunk is at least 1, and a mode is one of the two.
    #[test]
    fn test_video_depth_parses() {
        let head = ["bunsen-tool", "video", "depth", "run"];
        let parse = |rest: &[&str]| Args::try_parse_from([&head[..], rest].concat());
        for rest in [
            &["frames/"][..],
            &["a.png", "b.png", "c.png"],
            &[
                "--model",
                "video-depth-anything-small",
                "--mode",
                "streaming",
                "--frame-chunk",
                "8",
                "--maps",
                "png16,raw,color",
                "--map-dir",
                "out",
                "--format",
                "json",
                "frames/",
            ],
            &["--mode", "windowed", "frames/"],
            &["--model", "list"],
        ] {
            parse(rest).unwrap_or_else(|e| panic!("{rest:?}: {e}"));
        }
        for refused in [
            &["--maps", "png16", "frames/"][..],
            &["--map-dir", "out", "frames/"],
            &["--frame-chunk", "0", "frames/"],
            &["--mode", "live", "frames/"],
        ] {
            assert!(parse(refused).is_err(), "{refused:?}");
        }
        for gone in [
            &["bunsen-tool", "images", "depth", "video", "frames/"][..],
            &["bunsen-tool", "video", "run", "frames/"],
        ] {
            assert!(Args::try_parse_from(gone).is_err(), "{gone:?}");
        }
    }

    /// `video depth live` parses in every build, whatever its features (a
    /// build without them refuses it when it runs): the camera, its rate and
    /// size, the mode, the view and the frame chunk; it takes no frames.
    #[test]
    fn test_video_depth_live_parses() {
        let head = ["bunsen-tool", "video", "depth", "live"];
        let parse = |rest: &[&str]| Args::try_parse_from([&head[..], rest].concat());
        for rest in [
            &[][..],
            &[
                "--model",
                "video-depth-anything-small",
                "--camera",
                "/dev/video0",
                "--fps",
                "15",
                "--size",
                "640x480",
                "--mode",
                "windowed",
                "--view",
                "depth",
                "--frame-chunk",
                "8",
                "-v",
            ],
            &["--mode", "streaming", "--view", "dual"],
            &["--model", "list"],
        ] {
            parse(rest).unwrap_or_else(|e| panic!("{rest:?}: {e}"));
        }
        for refused in [
            &["frames/"][..],
            &["--view", "both"],
            &["--fps", "0"],
            &["--size", "640"],
            &["--maps", "color"],
        ] {
            assert!(parse(refused).is_err(), "{refused:?}");
        }
    }

    /// `speech speak`'s commands parse, and `speech transcribe`'s and
    /// `speech diarize`'s list; the old top-level commands are gone.
    #[cfg(feature = "speech")]
    #[test]
    fn test_speech_parses() {
        for argv in [
            &[
                "bunsen-tool",
                "speech",
                "speak",
                "run",
                "--voice",
                "Cillian",
                "--seed",
                "7",
                "-o",
                "out.wav",
                "Hello",
                "there.",
            ][..],
            &["bunsen-tool", "speech", "speak", "run", "--out", "out.wav"],
            &["bunsen-tool", "speech", "speak", "list", "--urls"],
            &["bunsen-tool", "speech", "speak", "voices"],
            &["bunsen-tool", "speech", "speak", "run", "--play", "hi"],
            &["bunsen-tool", "speech", "speak", "fetch", "zonos3-mini"],
            &[
                "bunsen-tool",
                "speech",
                "speak",
                "list",
                "--family",
                "qwen3-tts",
            ],
            &["bunsen-tool", "speech", "transcribe", "list"],
            &["bunsen-tool", "speech", "diarize", "list"],
        ] {
            Args::try_parse_from(argv).unwrap_or_else(|e| panic!("{argv:?}: {e}"));
        }
        for old in ["asr", "tts"] {
            assert!(
                Args::try_parse_from(["bunsen-tool", old, "list"]).is_err(),
                "{old}"
            );
        }
        // The flags `devices --audio`, `--format` and the prompt's removal
        // replaced.
        for gone in [
            &["bunsen-tool", "speech", "speak", "voices", "--yes"][..],
            &[
                "bunsen-tool",
                "speech",
                "speak",
                "run",
                "--list-output-devices",
            ],
            &[
                "bunsen-tool",
                "speech",
                "transcribe",
                "live",
                "--list-devices",
            ],
            &[
                "bunsen-tool",
                "speech",
                "transcribe",
                "run",
                "--json",
                "a.wav",
            ],
        ] {
            assert!(Args::try_parse_from(gone).is_err(), "{gone:?}");
        }
        #[cfg(feature = "live")]
        Args::try_parse_from(["bunsen-tool", "devices", "--audio"]).unwrap();
    }

    /// `-v` before the command, or a command's own (its log levels'), asks
    /// for the full report; neither, the brief one.
    #[test]
    fn test_verbose_flags() {
        let verbose = |argv: &[&str]| {
            let matches = Args::command()
                .try_get_matches_from(argv)
                .unwrap_or_else(|e| panic!("{argv:?}: {e}"));
            verbose_in(&matches)
        };
        assert!(!verbose(&["bunsen-tool", "cache", "path"]));
        assert!(verbose(&["bunsen-tool", "-v", "cache", "path"]));
        assert!(verbose(&["bunsen-tool", "--verbose", "catalog", "tree"]));
        assert!(!verbose(&["bunsen-tool", "language", "chat", "list"]));
        assert!(verbose(&["bunsen-tool", "language", "chat", "list", "-v"]));
    }

    /// The weights cache's commands parse.
    #[test]
    fn test_cache_parses() {
        for action in [
            &["path"][..],
            &["list", "whisper"],
            &["clear", "qwen3-asr/fermion", "--yes"],
        ] {
            let mut argv = vec!["bunsen-tool", "cache", "--cache-dir", "/tmp/c"];
            argv.extend_from_slice(action);
            Args::try_parse_from(argv).unwrap();
        }
    }

    /// Every command's and argument's short help is one summary of at most
    /// [`SUMMARY`] characters: clap's derive takes a doc comment's first
    /// paragraph, up to its first blank line, as the short help (`-h`, and
    /// the command and flag lists), and the whole comment as the long help
    /// (`--help`).
    #[test]
    fn test_help_summaries_are_short() {
        const SUMMARY: usize = 80;
        fn walk(
            command: &clap::Command,
            path: &str,
            long: &mut Vec<String>,
        ) {
            let path = format!("{path} {}", command.get_name()).trim().to_string();
            let mut check = |what: String, text: String| {
                if text.chars().count() > SUMMARY {
                    long.push(format!("{what} ({}): {text}", text.chars().count()));
                }
            };
            if let Some(about) = command.get_about() {
                check(path.clone(), about.to_string());
            }
            for arg in command.get_arguments() {
                if let Some(help) = arg.get_help() {
                    check(format!("{path} {}", arg.get_id()), help.to_string());
                }
            }
            for sub in command.get_subcommands() {
                walk(sub, &path, long);
            }
        }
        let mut long = Vec::new();
        walk(&Args::command(), "", &mut long);
        long.sort();
        long.dedup();
        assert!(
            long.is_empty(),
            "{} long summaries:\n{}",
            long.len(),
            long.join("\n")
        );
    }

    /// `catalog` runs over the built-in catalog.
    #[test]
    fn test_catalog_runs_over_the_builtin_catalog() {
        let argv = [
            "bunsen-tool".to_string(),
            "catalog".into(),
            "select".into(),
            "qwen3".into(),
            "--off".into(),
            "thinking".into(),
            "--select".into(),
            "[{order: {desc: parameters}}, {limit: 1}]".into(),
        ];
        let matches = Args::command().try_get_matches_from(argv).unwrap();
        let args = Args::from_arg_matches(&matches).unwrap();
        expect_variant!(let Command::Catalog(cmd) = &args.command, "the catalog command");
        let mut out = String::new();
        cmd.run_into(bunsen::data::catalog::builtin_stack().unwrap(), &mut out)
            .unwrap();
        let results: Vec<&str> = out.lines().filter(|l| l.starts_with("- name:")).collect();
        assert_eq!(
            results,
            ["- name: qwen/qwen3/qwen3-coder-480b-a35b-instruct"],
            "{out}"
        );
    }
}
