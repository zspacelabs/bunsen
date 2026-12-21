use clap::Parser;

use super::command_group::LanguageChatSubCommand;

/// `chat`'s commands alone, as `bunsen-tool language chat` parses them.
#[derive(clap::Parser, Debug)]
struct Args {
    #[clap(subcommand)]
    command: LanguageChatSubCommand,
}

/// Every command takes `--family`, and the thinking flags, which choose
/// among the builds that offer the presets; the family subgroups are gone.
#[test]
fn test_family_and_thinking_flags() {
    let parse = |args: &[&str]| Args::try_parse_from([&["chat"], args].concat());
    assert!(parse(&["run", "--think", "hi"]).is_ok());
    assert!(parse(&["run", "--family", "qwen3", "--no-think", "hi"]).is_ok());
    assert!(parse(&["run", "--family", "qwen3_5", "--think", "hi"]).is_ok());
    assert!(parse(&["run", "--family", "nanochat", "hi"]).is_ok());
    assert!(parse(&["repl", "--family", "gemma", "--show-thinking"]).is_ok());
    assert!(parse(&["repl", "--no-think"]).is_ok());
    assert!(parse(&["list", "--family", "olmo", "--urls"]).is_ok());
    assert!(parse(&["fetch", "--family", "llama", "a"]).is_ok());
    assert!(parse(&["list", "--family", "mllama"]).is_ok());
    assert!(parse(&["run", "--family", "mllama", "hi"]).is_ok());
    assert!(parse(&["run", "--family", "phi", "hi"]).is_err());
    assert!(parse(&["family", "qwen3", "run", "hi"]).is_err());
    assert!(parse(&["chat"]).is_err(), "the conversation is `repl`");
}
