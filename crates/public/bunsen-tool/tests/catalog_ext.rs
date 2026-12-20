//! `--catalog-ext-path` and `--catalog-ext-yaml`, through the binary: the
//! process catalog every command reads is the built-in one with the
//! extensions installed, so a model of an extension is listed and chosen as
//! a built-in one is.

use std::process::{
    Command,
    Output,
};

/// A Qwen3 build of an extension, reusing `qwen3-0.6b`'s files under its own
/// name.
const LOCAL_QWEN: &str = r#"
qwen:
  $kind: namespace
  $merge: update
  qwen3:
    $kind: namespace
    $merge: update
    local-qwen:
      $kind: build
      $description: "Qwen3-0.6B, under a local name."
      $template_class: hybrid
      $contract: qwen3-lm
      $resources:
        checkpoint: qwen/qwen3/qwen3-0.6b/checkpoint
        config: qwen/qwen3/qwen3-0.6b/config
        generation_config: qwen/qwen3/qwen3-0.6b/generation_config
        tokenizer: qwen/qwen3/qwen3-0.6b/tokenizer
        tokenizer_config: qwen/qwen3/qwen3-0.6b/tokenizer_config
      language: [en]
      parameters: 600000000
"#;

/// Runs the binary with `args`, its cache in a scratch directory.
fn tool(args: &[&str]) -> Output {
    let cache = tempfile::tempdir().unwrap();
    Command::new(env!("CARGO_BIN_EXE_bunsen-tool"))
        .args(args)
        .env("BUNSEN_CACHE_DIR", cache.path())
        .output()
        .unwrap()
}

fn stdout(output: &Output) -> String {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout).into_owned()
}

/// An extension's build is listed, and ranked in the menu, by the commands
/// that choose a model of its contract; the flag comes before the command,
/// and only there.
#[test]
fn test_an_extension_build_is_listed_and_chosen() {
    let listed = stdout(&tool(&[
        "--catalog-ext-yaml",
        LOCAL_QWEN,
        "language",
        "chat",
        "list",
        "--family",
        "qwen3",
    ]));
    assert!(listed.contains("catalog:qwen/qwen3/local-qwen"), "{listed}");

    let menu = stdout(&tool(&[
        "--catalog-ext-yaml",
        LOCAL_QWEN,
        "language",
        "chat",
        "run",
        "--model",
        "list",
    ]));
    assert!(menu.contains("qwen/qwen3/local-qwen"), "{menu}");

    let plain = stdout(&tool(&["language", "chat", "list", "--family", "qwen3"]));
    assert!(!plain.contains("local-qwen"), "{plain}");

    let after = tool(&["language", "chat", "list", "--catalog-ext-yaml", LOCAL_QWEN]);
    assert!(!after.status.success());
    let stderr = String::from_utf8_lossy(&after.stderr);
    assert!(stderr.contains("unexpected argument"), "{stderr}");
}

/// The files import first, then the texts, each in order; `catalog layers`
/// names each by its file or its flag.
#[test]
fn test_the_layers_stack_files_then_texts() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("local.yml");
    std::fs::write(&path, LOCAL_QWEN).unwrap();
    let path = path.to_str().unwrap();
    // A text before a file on the command line still imports after it.
    let layers = stdout(&tool(&[
        "--catalog-ext-yaml",
        "more: {$kind: namespace, $description: More.}",
        "--catalog-ext-path",
        path,
        "catalog",
        "layers",
    ]));
    let tail: Vec<Vec<&str>> = layers
        .lines()
        .rev()
        .take(2)
        .map(|l| l.split_whitespace().collect())
        .collect();
    assert_eq!(tail[1][1], "local", "{layers}");
    assert_eq!(tail[1].last(), Some(&path), "{layers}");
    assert_eq!(tail[0][1], "yaml-1", "{layers}");
    assert_eq!(tail[0].last(), Some(&"(--catalog-ext-yaml)"), "{layers}");
}

/// An extension that doesn't import fails the command, naming its layer.
#[test]
fn test_a_bad_extension_fails_naming_its_layer() {
    let output = tool(&[
        "--catalog-ext-yaml",
        "local: {$kind: namespace}",
        "catalog",
        "layers",
    ]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("[yaml-1]"), "{stderr}");
}
