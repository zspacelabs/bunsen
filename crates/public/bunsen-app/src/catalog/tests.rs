//! The commands, run over the example catalogs, the supplemental one as an
//! extension.

use bunsen::{
    data::catalog::{
        BunsenCatalogStack,
        document::OrderedNode,
    },
    support::testing::expect_variant,
};
use serde_json::{
    Value,
    json,
};

use super::*;

/// A program of the one command.
#[derive(clap::Parser, Debug)]
#[command(name = "catalog")]
struct Cli {
    #[command(flatten)]
    ext: CatalogExtArgs,

    #[command(flatten)]
    command: CatalogCommand,
}

/// Parses `argv` (with the program name) and runs it into a string.
fn run_argv(
    argv: Vec<String>,
    base: BunsenCatalogStack,
) -> Result<String, String> {
    use clap::Parser;
    let parsed = Cli::try_parse_from(argv).map_err(|e| e.to_string())?;
    let stack = parsed.ext.extend(base).map_err(support::errors)?;
    let mut out = String::new();
    parsed.command.run_into(stack, &mut out)?;
    Ok(out)
}

/// Runs the command line `args` (after the program name) over the example
/// catalogs, with the supplemental catalog as an extension.
fn cli(args: &str) -> Result<String, String> {
    let dir = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../bunsen/src/data/catalog/testing/fixtures"
    );
    let mut argv = vec![
        "catalog".to_string(),
        "--catalog-ext-path".to_string(),
        format!("{dir}/supplemental.yml"),
    ];
    argv.extend(shell_words(args));
    run_argv(argv, examples())
}

fn examples() -> BunsenCatalogStack {
    bunsen::data::catalog::testing::fixtures::example_stack().unwrap()
}

/// `args` split on spaces, keeping single-quoted runs together.
fn shell_words(args: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut word = String::new();
    let mut quoted = false;
    for c in args.chars() {
        match c {
            '\'' => quoted = !quoted,
            ' ' if !quoted => {
                if !word.is_empty() {
                    words.push(std::mem::take(&mut word));
                }
            }
            c => word.push(c),
        }
    }
    if !word.is_empty() {
        words.push(word);
    }
    words
}

#[test]
fn test_layers() {
    let out = cli("layers").unwrap();
    assert_eq!(out.lines().count(), 5);
    assert!(out.contains("supplemental"));
    assert!(cli("list").is_err(), "`list` is gone: `tree` browses");
}

#[test]
fn test_show_tells_the_history() {
    let out = cli("show qwen").unwrap();
    assert!(out.contains("deny     in commons"));
    assert!(out.contains("update   in supplemental"));
    assert!(out.contains("facet: publisher"));
    assert!(cli("show nothing-here").is_err());
}

#[test]
fn test_resolve_with_shortcuts_and_a_patch() {
    let out =
        cli("resolve qwen3-0.6b-base --off thinking --patch '{generation: {temperature: 0.1}}'")
            .unwrap();
    assert!(out.contains("(fixed)"));
    assert!(out.contains("`--off thinking` implies `--preset no-thinking`"));
    assert!(out.contains("\"temperature\":0.1"));
    let err = cli("resolve qwen3-0.6b-base --on thinking").unwrap_err();
    assert!(err.contains("fixed at `no-thinking`"), "{err}");
}

/// The YAML report `select ARGS` prints.
fn report(args: &str) -> Value {
    let out = cli(&format!("select {args}")).unwrap();
    serde_saphyr::from_str(&out).unwrap_or_else(|e| panic!("{e}: {out}"))
}

fn field(
    report: &Value,
    key: &str,
) -> Vec<Value> {
    report["results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r[key].clone())
        .collect()
}

#[test]
fn test_select_reports_the_query_why_and_the_result() {
    let all = report("qwen3 --off thinking");
    assert_eq!(
        field(&all, "name"),
        [
            "qwen/qwen3/qwen3-0.6b",
            "qwen/qwen3/qwen3-0.6b-base",
            "qwen/qwen3/qwen3-1.7b",
        ]
    );
    assert_eq!(all["presets"], json!(["no-thinking"]));
    assert_eq!(all["results"][0]["weight"], json!(1.0));
    assert_eq!(all["results"][0]["tags"]["thinking"], json!("switch"));
    assert_eq!(all["results"][0]["contract"], json!("qwen3-lm"));
    // The prefix is stage 0, attributed to the flag.
    assert_eq!(
        all["query"]["run"][0],
        json!({"keep": {"$presets": ["no-thinking"]}})
    );
    assert_eq!(all["why"][0]["origin"], json!("prefix: --off thinking"));
    assert_eq!(all["why"][0]["dropped"], json!(5));
    // The tail orders by weight when nothing else does.
    assert_eq!(all["why"][2]["origin"], json!("tail"));
}

#[test]
fn test_select_stages_run_in_order() {
    // Ascending parameters: turbo (1.0), v1 (0.5), v2 (0.75), v3 (1.0);
    // the cutoff drops v1, the limit v3.
    let cut = report(
        "whisper --select '[{weigh: {by: [{release: latest, step: 0.25}]}}, \
         {order: {asc: parameters}}, {keep: {$weight: {ge: 0.6}}}]' --select '{limit: 2}' --rank",
    );
    assert_eq!(field(&cut, "weight"), [1.0, 0.75]);
    let dropped: Vec<(String, String)> = cut["dropped"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|d| d["name"].as_str().unwrap().starts_with("openai"))
        .map(|d| {
            (
                d["name"]
                    .as_str()
                    .unwrap()
                    .rsplit('/')
                    .next()
                    .unwrap()
                    .to_string(),
                d["why"].as_str().unwrap().to_string(),
            )
        })
        .collect();
    assert_eq!(
        dropped,
        [
            (
                "large-v1".to_string(),
                "fails `keep: {$weight: {ge: 0.6}}`".to_string()
            ),
            ("large-v3".to_string(), "past limit".to_string()),
        ]
    );
    assert_eq!(
        cut["results"][1]["release"],
        json!({"group": "openai/whisper/large/release", "released": "2022-12"})
    );
    // The stages are as written, after the names' `from`.
    let sorted = report(
        "whisper --select '[{order: [{desc: $weight}, {desc: parameters}]}, \
         {weigh: {by: [{release: latest}]}}]'",
    );
    assert_eq!(
        sorted["query"]["run"][1],
        json!({"order": [{"desc": "$weight"}, {"desc": "parameters"}]})
    );
    let tests =
        report("--select '[{keep: {parameters: {le: 8.9e8}}}, {keep: {language: {has: en}}}]'");
    assert_eq!(
        field(&tests, "name"),
        ["openai/whisper/large/large-v3-turbo"]
    );
}

#[test]
fn test_the_preset_prefix_holds_wherever_the_flags_sit() {
    // The prefix runs first, so the limit can't pick a build the preset
    // can't apply to.
    let late = report("qwen3 --select '{limit: 1}' --off thinking");
    let early = report("qwen3 --off thinking --select '{limit: 1}'");
    assert_eq!(field(&late, "name"), ["qwen/qwen3/qwen3-0.6b"]);
    assert_eq!(field(&late, "name"), field(&early, "name"));
    // A pipeline whose own limit comes first: the same.
    let piped = report("--select '[{from: qwen3}, {limit: 1}]' --off thinking");
    assert_eq!(field(&piped, "name"), ["qwen/qwen3/qwen3-0.6b"]);
    // The printed query, fed back with no preset flags, returns the same
    // rows.
    let query = serde_json::to_string(&late["query"]["run"]).unwrap();
    let again = report(&format!("--select '{query}'"));
    assert_eq!(field(&again, "name"), field(&late, "name"));
    // A build named alone that can't take the presets is an error.
    let err = cli("select qwen3-4b-thinking-2507 --off thinking").unwrap_err();
    assert!(err.contains("was named, but can't be chosen"), "{err}");
    let dropped = report("whisper --preset translate --rank");
    assert_eq!(dropped["dropped"][0]["stage"], json!(0));
    assert!(
        cli("select --on task")
            .unwrap_err()
            .contains("not a bool axis")
    );
}

#[test]
fn test_select_per_and_unset() {
    let largest =
        report("--select '{per: {group: family, run: [{order: {desc: parameters}}, {limit: 1}]}}'");
    assert_eq!(
        field(&largest, "name"),
        [
            "openai/whisper/large/large-v1",
            "qwen/qwen3/qwen3-4b-thinking-2507"
        ]
    );
    assert_eq!(
        largest["query"]["run"][0]["per"]["run"],
        json!([{"order": {"desc": "parameters"}}, {"limit": 1}])
    );
    // `--unset` follows the `--select`s, so it can remove one of theirs.
    let unset = report("whisper --select '{limit: 1, as: one}' --unset one");
    assert_eq!(field(&unset, "name").len(), 4);
    let all = report("--defaults '[{keep: instruct, as: tuned}]' whisper --unset tuned");
    assert_eq!(field(&all, "name").len(), 4);
}

#[test]
fn test_select_any_kind() {
    let classes = report("--kind template_class --select '{keep: thinking}'");
    assert_eq!(
        field(&classes, "name"),
        ["qwen/qwen3/hybrid", "qwen/qwen3/thinking-only"]
    );
    assert_eq!(classes["results"][0]["kind"], json!("template_class"));
    assert_eq!(classes["query"]["kind"], json!("template_class"));
    let resources = report("--kind resource qwen3-1.7b --select '{keep: {$format: {eq: json}}}'");
    assert_eq!(field(&resources, "name"), ["qwen/qwen3/qwen3-1.7b/config"]);
    assert!(
        cli("select --kind family")
            .unwrap_err()
            .contains("no kind `family`")
    );
}

#[test]
fn test_select_defaults_and_refusals() {
    let defaults = report("--defaults '[{keep: instruct}, {order: {desc: parameters}}]'");
    assert_eq!(
        field(&defaults, "name")[0],
        "qwen/qwen3/qwen3-4b-thinking-2507"
    );
    assert_eq!(defaults["why"][0]["origin"], json!("defaults"));
    // One build named alone skips them.
    let one = report("large-v1 --defaults '[{keep: instruct}]'");
    assert_eq!(field(&one, "name"), ["openai/whisper/large/large-v1"]);
    let err = cli("select --select '{keep: {kit: qwen3}}'").unwrap_err();
    assert!(err.contains("nothing matches `kit`"), "{err}");
    let typed = cli("select --select '{keep: {instruct: maybe}}'").unwrap_err();
    assert!(typed.contains("is not `true` or `false`"), "{typed}");
    let empty = cli("select qwen3 --select '{keep: {$weight: {ge: 2}}}'").unwrap_err();
    assert!(empty.contains("no build is left"), "{empty}");
    assert!(empty.contains("--select {keep"), "{empty}");
    let unknown = cli("select --select '{use: nothing}'").unwrap_err();
    assert!(unknown.contains("no named selection"), "{unknown}");
    let bad = cli("select --select '{nope: 1}'").unwrap_err();
    assert!(bad.contains("is not a stage or a list of stages"), "{bad}");
    let missing = cli("select --select file:/no/such/stages.yml").unwrap_err();
    assert!(missing.contains("file:/no/such/stages.yml"), "{missing}");
}

/// `file:PATH` reads stages from a file: JSON by its extension, else YAML.
#[test]
fn test_select_reads_files() {
    let dir = tempfile::tempdir().unwrap();
    let yml = dir.path().join("largest.yml");
    std::fs::write(
        &yml,
        "- from: qwen3\n- order: {desc: parameters}\n- limit: 1\n",
    )
    .unwrap();
    let json = dir.path().join("largest.json");
    std::fs::write(
        &json,
        r#"[{"from": "qwen3"}, {"order": {"desc": "parameters"}}, {"limit": 1}]"#,
    )
    .unwrap();
    let from_yml = report(&format!("--select file:{}", yml.display()));
    let from_json = report(&format!("--select file:{}", json.display()));
    assert_eq!(
        field(&from_yml, "name"),
        ["qwen/qwen3/qwen3-4b-thinking-2507"]
    );
    assert_eq!(field(&from_json, "name"), field(&from_yml, "name"));
    let defaults = report(&format!("--defaults file:{}", yml.display()));
    assert_eq!(field(&defaults, "name"), field(&from_yml, "name"));
}

/// `--select-help` is the language, standing alone.
#[test]
fn test_select_help() {
    let help = cli("select --select-help").unwrap();
    assert!(help.contains("`--select` takes stages"), "{help}");
    assert!(help.contains("## The select language"), "{help}");
    assert!(cli("select --select-help qwen3").is_err());
}

#[test]
fn test_tree() {
    let out = cli("tree").unwrap();
    let lines: Vec<&str> = out.lines().collect();
    // The root's entries are the top level, with no line for the root.
    assert_eq!(lines[0], "qwen: Qwen, Alibaba Cloud's model team.");
    assert!(lines.contains(&"openai: OpenAI."), "{out}");
    // A namespace is its name and description; a build adds its axis
    // uses, default first.
    assert!(out.contains("└── qwen3: Qwen3."), "{out}");
    assert!(
        out.contains(
            "qwen3-0.6b: {thinking: *thinking|no-thinking} Qwen3-0.6B: hybrid-thinking chat."
        ),
        "{out}"
    );
    assert!(
        out.contains("qwen3-0.6b-base: {thinking: no-thinking} Qwen3-0.6B-Base"),
        "{out}"
    );
    // Children from the supplemental catalog sit under the group it
    // extends.
    assert!(out.contains("qwen3-1.7b: "), "{out}");
    // Only namespaces and builds: no contracts, releases, template
    // classes, vocabulary or resources.
    for hidden in [
        "qwen3-lm",
        "release",
        "hybrid",
        "template_class_root",
        "parameters",
        "(",
    ] {
        assert!(
            !lines.iter().any(|l| l
                .trim_start_matches(['│', '├', '└', '─', ' '])
                .starts_with(hidden)),
            "{hidden}: {out}"
        );
    }

    let builds = cli("tree whisper --kind build").unwrap();
    let lines: Vec<&str> = builds.lines().collect();
    assert_eq!(lines[0], "openai/whisper: Whisper.");
    assert!(
        lines[1].ends_with("large: The large Whisper models."),
        "{builds}"
    );
    assert_eq!(lines.len(), 6, "{builds}");

    let all = cli("tree --all").unwrap();
    assert!(all.contains("\n$contracts\n"), "{all}");
    assert!(
        all.contains("whisper-asr (contract): [checkpoint, vocabulary] An OpenAI Whisper"),
        "{all}"
    );
    assert!(
        all.contains("checkpoint (resource): model.safetensors"),
        "{all}"
    );
    assert!(all.contains("family (facet): A line of related"), "{all}");
    assert!(all.contains("hybrid (template_class): {thinking"), "{all}");

    let shallow = cli("tree --depth 1").unwrap();
    assert_eq!(
        shallow,
        "qwen: Qwen, Alibaba Cloud's model team.\nopenai: OpenAI.\n"
    );
    assert!(cli("tree --kind nope").is_err());
}

#[test]
fn test_tree_shows_aliases() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/catalog/aliases.yml");
    let out = cli(&format!("--catalog-ext-path {path} tree")).unwrap();
    // On the build's line, and as entries where they sit.
    assert!(
        out.contains("large-v3: newest, large {task: *transcribe|translate} Whisper large-v3."),
        "{out}"
    );
    assert!(
        out.contains("└── large -> openai/whisper/large/large-v3"),
        "{out}"
    );
    assert!(
        out.lines()
            .any(|l| l == "newest -> openai/whisper/large/large-v3"),
        "{out}"
    );
    // An alias to a kind the view leaves out is left out with it.
    let builds = cli(&format!("--catalog-ext-path {path} tree --kind namespace")).unwrap();
    assert!(!builds.contains("->"), "{builds}");
    // `--aliases` says where they show.
    let inline = cli(&format!(
        "--catalog-ext-path {path} tree whisper --aliases inline"
    ))
    .unwrap();
    assert!(inline.contains("large-v3: newest, large {task"), "{inline}");
    assert!(!inline.contains("->"), "{inline}");
    let entries = cli(&format!("--catalog-ext-path {path} tree --aliases entries")).unwrap();
    assert!(
        entries.contains("└── large -> openai/whisper/large/large-v3"),
        "{entries}"
    );
    assert!(entries.contains("large-v3: {task"), "{entries}");
    let none = cli(&format!("--catalog-ext-path {path} tree --aliases none")).unwrap();
    assert!(!none.contains("->") && !none.contains("newest"), "{none}");
}

#[test]
fn test_dump_nests_each_catalog_in_order() {
    let yaml = cli("dump").unwrap();
    let docs: Value = serde_saphyr::from_str(&yaml).unwrap();
    let layers: Vec<&str> = docs
        .as_array()
        .unwrap()
        .iter()
        .map(|l| l["layer"].as_str().unwrap())
        .collect();
    assert_eq!(
        layers,
        ["prelude", "commons", "qwen3", "whisper", "supplemental"]
    );
    assert_eq!(docs[0]["catalog"]["thinking"]["$kind"], "axis");
    // A base layer built in has no path; an extension is its file's.
    assert!(docs[0]["path"].is_null(), "{}", docs[0]["path"]);
    assert!(
        docs[4]["path"]
            .as_str()
            .unwrap()
            .ends_with("supplemental.yml")
    );
    // The keyed form, read back in its order, is the catalog imported.
    expect_variant!(
        let OrderedNode::Seq(items) = OrderedNode::from_yaml(&yaml).unwrap(),
        "a sequence",
    );
    let node = items[2].get("catalog").unwrap().clone();
    let catalog = bunsen::data::catalog::BunsenCatalog::from_node(node).unwrap();
    let stack = bunsen::data::catalog::testing::fixtures::supplemented_example_stack().unwrap();
    assert_eq!(&catalog, stack.layers()[2].document());
    let json: Value = serde_json::from_str(&cli("dump --format json").unwrap()).unwrap();
    assert_eq!(json, docs);
    assert!(cli("dump --format toml").is_err());
}

#[test]
fn test_releases() {
    let out = cli("releases release").unwrap();
    let rows: Vec<&str> = out.lines().collect();
    assert_eq!(rows.len(), 3);
    assert!(rows[2].ends_with("(latest)"));
}

/// With no extensions, the commands run over the base alone; an extension
/// can't declare contracts.
#[test]
fn test_extensions_import_over_the_base() {
    let out = run_argv(vec!["catalog".into(), "layers".into()], examples()).unwrap();
    let labels: Vec<&str> = out
        .lines()
        .map(|l| l.split_whitespace().nth(1).unwrap())
        .collect();
    assert_eq!(labels, ["prelude", "commons", "qwen3", "whisper"]);

    let prelude = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../bunsen/src/data/catalog/testing/fixtures/prelude.yml"
    );
    let err = run_argv(
        vec![
            "catalog".into(),
            "--catalog-ext-path".into(),
            prelude.into(),
            "layers".into(),
        ],
        examples(),
    )
    .unwrap_err();
    assert!(
        err.contains("only the base catalog declares `$contracts`"),
        "{err}"
    );
}

/// The extension flags come before the subcommand, and only there; the
/// files import first, then the texts, each in order, the texts labelled
/// `yaml-1`, `yaml-2`.
#[test]
fn test_extension_flags_order_and_placement() {
    let dir = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../bunsen/src/data/catalog/testing/fixtures"
    );
    let supplemental = format!("{dir}/supplemental.yml");
    let labels = |argv: &[&str]| -> Vec<String> {
        let mut full = vec!["catalog".to_string()];
        full.extend(argv.iter().map(|a| a.to_string()));
        run_argv(full, examples())
            .unwrap()
            .lines()
            .map(|l| l.split_whitespace().nth(1).unwrap().to_string())
            .collect()
    };
    let yaml = "local: {$kind: namespace, $description: Local.}";
    let expected = [
        "prelude",
        "commons",
        "qwen3",
        "whisper",
        "supplemental",
        "yaml-1",
        "yaml-2",
    ];
    // A text before a file on the command line still imports after it.
    assert_eq!(
        labels(&[
            "--catalog-ext-yaml",
            yaml,
            "--catalog-ext-path",
            &supplemental,
            "--catalog-ext-yaml",
            "other: {$kind: namespace, $description: Other.}",
            "layers",
        ]),
        expected
    );
    // After the subcommand, they are not taken.
    let after = vec![
        "catalog".to_string(),
        "layers".into(),
        "--catalog-ext-path".into(),
        supplemental,
    ];
    assert!(
        run_argv(after, examples())
            .unwrap_err()
            .contains("unexpected argument"),
    );
}

/// A command of its own that flattens the selection flags reads the
/// `--select` stages, then the `--unset`s, with a tool preset joining the
/// prefix.
#[test]
fn test_selection_flags_flatten_into_a_command() {
    use clap::Parser;

    #[derive(clap::Parser, Debug)]
    struct Tool {
        #[arg(long)]
        model: Vec<String>,
        #[command(flatten)]
        stages: SelectionStageArgs,
    }

    let stack = bunsen::data::catalog::testing::fixtures::example_stack().unwrap();
    let tool = Tool::try_parse_from([
        "tool",
        "--unset",
        "tuned",
        "--model",
        "qwen3",
        "--select",
        "[{limit: 2}, {keep: instruct, as: tuned}]",
        "--off",
        "thinking",
        "--select",
        "{drop: qwen3-0.6b-base}",
    ])
    .unwrap();
    let flags = tool
        .stages
        .flags(&stack)
        .unwrap()
        .with_preset("thinking-extra", "--think");
    let ops: Vec<&str> = flags.stages.iter().map(|s| s.stage.stage.op()).collect();
    assert_eq!(ops, ["limit", "keep", "drop", "unset"]);
    assert_eq!(flags.stages[1].stage.label.as_deref(), Some("tuned"));
    assert_eq!(flags.presets.presets, ["no-thinking", "thinking-extra"]);
    assert_eq!(flags.preset_flags, ["--off thinking", "--think"]);
    assert!(flags.prefix().is_some());

    let bare = Tool::try_parse_from(["tool"]).unwrap();
    let none = bare.stages.flags(&stack).unwrap();
    assert!(none.is_empty() && none.prefix().is_none());

    let bad = Tool::try_parse_from(["tool", "--on", "no-such-axis"]).unwrap();
    assert!(bad.stages.flags(&stack).is_err());
}

/// A stage on one line reads back as itself, its label last.
#[test]
fn test_stage_line() {
    for text in [
        "{keep: instruct, as: tuned}",
        "{weigh: {by: [{when: {language: en}, else: 0.5}]}}",
        "{keep: {$weight: {ge: 0.6}}}",
        "{order: [{desc: $weight}, {asc: $name}]}",
        "{keep: {thinking: {eq: \"true\"}}}",
    ] {
        let stages = parse_stages(text).unwrap();
        let line = stage_line(&stages[0]);
        assert_eq!(parse_stages(&line).unwrap(), stages, "{text} -> {line}");
    }
    let stages = parse_stages("{as: tuned, keep: instruct}").unwrap();
    assert_eq!(stage_line(&stages[0]), "{keep: instruct, as: tuned}");
}

/// A build's other revisions: `revisions` lists them, `resolve row@rev`
/// is the row at one, and `tree` counts them on the build's line.
#[test]
fn test_revisions() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/testdata/catalog/revisions.yml"
    );
    let listed = cli(&format!(
        "--catalog-ext-path {path} revisions qwen3-0.6b-ckpts"
    ))
    .unwrap();
    assert!(
        listed.contains("qwen/qwen3/qwen3-0.6b-ckpts: 2 revisions of Qwen/Qwen3-0.6B"),
        "{listed}"
    );
    assert!(
        listed.contains("step200                  3c3c3c3c"),
        "{listed}"
    );

    let row = cli(&format!(
        "--catalog-ext-path {path} resolve qwen3-0.6b-ckpts"
    ))
    .unwrap();
    assert!(
        row.contains("revisions    2 of Qwen/Qwen3-0.6B (step100 .. step200)"),
        "{row}"
    );
    let at = cli(&format!(
        "--catalog-ext-path {path} resolve qwen3-0.6b-ckpts@step100"
    ))
    .unwrap();
    assert!(
        at.starts_with("qwen/qwen3/qwen3-0.6b-ckpts@step100  "),
        "{at}"
    );
    assert!(
        at.contains("revision     step100: Qwen/Qwen3-0.6B at 2b2b2b2b"),
        "{at}"
    );
    let err = cli(&format!(
        "--catalog-ext-path {path} resolve qwen3-0.6b-ckpts@step9"
    ))
    .unwrap_err();
    assert!(err.contains("has no revision `step9`"), "{err}");

    let tree = cli(&format!("--catalog-ext-path {path} tree qwen3")).unwrap();
    assert!(tree.contains("@2 revisions"), "{tree}");
    let none = cli("revisions qwen3-0.6b").unwrap_err();
    assert!(none.contains("has no other revisions"), "{none}");
}
