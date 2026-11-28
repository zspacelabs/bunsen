//! `select`: its flags, the selection expression, and its report.

use bunsen::{
    data::catalog::{
        BunsenCatalogStack,
        CatalogErrorExt,
        CatalogName,
        document::EntryKind,
        presets::PresetSelection,
        select::{
            choose::{
                OriginStage,
                SelectRequest,
                SelectionContext,
            },
            query::{
                LabeledStage,
                SelectQuery,
                Stage,
                language_reference,
            },
            state::{
                SelectEnv,
                SelectRun,
                StageOrigin,
                StageTrace,
            },
        },
    },
    errors::{
        BunsenError,
        BunsenResult,
    },
};
use serde::Serialize;
use serde_json::Value;

use super::{
    PresetArgs,
    support::*,
};

/// The `select` flags: see
/// [`CatalogAction::Select`](`bunsen-catalog::CatalogAction::Select`).
#[derive(clap::Args, Clone, Debug)]
pub struct SelectArgs {
    /// The kind of entry to select.
    ///
    /// `build`, `template_class`, `namespace`, `resource`, ..
    #[arg(long, default_value = "build")]
    kind: String,
    /// Names, in order: one `from` stage; a named selection's name is a
    /// `use`.
    names: Vec<String>,
    /// The query's floor.
    #[arg(long, value_name = "F")]
    floor: Option<String>,
    #[command(flatten)]
    stages: SelectionStageArgs,
    /// The defaults: stages, as `--select` takes them.
    ///
    /// Applied unless the only name is one build.
    #[arg(long, value_name = "STAGES|file:PATH")]
    defaults: Option<String>,
    /// Also list every row a stage removed, with why.
    #[arg(long)]
    rank: bool,
}

/// The selection flags, for `#[command(flatten)]` into any command that
/// chooses builds: the expression (`--select`), the labels to unset, the
/// presets, and `--select-help`.
///
/// [`SelectionFlags::read`] makes the request's stages: each `--select`'s,
/// in order, then each `--unset`. `--preset`, `--on` and `--off` go into the
/// prefix.
#[derive(clap::Args, Clone, Debug, Default)]
pub struct SelectionStageArgs {
    /// Stages that narrow the choice, in the select language.
    ///
    /// A stage or a list of them, inline as YAML or JSON (`'{keep:
    /// instruct}'`, `'[{keep: {parameters: {le: 2e9}}}, {limit: 1}]'`), or
    /// `file:PATH` (JSON by a `.json` extension, else YAML). Repeatable,
    /// spliced in order. `--select-help` shows the language.
    #[arg(long = "select", value_name = "STAGES|file:PATH")]
    pub select: Vec<String>,
    /// Removes the earlier stage labeled LABEL (a default's); repeatable.
    ///
    /// Applied after the `--select`s; `--select-help` lists the defaults'
    /// labels.
    #[arg(long, value_name = "LABEL")]
    pub unset: Vec<String>,
    /// Prints the select language and this command's defaults, then exits.
    #[arg(long, exclusive = true)]
    pub select_help: bool,
    #[command(flatten)]
    pub presets: PresetArgs,
}

/// What [`SelectionStageArgs`] said: the request's stages, and the presets
/// to apply, which the prefix filters by.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SelectionFlags {
    /// The stages, in order, each attributed to its flag.
    pub stages: Vec<OriginStage>,
    /// The presets: each `--preset`, and each `--on`/`--off` member.
    pub presets: PresetSelection,
    /// The preset flags as written, for the prefix's origin.
    pub preset_flags: Vec<String>,
}

impl SelectionFlags {
    /// What `args` say: each `--select`'s stages, then each `--unset`; and
    /// the presets, `--on X` and `--off X` read against `stack`'s
    /// declaration of the bool axis `X`.
    ///
    /// # Errors
    /// [`Policy`](bunsen::errors::BunsenErrorKind::Policy) for a `--select`
    /// that is not stages, or a file that doesn't read; an `--on`/`--off` of
    /// no bool axis.
    pub fn read(
        stack: &BunsenCatalogStack,
        args: &SelectionStageArgs,
    ) -> BunsenResult<Self> {
        read_selection(stack, args).map_err(BunsenError::policy)
    }

    /// These flags with the preset `preset` too, as the flag `flag` wrote
    /// it: a tool's own preset flag (`--think`).
    pub fn with_preset(
        mut self,
        preset: impl Into<String>,
        flag: impl Into<String>,
    ) -> Self {
        self.presets.presets.push(preset.into());
        self.preset_flags.push(flag.into());
        self
    }

    /// The prefix the presets make: one `keep: {$presets: [..]}`, or `None`
    /// without presets.
    pub fn prefix(&self) -> Option<OriginStage> {
        self.presets.prefix_stage(self.preset_flags.clone())
    }

    /// Whether they say anything: a stage or a preset.
    pub fn is_empty(&self) -> bool {
        self.stages.is_empty() && self.presets.presets.is_empty()
    }
}

/// The stages `text` writes: a stage or a list of them, inline YAML (or
/// JSON), or `file:PATH`, JSON by a `.json` extension, else YAML.
///
/// # Errors
/// What went wrong, for a person: a file that doesn't read, or text that is
/// not stages.
pub fn parse_stages(text: &str) -> Result<Vec<LabeledStage>, String> {
    let value = match text.strip_prefix("file:") {
        Some(path) => {
            let body = std::fs::read_to_string(path).map_err(|e| format!("`{text}`: {e}"))?;
            if path.ends_with(".json") {
                serde_json::from_str(&body).map_err(|e| format!("`{text}` is not JSON: {e}"))?
            } else {
                serde_saphyr::from_str(&body).map_err(|e| format!("`{text}` is not YAML: {e}"))?
            }
        }
        None => parse_value(text)?,
    };
    let value = match value {
        Value::Object(_) => Value::Array(vec![value]),
        other => other,
    };
    serde_json::from_value(value)
        .map_err(|e| format!("`{text}` is not a stage or a list of stages: {e}"))
}

/// [`SelectionFlags::read`], with its errors as messages.
fn read_selection(
    stack: &BunsenCatalogStack,
    args: &SelectionStageArgs,
) -> Result<SelectionFlags, String> {
    let mut stages = Vec::new();
    for text in &args.select {
        let origin = StageOrigin::Flag(format!("--select {text}"));
        for stage in parse_stages(text)? {
            stages.push(OriginStage::labeled(stage, origin.clone()));
        }
    }
    for label in &args.unset {
        stages.push(OriginStage::new(
            Stage::Unset(label.clone()),
            StageOrigin::Flag(format!("--unset {label}")),
        ));
    }
    let mut presets = PresetSelection::default();
    let mut preset_flags = Vec::new();
    for preset in &args.presets.presets {
        presets.presets.push(preset.clone());
        preset_flags.push(format!("--preset {preset}"));
    }
    for (id, on, axes) in [
        ("on", true, &args.presets.on),
        ("off", false, &args.presets.off),
    ] {
        for axis in axes {
            let flag = format!("--{id} {axis}");
            let member = stack
                .bool_axis_member(axis, on)
                .map_err(|e| format!("`{flag}`: {}", e.problem_message()))?;
            presets.presets.push(member);
            preset_flags.push(flag);
        }
    }
    Ok(SelectionFlags {
        stages,
        presets,
        preset_flags,
    })
}

/// What `--select-help` prints: how the flags take the language, the
/// language's reference, and, given a command's `context`, its defaults
/// with their labels and its named selections.
pub fn select_help(context: Option<&SelectionContext>) -> String {
    let mut out = String::new();
    emit!(
        out,
        "# Choosing with `--select`\n\n\
         `--select` takes stages in the select language: a stage or a list of them, inline as\n\
         YAML or JSON, or `file:PATH` (JSON by a `.json` extension, else YAML). Each `--select`\n\
         is spliced in order, after the command's defaults and the `--model` names, then each\n\
         `--unset LABEL` removes the earlier stage labeled LABEL. `--preset`, `--on` and `--off`\n\
         keep only the builds that can take those presets, wherever they sit.\n\n\
         ```sh\n\
         --select '{{keep: {{parameters: {{le: 2e9}}}}}}'\n\
         --select '[{{weigh: {{by: [{{release: latest}}]}}}}, {{limit: 3}}]'\n\
         --select file:choose.yml\n\
         ```\n"
    );
    if let Some(context) = context {
        emit!(out, "## This command's selection\n");
        if context.defaults.is_empty() {
            emit!(out, "Defaults: none.\n");
        } else {
            emit!(
                out,
                "Defaults, applied unless `--model` names one build alone:\n"
            );
            for stage in &context.defaults {
                emit!(out, "- {}", stage_line(stage));
            }
            let labels: Vec<&str> = context
                .defaults
                .iter()
                .filter_map(|s| s.label.as_deref())
                .collect();
            if !labels.is_empty() {
                emit!(out, "\n`--unset LABEL` removes one: {}.", labels.join(", "));
            }
            emit!(out, "");
        }
        if !context.named.is_empty() {
            emit!(out, "Named selections, by `--model NAME` or `use: NAME`:\n");
            for named in &context.named {
                emit!(out, "- `{}`: {}", named.name, named.description);
            }
            emit!(out, "");
        }
    }
    emit!(out, "{}", language_reference());
    out
}

/// `stage` on one line, as YAML flow, its label last: `{keep: instruct, as:
/// instruct}`.
pub fn stage_line(stage: &LabeledStage) -> String {
    let value = serde_json::to_value(stage).expect("a stage serializes");
    let Value::Object(mut map) = value else {
        return flow(&value);
    };
    let label = map.remove("as");
    let mut items: Vec<String> = map
        .iter()
        .map(|(k, v)| format!("{}: {}", flow_str(k), flow(v)))
        .collect();
    items.extend(label.map(|l| format!("as: {}", flow(&l))));
    format!("{{{}}}", items.join(", "))
}

/// `value` as YAML flow: maps and lists inline, strings bare where YAML
/// reads them back as the same string.
fn flow(value: &Value) -> String {
    match value {
        Value::Object(map) => {
            let items: Vec<String> = map
                .iter()
                .map(|(k, v)| format!("{}: {}", flow_str(k), flow(v)))
                .collect();
            format!("{{{}}}", items.join(", "))
        }
        Value::Array(items) => {
            let items: Vec<String> = items.iter().map(flow).collect();
            format!("[{}]", items.join(", "))
        }
        Value::String(text) => flow_str(text),
        other => other.to_string(),
    }
}

/// `text` bare when it reads back as itself, else quoted.
fn flow_str(text: &str) -> String {
    let plain = !text.is_empty()
        && !text.contains([
            ':', '{', '}', '[', ']', ',', '#', '"', '\'', '&', '*', '!', '|',
        ])
        && !text.starts_with([' ', '-', '?', '%', '@', '`'])
        && !text.ends_with(' ')
        && matches!(parse_value(text), Ok(Value::String(ref s)) if s == text);
    if plain {
        text.to_string()
    } else {
        serde_json::to_string(text).expect("a string serializes")
    }
}

/// A build in a result, as `select` prints it: the resolved build's
/// fields, tags as plain values, with its weight.
#[derive(Clone, Debug, PartialEq, Serialize)]
struct ChoiceRecord {
    /// The build's full name.
    name: String,
    /// Its weight.
    weight: f64,
    /// What it is, for a person.
    description: String,
    /// The checkpoint's license.
    #[serde(skip_serializing_if = "Option::is_none")]
    license: Option<String>,
    /// Where the checkpoint comes from.
    #[serde(skip_serializing_if = "Option::is_none")]
    origin: Option<String>,
    /// The template-class chain, root first.
    template_chain: Vec<String>,
    /// Every group it is in.
    memberships: Vec<String>,
    /// Its group in each facet, by facet.
    facets: std::collections::BTreeMap<String, String>,
    /// Its contract, by its name in `$contracts`.
    contract: Option<String>,
    /// Its release membership.
    #[serde(skip_serializing_if = "Option::is_none")]
    release: Option<ReleaseRecord>,
    /// Its tags, written and implied, by full name.
    tags: std::collections::BTreeMap<String, Value>,
    /// The tags a derive step added, by key.
    #[serde(skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    derived: std::collections::BTreeMap<String, Value>,
    /// Its contract's resource slots: each slot's resource.
    resources: std::collections::BTreeMap<String, String>,
    /// Its contract's argument slots: each slot's value.
    #[serde(skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    args: std::collections::BTreeMap<String, Value>,
}

/// A build's release membership, in a [`ChoiceRecord`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
struct ReleaseRecord {
    /// The release group.
    group: String,
    /// When the build was released.
    released: String,
}

/// A row a stage removed, as `select --rank` prints it.
#[derive(Clone, Debug, PartialEq, Serialize)]
struct DroppedRecord {
    /// The build's full name.
    name: String,
    /// The stage that removed it.
    stage: usize,
    /// Its weight then.
    weight: f64,
    /// Why.
    why: String,
}

/// What `select` prints.
#[derive(Clone, Debug, PartialEq, Serialize)]
struct SelectionReport {
    /// The composed query.
    query: SelectQuery,
    /// Each stage: where it came from, and how many rows it removed.
    why: Vec<StageTrace>,
    /// With `--rank`, every row a stage removed.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    dropped: Vec<DroppedRecord>,
    /// The presets applied to every result.
    presets: Vec<String>,
    /// The result, in order.
    results: Vec<ResultRecord>,
}

/// One row of a result: a build resolved, or another kind's entry.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
enum ResultRecord {
    /// A build, resolved.
    Build(Box<ChoiceRecord>),
    /// An entry of another kind.
    Entry(EntryRecord),
}

/// An entry of a kind other than `build`, in a result.
#[derive(Clone, Debug, PartialEq, Serialize)]
struct EntryRecord {
    /// Its full name.
    name: String,
    /// Its kind.
    kind: &'static str,
    /// Its weight.
    weight: f64,
}

fn record(
    env: &SelectEnv<'_>,
    name: &CatalogName,
    weight: f64,
) -> Result<ChoiceRecord, String> {
    let entry = env.build(name).map_err(|e| e.problem_message())?;
    let build = &entry.build;
    let names = |names: &mut dyn Iterator<Item = &CatalogName>| -> Vec<String> {
        names.map(ToString::to_string).collect()
    };
    Ok(ChoiceRecord {
        name: build.name.to_string(),
        weight,
        description: build.description.clone(),
        license: build.license.clone(),
        origin: build.origin.clone(),
        template_chain: names(&mut build.template_chain.iter()),
        memberships: names(&mut build.memberships.iter()),
        facets: build
            .facets
            .iter()
            .map(|(facet, group)| (facet.to_string(), group.to_string()))
            .collect(),
        contract: build.contract.as_ref().and_then(CatalogName::contract_path),
        release: build.release.as_ref().map(|r| ReleaseRecord {
            group: r.group.to_string(),
            released: r.released.to_string(),
        }),
        tags: build
            .tags
            .iter()
            .map(|(name, tag)| (name.to_string(), tag.value.clone()))
            .collect(),
        derived: entry.derived.clone(),
        resources: build
            .resources
            .iter()
            .map(|(slot, bound)| (slot.clone(), bound.resource.to_string()))
            .collect(),
        args: build
            .args
            .iter()
            .map(|(slot, bound)| (slot.clone(), bound.value.clone()))
            .collect(),
    })
}

pub(super) fn select(
    out: &mut String,
    stack: &BunsenCatalogStack,
    args: SelectArgs,
) -> Result<(), String> {
    let SelectArgs {
        kind,
        names,
        floor,
        stages,
        defaults,
        rank,
    } = args;
    if stages.select_help {
        emit!(out, "{}", select_help(None).trim_end());
        return Ok(());
    }
    let kind = parse_kind(&kind)?;
    let env = SelectEnv::new(stack);
    let context = SelectionContext {
        defaults: defaults
            .as_deref()
            .map(parse_stages)
            .transpose()?
            .unwrap_or_default(),
        named: Vec::new(),
    };
    let mut request = SelectRequest {
        kind,
        names,
        stages: Vec::new(),
        floor: floor
            .map(|f| {
                f.parse()
                    .map_err(|_| format!("`--floor {f}`: not a weight"))
            })
            .transpose()?,
    };
    let flags = read_selection(stack, &stages)?;
    request.stages = flags.stages.clone();
    let prefix = flags.prefix();
    let presets = flags.presets;
    let composed = context
        .compose(&env, prefix, &request, false)
        .map_err(|e| e.problem_message())?;
    let run: SelectRun = context
        .run_composed(&env, None, &composed)
        .map_err(|e| e.problem_message())?;
    if run.table.is_empty() {
        return Err(run.empty_error().problem_message());
    }
    let results = run
        .table
        .rows
        .iter()
        .map(|r| {
            if kind == EntryKind::Build {
                record(&env, &r.entry.path, r.weight).map(|c| ResultRecord::Build(Box::new(c)))
            } else {
                Ok(ResultRecord::Entry(EntryRecord {
                    name: r.entry.path.to_string(),
                    kind: kind.as_str(),
                    weight: r.weight,
                }))
            }
        })
        .collect::<Result<_, String>>()?;
    let dropped = if rank {
        run.trace
            .dropped
            .iter()
            .map(|d| DroppedRecord {
                name: d.entry.path.to_string(),
                stage: d.stage,
                weight: d.weight,
                why: d.why.clone(),
            })
            .collect()
    } else {
        Vec::new()
    };
    let report = SelectionReport {
        query: composed.query,
        why: run.trace.stages,
        dropped,
        presets: presets.presets,
        results,
    };
    let yaml = serde_saphyr::to_string(&report).map_err(|e| e.to_string())?;
    emit!(out, "{}", yaml.trim_end());
    Ok(())
}
