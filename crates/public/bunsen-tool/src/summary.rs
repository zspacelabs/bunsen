//! `bunsen-tool summary`: the builds this binary can run, in brief: by
//! command, contract and publisher.
//!
//! One section per command that runs builds ([`SummaryKind`]: `asr`, `tts`,
//! `chat`, `generate`, `decide`, and `images classify`, `detect`, `segment`
//! and `depth`); in each, the builds grouped by their contract, then by their
//! publisher (the first segment of their name), each a line of details and its
//! description wrapped below it:
//!
//! ```text
//! # bunsen-tool asr ...
//! # Automated Speech Recognition
//!
//! # contract: parakeet-asr
//! # A Parakeet TDT speech recognizer: a Phonon-2 archive, or transformers'
//! # safetensors and its tokenizer.
//! # publisher: fermion - FermionResearch, Phonon's authors.
//!
//! * fermion/phonon-2: [163.5 MB]
//!   - phonon
//!   Phonon-2: parakeet-tdt-0.6b-v3 with a five-value encoder, English.
//! ```
//!
//! A build's details are its size, its dtypes, each preset axis with its
//! default starred, and any preset on no axis; its aliases, when it has
//! any, are a line of their own below it.

#[cfg(feature = "speech")]
use bunsen::kits::speech::{
    asr::{
        parakeet::pretrained::default_parakeet_factory,
        qwen3_asr::pretrained::default_qwen3_asr_factory,
        voxtral::pretrained::default_voxtral_factory,
        whisper::pretrained::default_whisper_factory,
    },
    diarization::sortformer::pretrained::default_sortformer_factory,
    tts::{
        qwen3_tts::pretrained::default_qwen3_tts_factory,
        zonos3::pretrained::default_zonos3_factory,
    },
    vad::silero_vad::pretrained::default_silero_factory,
};
use bunsen::{
    data::{
        builds::{
            BuildFactory,
            ConstructInit,
        },
        catalog::{
            BunsenCatalogStack,
            CatalogName,
            ResolvedBuild,
            builtin_stack,
            document::CatalogEntry,
            presets::ResolvedPresetSet,
        },
    },
    errors::{
        BunsenResult,
        sys_at,
    },
    kits::{
        images::{
            classification::pretrained::{
                ImageKitFactory,
                image_kit_factories,
            },
            depth::yolo::pretrained::default_yolo_depth_factory,
            detection::yolo::pretrained::default_yolo_det_factory,
            segmentation::yolo::pretrained::default_yolo_sem_factory,
        },
        language::{
            decision::laya::pretrained::default_laya_factory,
            generation::{
                gemma::pretrained::default_gemma_factory,
                llama::pretrained::default_llama_factory,
                nanochat::pretrained::default_nanochat_factory,
                olmo::pretrained::{
                    default_olmicro_factory,
                    default_olmoe_factory,
                },
                qwen3::pretrained::default_qwen3_factory,
                qwen3_5::pretrained::default_qwen3_5_factory,
            },
        },
    },
};
use bunsen_app::cache::human_bytes;
use clap::builder::PossibleValue;

/// A command that runs builds, as `--kind` names it: its last word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SummaryKind {
    /// `asr`.
    #[cfg(feature = "speech")]
    Asr,
    /// `tts`.
    #[cfg(feature = "speech")]
    Tts,
    /// `chat`.
    Chat,
    /// `generate`.
    Generate,
    /// `decide`.
    Decide,
    /// `images classify`.
    Classify,
    /// `images detect`.
    Detect,
    /// `images segment`.
    Segment,
    /// `images depth`.
    Depth,
}

impl SummaryKind {
    /// Every kind this build has, in the summary's order: [`kinds`] lists
    /// them so.
    pub const ALL: &'static [Self] = &[
        #[cfg(feature = "speech")]
        Self::Asr,
        #[cfg(feature = "speech")]
        Self::Tts,
        Self::Chat,
        Self::Generate,
        Self::Decide,
        Self::Classify,
        Self::Detect,
        Self::Segment,
        Self::Depth,
    ];

    /// The kind's name, as `--kind` takes it (`detect`).
    pub fn name(self) -> &'static str {
        match self {
            #[cfg(feature = "speech")]
            Self::Asr => "asr",
            #[cfg(feature = "speech")]
            Self::Tts => "tts",
            Self::Chat => "chat",
            Self::Generate => "generate",
            Self::Decide => "decide",
            Self::Classify => "classify",
            Self::Detect => "detect",
            Self::Segment => "segment",
            Self::Depth => "depth",
        }
    }
}

impl clap::ValueEnum for SummaryKind {
    fn value_variants<'a>() -> &'a [Self] {
        Self::ALL
    }

    fn to_possible_value(&self) -> Option<PossibleValue> {
        Some(PossibleValue::new(self.name()))
    }
}

/// `bunsen-tool summary`'s flags.
#[derive(clap::Args, Debug)]
pub struct SummaryCommand {
    /// The column descriptions wrap at; 0 does not wrap.
    #[arg(long, default_value_t = 75)]
    width: usize,

    /// One command's builds alone, by its last word (`detect` for `images
    /// detect`).
    #[arg(long, value_enum)]
    kind: Option<SummaryKind>,
}

impl SummaryCommand {
    /// Writes the summary to stdout.
    pub fn run(&self) -> BunsenResult<()> {
        let mut kinds = kinds()?;
        if let Some(only) = self.kind {
            kinds.retain(|k| k.kind == only);
        }
        let text = summary(&kinds, &builtin_stack()?, self.width);
        use std::io::Write;
        std::io::stdout()
            .write_all(text.as_bytes())
            .map_err(sys_at("write to", "stdout"))
    }
}

/// A command that runs builds, `asr`, `chat` or `images detect`, and its
/// families.
pub struct Kind {
    /// The command, as `--kind` names it.
    pub kind: SummaryKind,

    /// The command's path under `bunsen-tool` (`images detect`).
    pub command: &'static str,

    /// What it does, as a title.
    pub title: &'static str,

    /// Its families, in order.
    pub families: Vec<Family>,
}

/// A family's builds, as its default factory lists them.
pub struct Family {
    /// The family's name.
    pub name: &'static str,

    /// Its first provider's description: what the family loads.
    pub description: String,

    /// The builds its factory lists, in order.
    pub builds: Vec<ResolvedBuild>,
}

impl Family {
    fn of<H: ConstructInit>(
        name: &'static str,
        factory: BuildFactory<H>,
    ) -> Self {
        Self {
            name,
            description: factory
                .providers()
                .first()
                .map(|p| p.description().to_string())
                .unwrap_or_default(),
            builds: factory.list().into_iter().map(|(_, b)| b).collect(),
        }
    }

    /// An image classification kit's builds, under its kit name.
    fn of_image_kit(kit: &dyn ImageKitFactory) -> BunsenResult<Self> {
        Ok(Self {
            name: kit.kit(),
            description: kit
                .providers()
                .first()
                .map(|p| p.description().to_string())
                .unwrap_or_default(),
            builds: kit.rows()?.into_iter().map(|(_, b)| b).collect(),
        })
    }
}

/// The commands that run builds, and the families each one loads.
///
/// # Errors
/// As a family's default factory, if two of its providers share a name.
pub fn kinds() -> BunsenResult<Vec<Kind>> {
    let mut kinds = Vec::new();
    #[cfg(feature = "speech")]
    kinds.push(Kind {
        kind: SummaryKind::Asr,
        command: "asr",
        title: "Automated Speech Recognition",
        families: vec![
            Family::of("parakeet", default_parakeet_factory()?),
            Family::of("qwen3-asr", default_qwen3_asr_factory()?),
            Family::of("voxtral", default_voxtral_factory()?),
            Family::of("whisper", default_whisper_factory()?),
            Family::of("sortformer", default_sortformer_factory()?),
            Family::of("silero-vad", default_silero_factory()?),
        ],
    });
    #[cfg(feature = "speech")]
    kinds.push(Kind {
        kind: SummaryKind::Tts,
        command: "tts",
        title: "Text to Speech",
        families: vec![
            Family::of("zonos3", default_zonos3_factory()?),
            Family::of("qwen3-tts", default_qwen3_tts_factory()?),
        ],
    });
    kinds.extend([
        Kind {
            kind: SummaryKind::Chat,
            command: "chat",
            title: "Chat and Text Generation",
            families: vec![
                Family::of("qwen3", default_qwen3_factory()?),
                Family::of("qwen3.5", default_qwen3_5_factory()?),
                Family::of("gemma", default_gemma_factory()?),
                Family::of("llama", default_llama_factory()?),
                Family::of("nanochat", default_nanochat_factory()?),
                Family::of("olmo", default_olmoe_factory()?),
            ],
        },
        Kind {
            kind: SummaryKind::Generate,
            command: "generate",
            title: "Text Continuation",
            families: vec![
                Family::of("olmo", default_olmicro_factory()?),
                Family::of("olmo", default_olmoe_factory()?),
                Family::of("llama", default_llama_factory()?),
                Family::of("qwen3", default_qwen3_factory()?),
                Family::of("qwen3.5", default_qwen3_5_factory()?),
                Family::of("gemma", default_gemma_factory()?),
            ],
        },
        Kind {
            kind: SummaryKind::Decide,
            command: "decide",
            title: "Typed Decisions",
            families: vec![Family::of("laya", default_laya_factory()?)],
        },
        Kind {
            kind: SummaryKind::Classify,
            command: "images classify",
            title: "Image Classification",
            families: image_kit_factories()?
                .iter()
                .map(|kit| Family::of_image_kit(kit.as_ref()))
                .collect::<BunsenResult<_>>()?,
        },
        Kind {
            kind: SummaryKind::Detect,
            command: "images detect",
            title: "Object Detection",
            families: vec![Family::of("yolo", default_yolo_det_factory()?)],
        },
        Kind {
            kind: SummaryKind::Segment,
            command: "images segment",
            title: "Semantic Segmentation",
            families: vec![Family::of("yolo-sem", default_yolo_sem_factory()?)],
        },
        Kind {
            kind: SummaryKind::Depth,
            command: "images depth",
            title: "Depth Estimation",
            families: vec![Family::of("yolo-depth", default_yolo_depth_factory()?)],
        },
    ]);
    Ok(kinds)
}

/// A build and the family that lists it.
type Listed<'a> = (&'a Family, &'a ResolvedBuild);

/// Builds under one header: its name and description, and the builds, in
/// the order they were listed.
struct Group<'a> {
    name: String,
    description: String,
    builds: Vec<Listed<'a>>,
}

/// `builds` grouped under `header`'s name and description, in the order
/// each name first appears.
fn group_by<'a>(
    builds: impl IntoIterator<Item = Listed<'a>>,
    header: impl Fn(Listed<'a>) -> (String, String),
) -> Vec<Group<'a>> {
    let mut groups: Vec<Group<'a>> = Vec::new();
    for listed in builds {
        let (name, description) = header(listed);
        match groups.iter_mut().find(|g| g.name == name) {
            Some(group) => group.builds.push(listed),
            None => groups.push(Group {
                name,
                description,
                builds: vec![listed],
            }),
        }
    }
    groups
}

/// The description of the entry `name` in `stack`, when it is a namespace
/// or a contract and has one.
fn entry_description(
    stack: &BunsenCatalogStack,
    name: &CatalogName,
) -> Option<String> {
    match stack.declaration(name)?.body() {
        CatalogEntry::Namespace(ns) => ns.description.clone(),
        CatalogEntry::Contract(c) => Some(c.description.clone()),
        _ => None,
    }
}

/// A build's contract header: the top contract it is under (`qwen3-asr` for
/// `$contracts/qwen3-asr/probed`) and its description; for a build with
/// none, its family's name and description.
fn contract_header(
    stack: &BunsenCatalogStack,
    (family, build): Listed<'_>,
) -> (String, String) {
    let top = build
        .contract
        .as_ref()
        .and_then(|c| c.segments().get(..2))
        .and_then(|s| CatalogName::parse(&s.join("/")).ok());
    match top {
        Some(top) => (
            top.leaf().to_string(),
            entry_description(stack, &top).unwrap_or_default(),
        ),
        None => (family.name.to_string(), family.description.clone()),
    }
}

/// A build's publisher header: the first segment of its name, and that
/// namespace's description.
fn publisher_header(
    stack: &BunsenCatalogStack,
    (_, build): Listed<'_>,
) -> (String, String) {
    let publisher = build.name.segments()[0].clone();
    let description = CatalogName::parse(&publisher)
        .ok()
        .and_then(|name| entry_description(stack, &name))
        .unwrap_or_default();
    (publisher, description)
}

/// The summary's text: for each kind, its command and title, then its
/// builds by contract and publisher, descriptions wrapped at `width`.
pub fn summary(
    kinds: &[Kind],
    stack: &BunsenCatalogStack,
    width: usize,
) -> String {
    let mut out = String::new();
    for (i, kind) in kinds.iter().enumerate() {
        if i > 0 {
            out.push('\n');
        }
        out.push_str(&format!(
            "# bunsen-tool {} ...\n# {}\n",
            kind.command, kind.title
        ));
        let listed = kind
            .families
            .iter()
            .flat_map(|f| f.builds.iter().map(move |b| (f, b)));
        for contract in group_by(listed, |l| contract_header(stack, l)) {
            out.push('\n');
            out.push_str(&format!("# contract: {}\n", contract.name));
            for line in wrap(contract.description.trim(), width.saturating_sub(2)) {
                out.push_str(&format!("# {line}\n"));
            }
            let publishers = group_by(contract.builds, |l| publisher_header(stack, l));
            for (j, publisher) in publishers.iter().enumerate() {
                if j > 0 {
                    out.push('\n');
                }
                out.push_str(&header(
                    "publisher",
                    &publisher.name,
                    &publisher.description,
                ));
                for (_, build) in &publisher.builds {
                    out.push_str(&format!("\n* {}: [{}]\n", build.name, build_details(build)));
                    if !build.aliases.is_empty() {
                        let aliases: Vec<&str> = build.aliases.iter().map(|a| a.leaf()).collect();
                        out.push_str(&format!("  - {}\n", aliases.join(", ")));
                    }
                    for line in wrap(build.description.trim(), width.saturating_sub(2)) {
                        out.push_str(&format!("  {line}\n"));
                    }
                }
            }
        }
    }
    out
}

/// `# {what}: {name} - {description}`, without ` - ` when there is no
/// description.
fn header(
    what: &str,
    name: &str,
    description: &str,
) -> String {
    match description.trim() {
        "" => format!("# {what}: {name}\n"),
        description => format!("# {what}: {name} - {description}\n"),
    }
}

/// A build's details: its size and dtypes, and its presets
/// ([`presets_details`]).
fn build_details(build: &ResolvedBuild) -> String {
    let resources = build.resource_set();
    let mut parts = Vec::new();
    let mut files: Vec<String> = resources.size().map(human_bytes).into_iter().collect();
    files.extend(
        resources
            .dtypes()
            .into_iter()
            .map(|d| short_dtype(d).to_string()),
    );
    if !files.is_empty() {
        parts.push(files.join(" "));
    }
    parts.extend(presets_details(&build.presets));
    parts.join("; ")
}

/// Each axis, `{axis}: {member}|..`, its default starred when it offers more
/// than one; then the presets on no axis, `+{preset}`, starred when they
/// apply unless selected over.
fn presets_details(set: &ResolvedPresetSet) -> Vec<String> {
    let mut parts: Vec<String> = set
        .axes
        .iter()
        .map(|a| {
            let members: Vec<String> = a
                .offers
                .iter()
                .map(|m| {
                    if !a.is_fixed() && *m == a.default {
                        format!("*{m}")
                    } else {
                        m.clone()
                    }
                })
                .collect();
            format!("{}: {}", a.axis.name.leaf(), members.join("|"))
        })
        .collect();
    let other: Vec<String> = set
        .presets
        .iter()
        .map(|p| &p.name)
        .filter(|n| set.axis_of(n).is_none())
        .map(|n| {
            if set.default.contains(n) {
                format!("+*{n}")
            } else {
                format!("+{n}")
            }
        })
        .collect();
    if !other.is_empty() {
        parts.push(other.join(" "));
    }
    parts
}

/// The usual short name of a dtype (`bf16` for `bfloat16`).
fn short_dtype(dtype: &str) -> &str {
    match dtype {
        "float64" => "f64",
        "float32" => "f32",
        "float16" => "f16",
        "bfloat16" => "bf16",
        other => other,
    }
}

/// `text`'s words in lines of at most `width` characters, a longer word on
/// its own; one line when `width` is 0.
fn wrap(
    text: &str,
    width: usize,
) -> Vec<String> {
    let mut lines = Vec::new();
    let mut line = String::new();
    for word in text.split_whitespace() {
        if !line.is_empty() && width > 0 && line.chars().count() + 1 + word.chars().count() > width
        {
            lines.push(std::mem::take(&mut line));
        }
        if !line.is_empty() {
            line.push(' ');
        }
        line.push_str(word);
    }
    if !line.is_empty() {
        lines.push(line);
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wrap() {
        assert_eq!(wrap("a bb ccc dddd", 6), ["a bb", "ccc", "dddd"]);
        assert_eq!(wrap("a bb ccc", 0), ["a bb ccc"]);
        assert_eq!(wrap("  ", 10), Vec::<String>::new());
        assert_eq!(wrap("toolongword x", 4), ["toolongword", "x"]);
    }

    /// `--kind` takes exactly the kinds [`kinds`] lists, in its order.
    #[test]
    fn test_kind_names_are_the_listed_kinds() {
        let listed: Vec<SummaryKind> = kinds().unwrap().iter().map(|k| k.kind).collect();
        assert_eq!(listed, SummaryKind::ALL);
    }

    /// Every kind heads its section; in its section every build is listed
    /// once, by its full name, under its contract and publisher;
    /// descriptions fit the width; axes star their default.
    #[cfg(feature = "speech")]
    #[test]
    fn test_summary() {
        let kinds = kinds().unwrap();
        let text = summary(&kinds, &builtin_stack().unwrap(), 75);
        for kind in &kinds {
            let head = format!("# bunsen-tool {} ...\n# {}\n", kind.command, kind.title);
            let start = text.find(&head).unwrap_or_else(|| panic!("{head}: {text}"));
            let rest = &text[start + head.len()..];
            let section = &rest[..rest.find("# bunsen-tool ").unwrap_or(rest.len())];
            for family in &kind.families {
                for build in &family.builds {
                    assert_eq!(
                        section.matches(&format!("\n* {}: [", build.name)).count(),
                        1,
                        "{}: {}",
                        kind.command,
                        build.name
                    );
                }
            }
        }
        assert!(
            text.contains(
                "# contract: parakeet-asr\n\
                 # A Parakeet TDT speech recognizer: a Phonon-2 archive, or transformers'\n\
                 # safetensors and its tokenizer.\n\
                 # publisher: fermion - FermionResearch, Phonon's authors.\n\n\
                 * fermion/phonon-2: [163.5 MB]\n  - phonon\n  Phonon-2: "
            ),
            "{text}"
        );
        // qwen3-asr's sub-contracts fold into one.
        assert_eq!(text.matches("# contract: qwen3-asr\n").count(), 1, "{text}");
        assert!(text.contains("task: *transcribe|translate"), "{text}");
        assert!(text.contains("]\n  - sortformer-v2\n"), "{text}");
        assert!(!text.contains("- \n"), "{text}");
        // Descriptions fit the width: builds' and contracts'.
        for line in text.lines().filter(|l| {
            l.starts_with("  ") || l.starts_with("# ") && !l.starts_with("# publisher:")
        }) {
            assert!(line.chars().count() <= 75, "{line}");
        }
    }
}
