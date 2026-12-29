//! `bunsen-tool summary`: the builds this binary can run, in brief: by
//! command, contract and publisher.
//!
//! One section per command that runs builds ([`SummaryKind`]: `images
//! classify`, `detect`, `segment` and `depth`, `language chat`, `generate` and
//! `decide`, and `speech transcribe`, `diarize` and `speak`); in each, the
//! builds grouped by their contract, then by their publisher (the first segment
//! of their name), each a line of details and its description wrapped below it:
//!
//! ```text
//! # bunsen-tool speech transcribe ...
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
    asr::pretrained::asr_kit_factories,
    diarization::pretrained::diarizer_kit_factories,
    tts::pretrained::tts_kit_factories,
    vad::pretrained::vad_kit_factories,
};
use bunsen::{
    data::{
        builds::KitFactory,
        catalog::{
            BunsenCatalogStack,
            CatalogName,
            ResolvedBuild,
            document::CatalogEntry,
            presets::ResolvedPresetSet,
            process_catalog,
        },
    },
    errors::{
        BunsenResult,
        sys_at,
    },
    kits::{
        images::{
            classification::pretrained::image_kit_factories,
            depth::pretrained::depth_kit_factories,
            detection::pretrained::detector_kit_factories,
            segmentation::pretrained::segmenter_kit_factories,
            support::pretrained::DensePredictorKitFactory,
        },
        language::decision::pretrained::decision_kit_factories,
    },
};
use bunsen_app::cache::human_bytes;
use clap::builder::PossibleValue;

use crate::language::LmFamily;

/// A command that runs builds, as `--kind` names it: its last word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SummaryKind {
    /// `images classify`.
    Classify,
    /// `images detect`.
    Detect,
    /// `images segment`.
    Segment,
    /// `images depth`.
    Depth,
    /// `language chat`.
    Chat,
    /// `language generate`.
    Generate,
    /// `language decide`.
    Decide,
    /// `speech transcribe`, with the VADs it finds speech regions with.
    #[cfg(feature = "speech")]
    Transcribe,
    /// `speech diarize`.
    #[cfg(feature = "speech")]
    Diarize,
    /// `speech speak`.
    #[cfg(feature = "speech")]
    Speak,
}

impl SummaryKind {
    /// Every kind this build has, in the summary's order: [`kinds`] lists
    /// them so.
    pub const ALL: &'static [Self] = &[
        Self::Classify,
        Self::Detect,
        Self::Segment,
        Self::Depth,
        Self::Chat,
        Self::Generate,
        Self::Decide,
        #[cfg(feature = "speech")]
        Self::Transcribe,
        #[cfg(feature = "speech")]
        Self::Diarize,
        #[cfg(feature = "speech")]
        Self::Speak,
    ];

    /// The kind's name, as `--kind` takes it (`detect`).
    pub fn name(self) -> &'static str {
        match self {
            Self::Classify => "classify",
            Self::Detect => "detect",
            Self::Segment => "segment",
            Self::Depth => "depth",
            Self::Chat => "chat",
            Self::Generate => "generate",
            Self::Decide => "decide",
            #[cfg(feature = "speech")]
            Self::Transcribe => "transcribe",
            #[cfg(feature = "speech")]
            Self::Diarize => "diarize",
            #[cfg(feature = "speech")]
            Self::Speak => "speak",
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
        let text = summary(&kinds, &*process_catalog()?, self.width);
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
    /// A kit's builds, under its kit name.
    fn of(kit: &dyn KitFactory) -> BunsenResult<Self> {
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

    /// A language model family's builds ([`LmFamily::rows`]), under its
    /// name; its description its first kit's.
    fn of_lm(family: LmFamily) -> BunsenResult<Self> {
        Ok(Self {
            name: family.name(),
            description: family
                .kits()?
                .first()
                .and_then(|kit| kit.providers().first().map(|p| p.description().to_string()))
                .unwrap_or_default(),
            builds: family.rows()?.into_iter().map(|(_, b)| b).collect(),
        })
    }

    /// Each of `kits`' families, in order.
    fn each(kits: Vec<Box<dyn KitFactory>>) -> BunsenResult<Vec<Self>> {
        kits.iter().map(|kit| Self::of(kit.as_ref())).collect()
    }
}

/// The commands that run builds, and the families each one loads.
///
/// # Errors
/// As a family's default factory, if two of its providers share a name.
pub fn kinds() -> BunsenResult<Vec<Kind>> {
    let lm_families = |runs: fn(LmFamily) -> bool| -> BunsenResult<Vec<Family>> {
        LmFamily::ALL
            .into_iter()
            .filter(|&f| runs(f))
            .map(Family::of_lm)
            .collect()
    };
    let dense = |kits: Vec<Box<dyn DensePredictorKitFactory>>| -> BunsenResult<Vec<Family>> {
        kits.iter().map(|kit| Family::of(kit.as_ref())).collect()
    };
    let mut kinds = Vec::new();
    kinds.extend([
        Kind {
            kind: SummaryKind::Classify,
            command: "images classify",
            title: "Image Classification",
            families: image_kit_factories()?
                .iter()
                .map(|kit| Family::of(kit.as_ref()))
                .collect::<BunsenResult<_>>()?,
        },
        Kind {
            kind: SummaryKind::Detect,
            command: "images detect",
            title: "Object Detection",
            families: dense(detector_kit_factories()?)?,
        },
        Kind {
            kind: SummaryKind::Segment,
            command: "images segment",
            title: "Semantic Segmentation",
            families: dense(segmenter_kit_factories()?)?,
        },
        Kind {
            kind: SummaryKind::Depth,
            command: "images depth",
            title: "Depth Estimation",
            families: dense(depth_kit_factories()?)?,
        },
        Kind {
            kind: SummaryKind::Chat,
            command: "language chat",
            title: "Chat and Text Generation",
            families: lm_families(|_| true)?,
        },
        Kind {
            kind: SummaryKind::Generate,
            command: "language generate",
            title: "Text Continuation",
            families: lm_families(LmFamily::generates)?,
        },
        Kind {
            kind: SummaryKind::Decide,
            command: "language decide",
            title: "Typed Decisions",
            families: Family::each(decision_kit_factories()?)?,
        },
    ]);
    #[cfg(feature = "speech")]
    {
        let mut transcribe = Family::each(asr_kit_factories()?)?;
        transcribe.extend(Family::each(vad_kit_factories()?)?);
        kinds.push(Kind {
            kind: SummaryKind::Transcribe,
            command: "speech transcribe",
            title: "Automated Speech Recognition",
            families: transcribe,
        });
        kinds.push(Kind {
            kind: SummaryKind::Diarize,
            command: "speech diarize",
            title: "Speaker Diarization",
            families: Family::each(diarizer_kit_factories()?)?,
        });
        kinds.push(Kind {
            kind: SummaryKind::Speak,
            command: "speech speak",
            title: "Text to Speech",
            families: Family::each(tts_kit_factories()?)?,
        });
    }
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
    let facts = build.facts();
    let mut parts = Vec::new();
    let mut files: Vec<String> = facts.size.map(human_bytes).into_iter().collect();
    files.extend(facts.dtypes);
    if !files.is_empty() {
        parts.push(files.join(" "));
    }
    parts.extend(presets_details(&build.presets));
    parts.join("; ")
}

/// Its axes on one line ([`ResolvedPresetSet::axes_line`]); then the presets
/// on no axis, `+{preset}`, starred when they apply unless selected over.
fn presets_details(set: &ResolvedPresetSet) -> Vec<String> {
    let mut parts: Vec<String> = set.axes_line().into_iter().collect();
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
        let text = summary(&kinds, &*process_catalog().unwrap(), 75);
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
