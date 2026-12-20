//! Link labels in doc comments, and the definitions that end each doc comment
//! that uses them.
//!
//! A label is `[mp:<concept>]`, `[mp:<concept>/<section>]` (a concept's page,
//! or a section of it) or `[ref:<key>]` (a work of the bibliography), used as
//! a Markdown reference link: `[The Residual Unit][mp:residual_unit]`,
//! `[He et al. 2016][ref:he2016]`; or `[fig:<name>]`, a figure, used as a
//! Markdown reference image in a fragment: `![Post and pre][fig:post_vs_pre]`.
//! Labels in code (fences and inline spans) are text, not labels.
//!
//! A doc comment is a run of lines at one indentation: `///` lines and
//! fragment includes, `#[doc = architecture_doc!("<concept>/<section>")]`
//! ([`INCLUDE_MACRO`]); or, for a module's own docs, `//!` lines and
//! `#![doc = architecture_doc!(..)]`. The definitions of the labels it uses,
//! in its own lines and in the fragments it includes, sit at its end, after
//! a blank line, one per label, sorted, and only this tool writes them. A
//! figure's definition is an attribute, after the others:
//! `#[doc = embed_doc_image::embed_image!("fig:<name>", "<file>")]`
//! ([`EMBED_MACRO`]), which embeds the figure's file as a data URI.

use std::collections::BTreeSet;

/// The label prefixes this tool owns.
pub const PREFIXES: [&str; 3] = ["mp:", "ref:", FIGURE_PREFIX];

/// A figure's label prefix: `![..][fig:<name>]`.
pub const FIGURE_PREFIX: &str = "fig:";

/// The macro a doc attribute includes a fragment by:
/// `#[doc = architecture_doc!("pyramid_fusion/summary")]`.
pub const INCLUDE_MACRO: &str = "architecture_doc!";

/// The macro a doc attribute defines a figure's label by, its file embedded
/// as a data URI:
/// `#[doc = embed_doc_image::embed_image!("fig:<name>", "<file>")]`, the
/// file's path relative to the crate's manifest.
pub const EMBED_MACRO: &str = "embed_doc_image::embed_image!";

/// One use of a label.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LabelUse {
    /// The label, prefix and all: `mp:residual_unit`.
    pub label: String,

    /// Its line, from 1.
    pub line: usize,
}

/// One fragment include.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FragmentInclude {
    /// The fragment's id: `<concept>/<section>`.
    pub id: String,

    /// Its line, from 1.
    pub line: usize,
}

/// One figure a doc comment embeds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FigureEmbed {
    /// The figure's name: `post_vs_pre` for `[fig:post_vs_pre]`.
    pub name: String,

    /// The doc comment's first line, from 1.
    pub line: usize,
}

/// A source file with its doc comments' definitions rewritten.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rewrite {
    /// The rewritten source.
    pub text: String,

    /// Every label use in the file's own lines, in order.
    pub uses: Vec<LabelUse>,

    /// Every fragment include, in order.
    pub includes: Vec<FragmentInclude>,

    /// Every figure the rewritten source embeds, in order.
    pub embeds: Vec<FigureEmbed>,
}

/// Rewrites the definitions of every doc comment in `text` that uses a label
/// or defines one: its old definitions go, and if it uses labels, it ends
/// with a blank line and one definition per label `resolve` knows, a
/// figure's ([`EMBED_MACRO`], `resolve` giving its file) after the others.
/// The labels of an included fragment are `included(id)`'s, and count as
/// the doc comment's. A doc comment with neither is left as it is.
pub fn rewrite(
    text: &str,
    resolve: impl Fn(&str) -> Option<String>,
    included: impl Fn(&str) -> Vec<String>,
) -> Rewrite {
    let lines: Vec<&str> = text.lines().collect();
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut uses = Vec::new();
    let mut includes = Vec::new();
    let mut embeds = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let Some((head, _)) = run_line(lines[i]) else {
            out.push(lines[i].to_string());
            i += 1;
            continue;
        };
        let mut end = i + 1;
        while end < lines.len() && run_line(lines[end]).is_some_and(|(key, _)| key == head) {
            end += 1;
        }
        let indent = &lines[i][..head.0];
        let prefix = format!("{indent}{}", head.1);
        let mut kept: Vec<(&str, bool)> = Vec::new();
        let mut labels = BTreeSet::new();
        let mut defined = false;
        let mut markdown = MarkdownLines::default();
        for (n, line) in lines.iter().enumerate().take(end).skip(i) {
            match run_line(line).map(|(_, kind)| kind) {
                Some(RunLine::Include(id)) => {
                    labels.extend(included(&id));
                    includes.push(FragmentInclude { id, line: n + 1 });
                    kept.push((line, false));
                }
                Some(RunLine::Embed) => defined = true,
                Some(RunLine::Doc(body)) => {
                    match markdown.scan(body) {
                        MarkdownLine::Definition(_) => {
                            defined = true;
                            continue;
                        }
                        MarkdownLine::Text(found) => {
                            for label in found {
                                uses.push(LabelUse {
                                    label: label.clone(),
                                    line: n + 1,
                                });
                                labels.insert(label);
                            }
                        }
                        MarkdownLine::Code => {}
                    }
                    kept.push((line, body.trim().is_empty()));
                }
                None => unreachable!("a run holds only its own lines"),
            }
        }
        if labels.is_empty() && !defined {
            out.extend(lines[i..end].iter().map(|l| l.to_string()));
        } else {
            while kept.last().is_some_and(|&(_, blank)| blank) {
                kept.pop();
            }
            out.extend(kept.iter().map(|(l, _)| l.to_string()));
            let mut definitions = Vec::new();
            let mut figures = Vec::new();
            for label in &labels {
                let Some(target) = resolve(label) else {
                    continue;
                };
                match label.strip_prefix(FIGURE_PREFIX) {
                    Some(name) => {
                        let bang = if head.1 == "//!" { "!" } else { "" };
                        figures.push(format!(
                            "{indent}#{bang}[doc = {EMBED_MACRO}(\"{label}\", \"{target}\")]"
                        ));
                        embeds.push(FigureEmbed {
                            name: name.to_string(),
                            line: i + 1,
                        });
                    }
                    None => definitions.push(format!("{prefix} [{label}]: {target}")),
                }
            }
            if !definitions.is_empty() || !figures.is_empty() {
                out.push(prefix.clone());
                out.extend(definitions);
                out.extend(figures);
            }
        }
        i = end;
    }
    let mut text_out = out.join("\n");
    if text.ends_with('\n') {
        text_out.push('\n');
    }
    Rewrite {
        text: text_out,
        uses,
        includes,
        embeds,
    }
}

/// A line of a doc comment.
#[derive(Clone, Debug, PartialEq, Eq)]
enum RunLine<'a> {
    /// A `///` or `//!` line's Markdown, past the marker and its one space.
    Doc(&'a str),

    /// A fragment include, by id.
    Include(String),

    /// A figure's definition ([`EMBED_MACRO`]), which this tool writes.
    Embed,
}

/// A doc-comment line's run key (its indentation length and marker, `///`
/// or `//!`; an include takes the marker of its attribute's style), and
/// what it holds.
fn run_line(line: &str) -> Option<((usize, &'static str), RunLine<'_>)> {
    let trimmed = line.trim_start();
    let indent = line.len() - trimmed.len();
    if let Some(rest) = trimmed.strip_prefix("///")
        && !rest.starts_with('/')
    {
        Some(((indent, "///"), RunLine::Doc(doc_text(rest))))
    } else if let Some(rest) = trimmed.strip_prefix("//!") {
        Some(((indent, "//!"), RunLine::Doc(doc_text(rest))))
    } else if let Some(rest) = trimmed.strip_prefix("#[") {
        doc_attribute(rest).map(|kind| ((indent, "///"), kind))
    } else if let Some(rest) = trimmed.strip_prefix("#![") {
        doc_attribute(rest).map(|kind| ((indent, "//!"), kind))
    } else {
        None
    }
}

/// What a doc attribute of this tool's holds, past its `#[` or `#![`: an
/// include, `doc = architecture_doc!("<id>")]`, or a figure's definition,
/// `doc = embed_doc_image::embed_image!("fig:<name>", "<file>")]`.
fn doc_attribute(rest: &str) -> Option<RunLine<'static>> {
    let rest = rest.strip_prefix("doc")?.trim_start().strip_prefix('=')?;
    let rest = rest.trim_start();
    if let Some(rest) = rest.strip_prefix(INCLUDE_MACRO) {
        let rest = rest.trim_start().strip_prefix("(\"")?;
        let (id, rest) = rest.split_once('"')?;
        (rest.trim_end() == ")]").then(|| RunLine::Include(id.to_string()))
    } else {
        let rest = rest.strip_prefix(EMBED_MACRO)?.trim_start();
        let rest = rest.strip_prefix("(\"")?.strip_prefix(FIGURE_PREFIX)?;
        rest.trim_end().ends_with(")]").then_some(RunLine::Embed)
    }
}

/// A doc-comment line's Markdown, past the marker and its one space.
fn doc_text(rest: &str) -> &str {
    rest.strip_prefix(' ').unwrap_or(rest)
}

/// What a line of Markdown holds, for labels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MarkdownLine {
    /// A fence, or a line inside one.
    Code,

    /// A definition of a label this tool owns.
    Definition(String),

    /// Text, and the labels it uses outside inline code.
    Text(Vec<String>),
}

/// A scan of Markdown lines in order, which knows when it is inside a
/// fence.
#[derive(Clone, Debug, Default)]
pub struct MarkdownLines {
    fenced: bool,
}

impl MarkdownLines {
    /// What the next line holds.
    pub fn scan(
        &mut self,
        body: &str,
    ) -> MarkdownLine {
        let trimmed = body.trim_start();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            self.fenced = !self.fenced;
            MarkdownLine::Code
        } else if self.fenced {
            MarkdownLine::Code
        } else if let Some(label) = definition(body) {
            MarkdownLine::Definition(label)
        } else {
            MarkdownLine::Text(labels_in(body))
        }
    }
}

/// The label a Markdown line defines, if it is a definition of a label this
/// tool owns.
fn definition(body: &str) -> Option<String> {
    let rest = body.trim_start().strip_prefix('[')?;
    let (label, _) = rest.split_once("]:")?;
    is_label_body(label).then(|| label.to_string())
}

/// The labels the Markdown line uses, outside inline code.
fn labels_in(body: &str) -> Vec<String> {
    let mut labels = Vec::new();
    for prose in body.split('`').step_by(2) {
        for (at, _) in prose.match_indices('[') {
            let rest = &prose[at + 1..];
            if PREFIXES.iter().any(|p| rest.starts_with(p))
                && let Some((label, _)) = rest.split_once(']')
                && is_label_body(label)
            {
                labels.push(label.to_string());
            }
        }
    }
    labels
}

/// Whether `label` is a prefix and a name: lowercase ASCII, digits, `_`,
/// `-` and `/`.
fn is_label_body(label: &str) -> bool {
    PREFIXES.iter().any(|p| {
        label.strip_prefix(p).is_some_and(|name| {
            !name.is_empty()
                && name
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || "_-/".contains(c))
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn urls(label: &str) -> Option<String> {
        match label {
            "mp:residual_unit" => Some("https://b/c-residual.html".into()),
            "ref:he2016" => Some("https://arxiv.org/abs/1512.03385".into()),
            _ => None,
        }
    }

    fn no_fragments(_: &str) -> Vec<String> {
        Vec::new()
    }

    fn fragments(id: &str) -> Vec<String> {
        match id {
            "residual_unit/summary" => vec!["ref:he2016".into()],
            _ => Vec::new(),
        }
    }

    #[test]
    fn test_rewrite_appends_sorted_definitions() {
        let text = "\
    /// A unit.
    ///
    /// See [He et al. 2016][ref:he2016]; [The Residual Unit][mp:residual_unit].
    ///
    pub struct Unit;
";
        let rewrite = rewrite(text, urls, no_fragments);
        assert_eq!(
            rewrite.text,
            "\
    /// A unit.
    ///
    /// See [He et al. 2016][ref:he2016]; [The Residual Unit][mp:residual_unit].
    ///
    /// [mp:residual_unit]: https://b/c-residual.html
    /// [ref:he2016]: https://arxiv.org/abs/1512.03385
    pub struct Unit;
"
        );
        assert_eq!(
            rewrite.uses,
            [
                LabelUse {
                    label: "ref:he2016".into(),
                    line: 3
                },
                LabelUse {
                    label: "mp:residual_unit".into(),
                    line: 3
                },
            ]
        );
        assert_eq!(
            super::rewrite(&rewrite.text, urls, no_fragments).text,
            rewrite.text
        );
    }

    #[test]
    fn test_rewrite_drops_stale_definitions() {
        let text = "//! Text.\n//!\n//! [ref:gone]: https://x\n//! [other]: https://y\nfn f() {}\n";
        assert_eq!(
            rewrite(text, urls, no_fragments).text,
            "//! Text.\n//!\n//! [other]: https://y\nfn f() {}\n"
        );
        let text = "//! Text.\n//!\n//! [ref:gone]: https://x\nfn f() {}\n";
        assert_eq!(
            rewrite(text, urls, no_fragments).text,
            "//! Text.\nfn f() {}\n"
        );
    }

    #[test]
    fn test_rewrite_ignores_code() {
        let text = "/// `[mp:residual_unit]`\n/// ```text\n/// [ref:he2016]\n/// ```\n//// [mp:residual_unit]\nfn f() {}\n";
        let rewrite = rewrite(text, urls, no_fragments);
        assert_eq!(rewrite.text, text);
        assert!(rewrite.uses.is_empty());
    }

    #[test]
    fn test_rewrite_reports_unknown_labels() {
        let text = "/// [x][mp:gone/section]\nfn f() {}\n";
        let rewrite = rewrite(text, urls, no_fragments);
        assert_eq!(rewrite.text, text);
        assert_eq!(
            rewrite.uses,
            [LabelUse {
                label: "mp:gone/section".into(),
                line: 1
            }]
        );
    }

    #[test]
    fn test_rewrite_follows_outer_includes() {
        let text = "\
    /// A unit.
    ///
    /// ## Architecture
    ///
    #[doc = architecture_doc!(\"residual_unit/summary\")]
    ///
    /// See [The Residual Unit][mp:residual_unit].
    #[derive(Debug)]
    pub struct Unit;
";
        let rewrite = rewrite(text, urls, fragments);
        assert_eq!(
            rewrite.text,
            "\
    /// A unit.
    ///
    /// ## Architecture
    ///
    #[doc = architecture_doc!(\"residual_unit/summary\")]
    ///
    /// See [The Residual Unit][mp:residual_unit].
    ///
    /// [mp:residual_unit]: https://b/c-residual.html
    /// [ref:he2016]: https://arxiv.org/abs/1512.03385
    #[derive(Debug)]
    pub struct Unit;
"
        );
        assert_eq!(
            rewrite.uses,
            [LabelUse {
                label: "mp:residual_unit".into(),
                line: 7
            }]
        );
        assert_eq!(
            rewrite.includes,
            [FragmentInclude {
                id: "residual_unit/summary".into(),
                line: 5
            }]
        );
        assert_eq!(
            super::rewrite(&rewrite.text, urls, fragments).text,
            rewrite.text
        );
    }

    #[test]
    fn test_rewrite_follows_inner_includes() {
        // A module's docs that end on an include: the definitions follow it.
        let text = "\
//! Units.
//!
#![doc = architecture_doc!(\"residual_unit/summary\")]
#![doc = architecture_doc!(\"residual_unit/gone\")]

/// An item.
pub struct Unit;
";
        let rewrite = rewrite(text, urls, fragments);
        assert_eq!(
            rewrite.text,
            "\
//! Units.
//!
#![doc = architecture_doc!(\"residual_unit/summary\")]
#![doc = architecture_doc!(\"residual_unit/gone\")]
//!
//! [ref:he2016]: https://arxiv.org/abs/1512.03385

/// An item.
pub struct Unit;
"
        );
        assert!(rewrite.uses.is_empty());
        assert_eq!(
            rewrite
                .includes
                .iter()
                .map(|i| (i.id.as_str(), i.line))
                .collect::<Vec<_>>(),
            [("residual_unit/summary", 3), ("residual_unit/gone", 4)]
        );
    }

    #[test]
    fn test_rewrite_keeps_include_styles_apart() {
        // An outer include is not part of a `//!` run, nor an inner one of a
        // `///` run; nor is another attribute, or another indentation.
        let text = "\
//! Units.
#[doc = architecture_doc!(\"residual_unit/summary\")]
#[doc = \"text\"]
/// An item.
    #![doc = architecture_doc!(\"residual_unit/summary\")]
pub struct Unit;
";
        let rewrite = rewrite(text, urls, fragments);
        assert_eq!(
            rewrite.text,
            "\
//! Units.
#[doc = architecture_doc!(\"residual_unit/summary\")]
///
/// [ref:he2016]: https://arxiv.org/abs/1512.03385
#[doc = \"text\"]
/// An item.
    #![doc = architecture_doc!(\"residual_unit/summary\")]
    //!
    //! [ref:he2016]: https://arxiv.org/abs/1512.03385
pub struct Unit;
"
        );
    }

    #[test]
    fn test_rewrite_embeds_figures() {
        // A figure's definition is an embed, after the other definitions,
        // in the style of the doc comment; an old one is rewritten, and one
        // of a figure with no file goes. An embed of another label isn't
        // this tool's.
        let resolve = |label: &str| match label {
            "fig:passes" => Some("doc/architecture/fig/passes.svg".to_string()),
            _ => urls(label),
        };
        let figures = |id: &str| match id {
            "residual_unit/passes" => vec!["ref:he2016".into(), "fig:passes".into()],
            "residual_unit/gone" => vec!["fig:gone".into()],
            _ => Vec::new(),
        };
        let text = "\
//! Units.
#![doc = architecture_doc!(\"residual_unit/passes\")]
#![doc = embed_doc_image::embed_image!(\"fig:passes\", \"old/passes.svg\")]

    /// An item.
    #[doc = architecture_doc!(\"residual_unit/passes\")]
    #[doc = architecture_doc!(\"residual_unit/gone\")]
    ///
    #[doc = embed_doc_image::embed_image!(\"fig:gone\", \"doc/architecture/fig/gone.svg\")]
    #[doc = embed_doc_image::embed_image!(\"logo\", \"logo.png\")]
    pub struct Unit;
";
        let rewrite = rewrite(text, resolve, figures);
        assert_eq!(
            rewrite.text,
            "\
//! Units.
#![doc = architecture_doc!(\"residual_unit/passes\")]
//!
//! [ref:he2016]: https://arxiv.org/abs/1512.03385
#![doc = embed_doc_image::embed_image!(\"fig:passes\", \"doc/architecture/fig/passes.svg\")]

    /// An item.
    #[doc = architecture_doc!(\"residual_unit/passes\")]
    #[doc = architecture_doc!(\"residual_unit/gone\")]
    ///
    /// [ref:he2016]: https://arxiv.org/abs/1512.03385
    #[doc = embed_doc_image::embed_image!(\"fig:passes\", \"doc/architecture/fig/passes.svg\")]
    #[doc = embed_doc_image::embed_image!(\"logo\", \"logo.png\")]
    pub struct Unit;
"
        );
        assert_eq!(
            rewrite.embeds,
            [
                FigureEmbed {
                    name: "passes".into(),
                    line: 1
                },
                FigureEmbed {
                    name: "passes".into(),
                    line: 5
                },
            ]
        );
        assert_eq!(
            super::rewrite(&rewrite.text, resolve, figures).text,
            rewrite.text
        );
    }

    #[test]
    fn test_markdown_lines() {
        let mut markdown = MarkdownLines::default();
        assert_eq!(
            markdown.scan("See [x][mp:a/b], `[y][ref:c]`, ![z][fig:d]."),
            MarkdownLine::Text(vec!["mp:a/b".into(), "fig:d".into()])
        );
        assert_eq!(
            markdown.scan("[ref:c]: https://c"),
            MarkdownLine::Definition("ref:c".into())
        );
        assert_eq!(markdown.scan("```text"), MarkdownLine::Code);
        assert_eq!(markdown.scan("[ref:c]"), MarkdownLine::Code);
        assert_eq!(markdown.scan("```"), MarkdownLine::Code);
        assert_eq!(
            markdown.scan("[other]: https://o"),
            MarkdownLine::Text(Vec::new())
        );
    }
}
