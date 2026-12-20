//! Link labels in doc comments, and the definitions that end each doc comment
//! that uses them.
//!
//! A label is `[mp:<concept>]`, `[mp:<concept>/<section>]` (a concept's page,
//! or a section of it) or `[ref:<key>]` (a work of the bibliography), used as
//! a Markdown reference link: `[The Residual Unit][mp:residual_unit]`,
//! `[He et al. 2016][ref:he2016]`. Labels in code (fences and inline spans)
//! are text, not labels.
//!
//! A doc comment is a run of lines at one indentation: `///` lines and
//! fragment includes, `#[doc = architecture_doc!("<concept>/<section>")]`
//! ([`INCLUDE_MACRO`]); or, for a module's own docs, `//!` lines and
//! `#![doc = architecture_doc!(..)]`. The definitions of the labels it uses,
//! in its own lines and in the fragments it includes, sit at its end, after
//! a blank line, one per label, sorted, and only this tool writes them.

use std::collections::BTreeSet;

/// The label prefixes this tool owns.
pub const PREFIXES: [&str; 2] = ["mp:", "ref:"];

/// The macro a doc attribute includes a fragment by:
/// `#[doc = architecture_doc!("pyramid_fusion/summary")]`.
pub const INCLUDE_MACRO: &str = "architecture_doc!";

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

/// A source file with its doc comments' definitions rewritten.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rewrite {
    /// The rewritten source.
    pub text: String,

    /// Every label use in the file's own lines, in order.
    pub uses: Vec<LabelUse>,

    /// Every fragment include, in order.
    pub includes: Vec<FragmentInclude>,
}

/// Rewrites the definitions of every doc comment in `text` that uses a label
/// or defines one: its old definitions go, and if it uses labels, it ends
/// with a blank line and one definition per label `resolve` knows. The
/// labels of an included fragment are `included(id)`'s, and count as the
/// doc comment's. A doc comment with neither is left as it is.
pub fn rewrite(
    text: &str,
    resolve: impl Fn(&str) -> Option<String>,
    included: impl Fn(&str) -> Vec<String>,
) -> Rewrite {
    let lines: Vec<&str> = text.lines().collect();
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut uses = Vec::new();
    let mut includes = Vec::new();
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
        let prefix = format!("{}{}", &lines[i][..head.0], head.1);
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
            let definitions: Vec<String> = labels
                .iter()
                .filter_map(|label| resolve(label).map(|url| format!("{prefix} [{label}]: {url}")))
                .collect();
            if !definitions.is_empty() {
                out.push(prefix.clone());
                out.extend(definitions);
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
    }
}

/// A line of a doc comment.
#[derive(Clone, Debug, PartialEq, Eq)]
enum RunLine<'a> {
    /// A `///` or `//!` line's Markdown, past the marker and its one space.
    Doc(&'a str),

    /// A fragment include, by id.
    Include(String),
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
        include_id(rest).map(|id| ((indent, "///"), RunLine::Include(id)))
    } else if let Some(rest) = trimmed.strip_prefix("#![") {
        include_id(rest).map(|id| ((indent, "//!"), RunLine::Include(id)))
    } else {
        None
    }
}

/// The fragment id of an include attribute, past its `#[` or `#![`:
/// `doc = architecture_doc!("<id>")]`.
fn include_id(rest: &str) -> Option<String> {
    let rest = rest.strip_prefix("doc")?.trim_start().strip_prefix('=')?;
    let rest = rest.trim_start().strip_prefix(INCLUDE_MACRO)?;
    let rest = rest.trim_start().strip_prefix("(\"")?;
    let (id, rest) = rest.split_once('"')?;
    (rest.trim_end() == ")]").then(|| id.to_string())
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
    fn test_markdown_lines() {
        let mut markdown = MarkdownLines::default();
        assert_eq!(
            markdown.scan("See [x][mp:a/b], `[y][ref:c]`."),
            MarkdownLine::Text(vec!["mp:a/b".into()])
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
