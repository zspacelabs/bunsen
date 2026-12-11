//! Link labels in doc comments, and the definitions that end each doc comment
//! that uses them.
//!
//! A label is `[mp:<concept>]`, `[mp:<concept>/<section>]` (a concept's page,
//! or a section anchor on it) or `[ref:<key>]` (a work of the bibliography),
//! used as a Markdown reference link: `[The Residual Unit][mp:residual_unit]`,
//! `[He et al. 2016][ref:he2016]`. A doc comment is a run of `///` (or `//!`)
//! lines at one indentation; the definitions of the labels it uses sit at its
//! end, after a blank line, one per label, sorted, and only this tool writes
//! them. Labels in code (fences and inline spans) are text, not labels.

use std::collections::BTreeSet;

/// The label prefixes this tool owns.
pub const PREFIXES: [&str; 2] = ["mp:", "ref:"];

/// One use of a label.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LabelUse {
    /// The label, prefix and all: `mp:residual_unit`.
    pub label: String,

    /// Its line, from 1.
    pub line: usize,
}

/// A source file with its doc comments' definitions rewritten.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rewrite {
    /// The rewritten source.
    pub text: String,

    /// Every label use, in order.
    pub uses: Vec<LabelUse>,
}

/// Rewrites the definitions of every doc comment in `text` that uses a label
/// or defines one: its old definitions go, and if it uses labels, it ends
/// with a blank line and one definition per label `resolve` knows. A doc
/// comment with neither is left as it is.
pub fn rewrite(
    text: &str,
    resolve: impl Fn(&str) -> Option<String>,
) -> Rewrite {
    let lines: Vec<&str> = text.lines().collect();
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut uses = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let Some(head) = doc_prefix(lines[i]) else {
            out.push(lines[i].to_string());
            i += 1;
            continue;
        };
        let mut end = i + 1;
        while end < lines.len() && doc_prefix(lines[end]) == Some(head) {
            end += 1;
        }
        let prefix = &lines[i][..head.0 + head.1.len()];
        let mut kept: Vec<&str> = Vec::new();
        let mut labels = BTreeSet::new();
        let mut defined = false;
        let mut fenced = false;
        for (n, line) in lines.iter().enumerate().take(end).skip(i) {
            let body = doc_text(&line[prefix.len()..]);
            if body.trim_start().starts_with("```") || body.trim_start().starts_with("~~~") {
                fenced = !fenced;
            } else if !fenced && is_definition(body) {
                defined = true;
                continue;
            } else if !fenced {
                for label in labels_in(body) {
                    uses.push(LabelUse {
                        label: label.clone(),
                        line: n + 1,
                    });
                    labels.insert(label);
                }
            }
            kept.push(line);
        }
        if labels.is_empty() && !defined {
            out.extend(lines[i..end].iter().map(|l| l.to_string()));
        } else {
            while kept
                .last()
                .is_some_and(|l| doc_text(&l[prefix.len()..]).trim().is_empty())
            {
                kept.pop();
            }
            out.extend(kept.iter().map(|l| l.to_string()));
            let definitions: Vec<String> = labels
                .iter()
                .filter_map(|label| resolve(label).map(|url| format!("{prefix} [{label}]: {url}")))
                .collect();
            if !definitions.is_empty() {
                out.push(prefix.to_string());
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
    }
}

/// A doc-comment line's indentation length and marker (`///` or `//!`).
fn doc_prefix(line: &str) -> Option<(usize, &'static str)> {
    let trimmed = line.trim_start();
    let indent = line.len() - trimmed.len();
    if trimmed.starts_with("///") && !trimmed.starts_with("////") {
        Some((indent, "///"))
    } else if trimmed.starts_with("//!") {
        Some((indent, "//!"))
    } else {
        None
    }
}

/// A doc-comment line's Markdown, past the marker and its one space.
fn doc_text(rest: &str) -> &str {
    rest.strip_prefix(' ').unwrap_or(rest)
}

/// Whether the Markdown line is a definition of a label this tool owns.
fn is_definition(body: &str) -> bool {
    let body = body.trim_start();
    body.strip_prefix('[').is_some_and(|rest| {
        PREFIXES.iter().any(|p| rest.starts_with(p))
            && rest
                .split_once("]:")
                .is_some_and(|(label, _)| is_label_body(label))
    })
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

    #[test]
    fn test_rewrite_appends_sorted_definitions() {
        let text = "\
    /// A unit.
    ///
    /// See [He et al. 2016][ref:he2016]; [The Residual Unit][mp:residual_unit].
    ///
    pub struct Unit;
";
        let rewrite = rewrite(text, urls);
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
        assert_eq!(super::rewrite(&rewrite.text, urls).text, rewrite.text);
    }

    #[test]
    fn test_rewrite_drops_stale_definitions() {
        let text = "//! Text.\n//!\n//! [ref:gone]: https://x\n//! [other]: https://y\nfn f() {}\n";
        assert_eq!(
            rewrite(text, urls).text,
            "//! Text.\n//!\n//! [other]: https://y\nfn f() {}\n"
        );
        let text = "//! Text.\n//!\n//! [ref:gone]: https://x\nfn f() {}\n";
        assert_eq!(rewrite(text, urls).text, "//! Text.\nfn f() {}\n");
    }

    #[test]
    fn test_rewrite_ignores_code() {
        let text = "/// `[mp:residual_unit]`\n/// ```text\n/// [ref:he2016]\n/// ```\n//// [mp:residual_unit]\nfn f() {}\n";
        let rewrite = rewrite(text, urls);
        assert_eq!(rewrite.text, text);
        assert!(rewrite.uses.is_empty());
    }

    #[test]
    fn test_rewrite_reports_unknown_labels() {
        let text = "/// [x][mp:gone/section]\nfn f() {}\n";
        let rewrite = rewrite(text, urls);
        assert_eq!(rewrite.text, text);
        assert_eq!(
            rewrite.uses,
            [LabelUse {
                label: "mp:gone/section".into(),
                line: 1
            }]
        );
    }
}
