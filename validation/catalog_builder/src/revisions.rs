//! `cargo catalog revisions`: a build's revision table, from the Hub's
//! branches.
//!
//! A source asks for a build's other revisions by naming the branches of its
//! repo they are, with `$branches`, a glob (`*` matches any run of
//! characters):
//!
//! ```yaml
//! olmicro-275m-base:
//!   $kind: build
//!   $hub: { $repo: allenai/olmicro-275m-base, $revision: 7c1e… }
//!   $revisions:
//!     $repo: allenai/olmicro-275m-base
//!     $branches: "stage*"
//! ```
//!
//! This module writes the table's `$at` (each matching branch's name and the
//! commit it is at, from the Hub's refs API) into the source, after the
//! `$revisions` block's other fields, never by hand. A revision the table
//! already has keeps its commit, so a rerun only adds the new branches;
//! `refresh` pins every revision again. A revision whose branch the Hub no
//! longer lists is an error: the source names it, and a person decides.
//! `main` is the row's own revision, never one of its others.
//!
//! The builder strips `$branches`, and refuses a source whose table has
//! none of its `$at` yet ([`expand_builds`](crate::layer)).

use std::collections::BTreeMap;

pub use bunsen::kits::support::pretrained::catalog_build::BRANCHES;
use bunsen::{
    data::{
        catalog::{
            CatalogErrorExt,
            document::OrderedNode,
            revisions::is_revision_name,
        },
        resources::hub::HUB_ORIGIN,
    },
    kits::support::pretrained::catalog_build::CatalogRemote,
};
use serde::Deserialize;

/// One build's request for a revision table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RevisionRequest {
    /// The build's path in the source (`allenai/olmicro/olmicro-275m-base`).
    pub build: String,

    /// The repo the table moves.
    pub repo: String,

    /// The glob its branches match.
    pub branches: String,

    /// The revisions the source's table has, by name.
    pub at: BTreeMap<String, String>,
}

/// Whether `name` matches `glob`, whose `*` matches any run of characters
/// and every other character itself.
pub fn glob_matches(
    glob: &str,
    name: &str,
) -> bool {
    let parts: Vec<&str> = glob.split('*').collect();
    let (first, rest) = parts.split_first().expect("split yields one part");
    let Some(mut tail) = name.strip_prefix(first) else {
        return false;
    };
    let Some((last, middle)) = rest.split_last() else {
        return tail.is_empty();
    };
    for part in middle {
        match tail.find(part) {
            Some(i) => tail = &tail[i + part.len()..],
            None => return false,
        }
    }
    tail.len() >= last.len() && tail.ends_with(last)
}

/// Every build in `source` whose `$revisions` names `$branches`, in source
/// order.
///
/// # Errors
/// A `$revisions` without a `$repo`, or with a `$branches` or `$at` of the
/// wrong shape.
pub fn requests(source: &OrderedNode) -> Result<Vec<RevisionRequest>, String> {
    let mut found = Vec::new();
    collect(source, &mut Vec::new(), &mut found)?;
    Ok(found)
}

fn collect(
    node: &OrderedNode,
    path: &mut Vec<String>,
    found: &mut Vec<RevisionRequest>,
) -> Result<(), String> {
    for (key, child) in node.children() {
        path.push(key.clone());
        if child.kind() == Some("build")
            && let Some(table) = child.get("$revisions")
            && table.get(BRANCHES).is_some()
        {
            let at_path = path.join("/");
            let field = |name: &str| {
                table
                    .string_field(name)
                    .map(str::to_string)
                    .map_err(|e| format!("{at_path}: `$revisions`: {}", e.problem_message()))
            };
            let at = match table.get("$at") {
                None => BTreeMap::new(),
                Some(at) => serde_json::from_value(at.clone().into_value())
                    .map_err(|e| format!("{at_path}: `$revisions/$at`: {e}"))?,
            };
            found.push(RevisionRequest {
                build: at_path.clone(),
                repo: field("$repo")?,
                branches: field(BRANCHES)?,
                at,
            });
        }
        collect(child, path, found)?;
        path.pop();
    }
    Ok(())
}

/// The Hub's refs API's answer, as far as it is read.
#[derive(Deserialize)]
struct HubRefs {
    branches: Vec<HubBranch>,
}

#[derive(Deserialize)]
struct HubBranch {
    name: String,
    #[serde(rename = "targetCommit")]
    target_commit: String,
}

/// The URL of `repo`'s refs on the Hub.
pub fn refs_url(repo: &str) -> String {
    format!("{HUB_ORIGIN}/api/models/{repo}/refs")
}

/// `repo`'s branches, each with the commit it is at, by name.
///
/// # Errors
/// A refs answer that can't be fetched or doesn't read.
pub fn hub_branches(
    remote: &dyn CatalogRemote,
    repo: &str,
) -> Result<BTreeMap<String, String>, String> {
    let url = refs_url(repo);
    let refs: HubRefs = serde_json::from_slice(&remote.get(&url).map_err(|e| e.to_string())?)
        .map_err(|e| format!("{url}: not a refs answer: {e}"))?;
    Ok(refs
        .branches
        .into_iter()
        .map(|b| (b.name, b.target_commit))
        .collect())
}

/// The table `request` asks for, from `branches` (the repo's, by name): its
/// revisions keep their commits unless `refresh`.
///
/// # Errors
/// A revision of the table whose branch is gone, or no branch matching the
/// glob.
pub fn table(
    request: &RevisionRequest,
    branches: &BTreeMap<String, String>,
    refresh: bool,
) -> Result<BTreeMap<String, String>, String> {
    let gone: Vec<&str> = request
        .at
        .keys()
        .filter(|name| !branches.contains_key(*name))
        .map(String::as_str)
        .collect();
    if !gone.is_empty() {
        return Err(format!(
            "{}: the Hub no longer lists the branches {} of {}; drop them from `$at` to go on",
            request.build,
            gone.join(", "),
            request.repo
        ));
    }
    let at: BTreeMap<String, String> = branches
        .iter()
        .filter(|(name, _)| is_revision_name(name) && glob_matches(&request.branches, name))
        .map(|(name, commit)| {
            let commit = match request.at.get(name) {
                Some(kept) if !refresh => kept,
                _ => commit,
            };
            (name.clone(), commit.clone())
        })
        .collect();
    if at.is_empty() {
        return Err(format!(
            "{}: no branch of {} matches `{}`",
            request.build, request.repo, request.branches
        ));
    }
    Ok(at)
}

/// `text` with the `$at` of the `$revisions` block whose `$repo` is `repo`
/// written as `at`: an `$at` it has replaced, else one added after the
/// block's last field, at their indent.
///
/// # Errors
/// No `$revisions` block names `repo`, or more than one does.
pub fn write_table(
    text: &str,
    repo: &str,
    at: &BTreeMap<String, String>,
) -> Result<String, String> {
    let lines: Vec<&str> = text.lines().collect();
    let indent = |line: &str| line.len() - line.trim_start().len();
    let blank = |line: &str| line.trim().is_empty() || line.trim_start().starts_with('#');
    // Each block: its header's line, and the end of its body.
    let mut blocks = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        if line.trim() != "$revisions:" {
            continue;
        }
        let end = (i + 1..lines.len())
            .find(|&j| !blank(lines[j]) && indent(lines[j]) <= indent(line))
            .unwrap_or(lines.len());
        let repo_here = lines[i + 1..end].iter().any(|l| {
            l.trim()
                .strip_prefix("$repo:")
                .is_some_and(|r| r.trim().trim_matches('"') == repo)
        });
        if repo_here {
            blocks.push((i, end));
        }
    }
    let (header, end) = match blocks.as_slice() {
        [one] => *one,
        [] => return Err(format!("no `$revisions:` block names `$repo: {repo}`")),
        _ => return Err(format!("several `$revisions:` blocks name `$repo: {repo}`")),
    };
    // The block's last field line, so trailing blank lines stay after it.
    let mut body_end = end;
    while body_end > header + 1 && blank(lines[body_end - 1]) {
        body_end -= 1;
    }
    let field_indent = lines[header + 1..body_end]
        .iter()
        .find(|l| !blank(l))
        .map(|l| indent(l))
        .ok_or_else(|| format!("the `$revisions:` block of {repo} is empty"))?;
    let pad = " ".repeat(field_indent);
    let mut out: Vec<String> = lines[..=header].iter().map(|l| l.to_string()).collect();
    let mut i = header + 1;
    while i < body_end {
        let line = lines[i];
        if indent(line) == field_indent && line.trim_start().starts_with("$at:") {
            // Drop the old `$at` and its entries.
            i += 1;
            while i < body_end && (blank(lines[i]) || indent(lines[i]) > field_indent) {
                i += 1;
            }
            continue;
        }
        out.push(line.to_string());
        i += 1;
    }
    out.push(format!("{pad}$at:"));
    for (name, commit) in at {
        out.push(format!("{pad}  {name}: \"{commit}\""));
    }
    out.extend(lines[body_end..].iter().map(|l| l.to_string()));
    let mut text = out.join("\n");
    text.push('\n');
    Ok(text)
}

/// What [`generate`] wrote: each table's build and size.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Generated {
    /// The source, its tables written.
    pub text: String,

    /// Each table's build, and how many revisions it has.
    pub tables: Vec<(String, usize)>,
}

/// `text` (a probe-contract source) with every requested table written from
/// the Hub's branches.
///
/// # Errors
/// A source that doesn't parse, a refs answer that can't be had, or a table
/// that [`table`] or [`write_table`] refuses.
pub fn generate(
    remote: &dyn CatalogRemote,
    text: &str,
    refresh: bool,
) -> Result<Generated, String> {
    let source = OrderedNode::from_yaml(text).map_err(|e| e.to_string())?;
    let mut text = text.to_string();
    let mut tables = Vec::new();
    for request in requests(&source)? {
        let branches = hub_branches(remote, &request.repo)?;
        let at = table(&request, &branches, refresh)?;
        text = write_table(&text, &request.repo, &at)
            .map_err(|e| format!("{}: {e}", request.build))?;
        tables.push((request.build, at.len()));
    }
    Ok(Generated { text, tables })
}

#[cfg(test)]
mod tests {
    use bunsen::kits::support::pretrained::catalog_build::testing::FakeRemote;

    use super::*;

    const C1: &str = "1111111111111111111111111111111111111111";
    const C2: &str = "2222222222222222222222222222222222222222";
    const C3: &str = "3333333333333333333333333333333333333333";

    const SOURCE: &str = "\
org:
  $kind: namespace
  m:
    $kind: build
    $hub: { $repo: org/m, $revision: abc }
    $revisions:
      $repo: org/m
      $branches: \"stage*\"

    other:
      $kind: build
";

    fn remote(branches: &[(&str, &str)]) -> FakeRemote {
        let refs = serde_json::json!({
            "branches": branches
                .iter()
                .map(|(name, commit)| serde_json::json!({
                    "name": name, "ref": format!("refs/heads/{name}"), "targetCommit": commit
                }))
                .collect::<Vec<_>>(),
            "converts": [],
            "tags": [],
        });
        let mut remote = FakeRemote::default();
        remote
            .bodies
            .insert(refs_url("org/m"), serde_json::to_vec(&refs).unwrap());
        remote
    }

    #[test]
    fn test_glob_matches() {
        assert!(glob_matches("stage*", "stage1-step0100000"));
        assert!(glob_matches("*", "anything"));
        assert!(glob_matches("step*000", "step143000"));
        assert!(glob_matches("a*b*c", "aXbYc"));
        assert!(glob_matches("exact", "exact"));
        assert!(!glob_matches("stage*", "main"));
        assert!(!glob_matches("step*000", "step1001"));
        assert!(!glob_matches("a*b*c", "aXcYb"));
        assert!(!glob_matches("exact", "exactly"));
    }

    /// The matching branches are written after the block's fields, `main`
    /// and the others left out; the source's other lines stay as they are;
    /// the result builds a table the next run reads back.
    #[test]
    fn test_a_table_is_written() {
        let remote = remote(&[("main", C1), ("stage1-step1", C2), ("stage2-step1", C3)]);
        let generated = generate(&remote, SOURCE, false).unwrap();
        assert_eq!(generated.tables, [("org/m".to_string(), 2)]);
        assert_eq!(
            generated.text,
            format!(
                "\
org:
  $kind: namespace
  m:
    $kind: build
    $hub: {{ $repo: org/m, $revision: abc }}
    $revisions:
      $repo: org/m
      $branches: \"stage*\"
      $at:
        stage1-step1: \"{C2}\"
        stage2-step1: \"{C3}\"

    other:
      $kind: build
"
            )
        );
        let again = requests(&OrderedNode::from_yaml(&generated.text).unwrap()).unwrap();
        assert_eq!(again[0].at.len(), 2);
        assert_eq!(again[0].at["stage1-step1"], C2);
    }

    /// A rerun keeps the commits the table has and adds new branches;
    /// `refresh` takes the Hub's commits.
    #[test]
    fn test_a_rerun_keeps_its_pins() {
        let first = generate(&remote(&[("stage1", C1)]), SOURCE, false).unwrap();
        let moved = remote(&[("stage1", C2), ("stage2", C3)]);
        let kept = requests(
            &OrderedNode::from_yaml(&generate(&moved, &first.text, false).unwrap().text).unwrap(),
        )
        .unwrap();
        assert_eq!(kept[0].at["stage1"], C1);
        assert_eq!(kept[0].at["stage2"], C3);
        let refreshed = requests(
            &OrderedNode::from_yaml(&generate(&moved, &first.text, true).unwrap().text).unwrap(),
        )
        .unwrap();
        assert_eq!(refreshed[0].at["stage1"], C2);
    }

    /// A branch the table has that the Hub lost, and a glob nothing
    /// matches, are refused.
    #[test]
    fn test_refusals() {
        let first = generate(&remote(&[("stage1", C1), ("stage2", C2)]), SOURCE, false).unwrap();
        let err = generate(&remote(&[("stage2", C2)]), &first.text, false).unwrap_err();
        assert!(err.contains("no longer lists the branches stage1"), "{err}");
        let err = generate(&remote(&[("main", C1)]), SOURCE, false).unwrap_err();
        assert!(err.contains("no branch of org/m matches `stage*`"), "{err}");
    }
}
