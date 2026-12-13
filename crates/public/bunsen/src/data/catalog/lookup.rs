//! Looking entries up by shorter names, and naming them for people.
//!
//! A query of segments matches an entry when the query's last segment is
//! the entry's leaf and the query's segments appear in the entry's full
//! name in order: `large-v3`, `whisper/large-v3` and `openai/large-v3` all
//! match `openai/whisper/large-v3`. A query resolves when exactly one entry
//! matches, or when it is some entry's full name. A namespace that declares
//! an entry of its own name yields its bare name to that entry: `olmicro`
//! is the template class `allenai/olmicro/olmicro`, and `allenai/olmicro`
//! the namespace.

use crate::{
    data::catalog::{
        document::{
            CatalogEntry,
            EntryKind,
        },
        error::{
            CatalogRule,
            catalog_error,
        },
        name::CatalogName,
        stack::{
            BunsenCatalogStack,
            EntryRef,
        },
    },
    errors::BunsenResult,
};

/// The kinds a lookup searches when it isn't told which: every kind but
/// `alias` and `contract`. An alias is found as its target; a contract is
/// named in `$contracts` (`expect_contract`).
pub const SEARCHABLE: [EntryKind; 9] = [
    EntryKind::Build,
    EntryKind::TemplateClass,
    EntryKind::Namespace,
    EntryKind::Release,
    EntryKind::Tag,
    EntryKind::Axis,
    EntryKind::Facet,
    EntryKind::Resource,
    EntryKind::Type,
];

/// The matches an ambiguous lookup's error spells out; it counts the rest.
const AMBIGUITY_HINTS: usize = 8;

/// How a query's last segment matches a leaf.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeafMatch {
    /// The leaf is the segment.
    Exact,
    /// The leaf starts with the segment.
    Prefix,
}

/// A name for people: the least specified spelling that resolves to the
/// entry, and its full name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DisplayName {
    /// The shortest query that resolves to it.
    pub short: String,
    /// Its full name.
    pub full: CatalogName,
}

impl CatalogName {
    /// Whether `query` (`/`-separated segments) names this name: its last
    /// segment matches the leaf as `leaf` says, and its others are among the
    /// scope, in order, ignoring ASCII case. What a lookup by a shorter name
    /// tests.
    pub fn matches_query(
        &self,
        query: &str,
        leaf: LeafMatch,
    ) -> bool {
        let parts: Vec<&str> = query.split('/').collect();
        self.matches_query_segments(&parts, leaf)
    }
}

impl CatalogName {
    /// [`matches_query`](Self::matches_query) on a query already split into
    /// its segments: the last segment matches the leaf as `leaf` says, and the
    /// others are a subsequence of the scope, ignoring ASCII case.
    fn matches_query_segments(
        &self,
        query: &[&str],
        leaf: LeafMatch,
    ) -> bool {
        let segments = self.segments();
        let (Some((last, init)), Some((name_last, name_init))) =
            (query.split_last(), segments.split_last())
        else {
            return false;
        };
        // Lookups ignore ASCII case; a stack never holds two names that differ
        // only in case.
        let leaf_ok = match leaf {
            LeafMatch::Exact => name_last.eq_ignore_ascii_case(last),
            LeafMatch::Prefix => name_last
                .get(..last.len())
                .is_some_and(|head| head.eq_ignore_ascii_case(last)),
        };
        if !leaf_ok {
            return false;
        }
        let mut rest = name_init.iter();
        init.iter().all(|q| rest.any(|s| s.eq_ignore_ascii_case(q)))
    }
}

impl BunsenCatalogStack {
    /// The entries of `kinds` that `query` matches, each once. An
    /// alias that matches stands for its target when its target's kind is
    /// among `kinds`; it is matched itself only when `kinds` asks for
    /// aliases and not for its target's kind.
    ///
    /// Under [`LeafMatch::Exact`], a match that holds another match yields
    /// to it: a namespace's bare name means the entry of the same name it
    /// declares (`olmicro` is `allenai/olmicro/olmicro`, not
    /// `allenai/olmicro`; `large` is the alias `openai/whisper/large/large`,
    /// not the namespace `openai/whisper/large`). The namespace keeps its
    /// full name, which a lookup takes before matching.
    pub fn matches(
        &self,
        query: &str,
        kinds: &[EntryKind],
        leaf: LeafMatch,
    ) -> Vec<CatalogName> {
        let parts: Vec<&str> = query.split('/').collect();
        let hits: Vec<(&CatalogName, CatalogName)> = self
            .declarations()
            .filter(|e| e.name().matches_query_segments(&parts, leaf))
            .filter_map(|e| self.as_found(e, kinds).map(|found| (e.name(), found)))
            .collect();
        let holds_another = |declared: &CatalogName| {
            leaf == LeafMatch::Exact
                && hits
                    .iter()
                    .any(|(other, _)| *other != declared && other.is_within(declared))
        };
        let mut found: Vec<CatalogName> = Vec::new();
        for (_, name) in hits.iter().filter(|(declared, _)| !holds_another(declared)) {
            if !found.contains(name) {
                found.push(name.clone());
            }
        }
        found
    }

    /// The name a lookup for `kinds` finds in `entry`: its own, its alias
    /// target's, or none.
    fn as_found(
        &self,
        entry: EntryRef<'_>,
        kinds: &[EntryKind],
    ) -> Option<CatalogName> {
        match entry.body() {
            CatalogEntry::Alias(alias) if kinds.contains(&alias.target.kind) => self
                .resolve_ref(entry.name(), &alias.target.path)
                .map(|target| target.name().clone()),
            _ if kinds.contains(&entry.kind()) => Some(entry.name().clone()),
            _ => None,
        }
    }

    /// The entry the full name `name` stands for in a lookup for `kinds`:
    /// the entry itself, or the target of the alias it names.
    pub fn named_as(
        &self,
        name: &CatalogName,
        kinds: &[EntryKind],
    ) -> Option<CatalogName> {
        self.declaration(name)
            .and_then(|entry| self.as_found(entry, kinds))
    }

    /// The declared name `name` spells, ignoring ASCII case.
    pub fn cased(
        &self,
        name: &CatalogName,
    ) -> Option<CatalogName> {
        if self.declaration(name).is_some() {
            return Some(name.clone());
        }
        let wanted = name.to_string();
        self.declarations()
            .map(|d| d.name())
            .find(|n| n.to_string().eq_ignore_ascii_case(&wanted))
            .cloned()
    }

    /// The aliases that name `name`, in declaration order.
    pub fn aliases_of(
        &self,
        name: &CatalogName,
    ) -> Vec<CatalogName> {
        self.of_kind(EntryKind::Alias)
            .into_iter()
            .filter(|alias| {
                let CatalogEntry::Alias(a) = alias.body() else {
                    return false;
                };
                self.resolve_ref(alias.name(), &a.target.path)
                    .is_some_and(|t| t.name() == name)
            })
            .map(|alias| alias.name().clone())
            .collect()
    }

    /// Resolves `query` to one entry of `kinds`.
    ///
    /// # Errors
    /// [`CatalogRule::Lookup`] when nothing matches, or more than one
    /// entry does and none is named in full; the error spells the first
    /// matches each by the shortest name that finds it alone, with its kind.
    pub fn find(
        &self,
        query: &str,
        kinds: &[EntryKind],
        leaf: LeafMatch,
    ) -> BunsenResult<CatalogName> {
        if let Ok(full) = CatalogName::parse(query)
            && let Some(found) = self
                .cased(&full)
                .and_then(|name| self.named_as(&name, kinds))
        {
            return Ok(found);
        }
        let mut found = self.matches(query, kinds, leaf);
        match found.len() {
            1 => Ok(found.pop().expect("one")),
            0 => Err(catalog_error(
                CatalogRule::Lookup,
                format!("nothing matches `{query}`"),
            )),
            n => {
                let mut hints: Vec<String> = found
                    .iter()
                    .take(AMBIGUITY_HINTS)
                    .map(|name| self.spelling_hint(name, kinds))
                    .collect();
                if n > AMBIGUITY_HINTS {
                    hints.push(format!("and {} more", n - AMBIGUITY_HINTS));
                }
                Err(catalog_error(
                    CatalogRule::Lookup,
                    format!("`{query}` is ambiguous; name one: {}", hints.join(", ")),
                ))
            }
        }
    }

    /// One match of an ambiguous lookup for `kinds`, for its error: the
    /// least specified spelling that finds it alone, its kind, and its full
    /// name when the spelling is shorter.
    fn spelling_hint(
        &self,
        name: &CatalogName,
        kinds: &[EntryKind],
    ) -> String {
        let short = self.short_name(name, kinds);
        let kind = self
            .declaration(name)
            .map_or("entry", |d| d.kind().as_str());
        if *name == short {
            format!("`{short}` ({kind})")
        } else {
            format!("`{short}` ({kind} `{name}`)")
        }
    }

    /// The build `query` names.
    ///
    /// # Errors
    /// As [`find`](Self::find).
    pub fn find_build(
        &self,
        query: &str,
    ) -> BunsenResult<CatalogName> {
        self.find(query, &[EntryKind::Build], LeafMatch::Exact)
    }

    /// The least specified name that resolves to `name` among every
    /// searchable entry, with its full name. It lengthens when a later
    /// layer adds an entry it would collide with.
    pub fn display_name(
        &self,
        name: &CatalogName,
    ) -> DisplayName {
        DisplayName {
            short: self.short_name(name, &SEARCHABLE),
            full: name.clone(),
        }
    }

    /// The least specified spelling a lookup for `kinds` resolves to `name`
    /// by matching: its full name when none shorter does.
    fn short_name(
        &self,
        name: &CatalogName,
        kinds: &[EntryKind],
    ) -> String {
        let segments = name.segments();
        let (leaf, scope) = segments.split_last().expect("a name has a segment");
        let mut short = name.to_string();
        // Fewest extra segments first; among equals, the ones nearer the
        // root first.
        'search: for size in 0..=scope.len() {
            for picked in choose(scope.len(), size) {
                let mut parts: Vec<&str> = picked.iter().map(|&i| scope[i].as_str()).collect();
                parts.push(leaf);
                let query = parts.join("/");
                if self.matches(&query, kinds, LeafMatch::Exact) == [name.clone()] {
                    short = query;
                    break 'search;
                }
            }
        }
        short
    }
}

/// The `size`-element subsets of `0..n`, in lexicographic order.
fn choose(
    n: usize,
    size: usize,
) -> Vec<Vec<usize>> {
    fn go(
        start: usize,
        n: usize,
        size: usize,
        current: &mut Vec<usize>,
        out: &mut Vec<Vec<usize>>,
    ) {
        if current.len() == size {
            out.push(current.clone());
            return;
        }
        for i in start..n {
            current.push(i);
            go(i + 1, n, size, current, out);
            current.pop();
        }
    }
    let mut out = Vec::new();
    go(0, n, size, &mut Vec::new(), &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::catalog::{
        error::CatalogErrorExt,
        testing::fixtures,
    };

    /// A query matches a name when its segments are a subsequence of the
    /// name's, in order and ending at the leaf; under `Prefix` the leaf may be
    /// a prefix.
    #[test]
    fn test_subsequences_match_in_order() {
        let name = CatalogName::parse("openai/whisper/large/large-v3").unwrap();
        let m = |q: &str| {
            let parts: Vec<&str> = q.split('/').collect();
            name.matches_query_segments(&parts, LeafMatch::Exact)
        };
        assert!(m("large-v3"));
        assert!(m("whisper/large-v3"));
        assert!(m("openai/large-v3"));
        assert!(m("openai/whisper/large/large-v3"));
        assert!(!m("whisper/openai/large-v3"));
        assert!(!m("large"));
        let parts = ["large"];
        assert!(name.matches_query_segments(&parts, LeafMatch::Prefix));
    }

    /// A build is found by any in-order subsequence of its name; no match and
    /// an ambiguous one are each refused, and a longer query settles an
    /// ambiguity.
    #[test]
    fn test_find_by_shorter_names() {
        let stack = fixtures::example_stack().unwrap();
        let v3 = CatalogName::parse("openai/whisper/large/large-v3").unwrap();
        for query in [
            "large-v3",
            "whisper/large-v3",
            "openai/large-v3",
            "openai/whisper/large/large-v3",
        ] {
            assert_eq!(stack.find_build(query).unwrap(), v3, "{query}");
        }
        let err = stack.find_build("large-v4").unwrap_err();
        assert!(err.problem_message().contains("nothing matches"));
        let err = stack
            .find("checkpoint", &SEARCHABLE, LeafMatch::Exact)
            .unwrap_err();
        assert!(err.problem_message().contains("ambiguous"), "{err}");
        assert_eq!(
            stack
                .find("qwen3-0.6b/checkpoint", &SEARCHABLE, LeafMatch::Exact)
                .unwrap()
                .to_string(),
            "qwen/qwen3/qwen3-0.6b/checkpoint"
        );
    }

    /// A namespace's bare name is the entry of its name it declares: the
    /// namespace yields every spelling the entry's name also answers to, and
    /// keeps its full name. A leaf prefix still finds both.
    #[test]
    fn test_a_namespace_yields_its_name_to_its_entry() {
        let mut stack = fixtures::example_stack().unwrap();
        let namespace = CatalogName::parse("openai/whisper/large").unwrap();
        let v3 = CatalogName::parse("openai/whisper/large/large-v3").unwrap();
        assert_eq!(
            stack.find("large", &SEARCHABLE, LeafMatch::Exact).unwrap(),
            namespace,
            "alone, the namespace answers to its name"
        );
        stack
            .push_yaml(
                "large-alias",
                r#"
openai:
  $kind: namespace
  $merge: update
  whisper:
    $kind: namespace
    $merge: update
    large:
      $kind: namespace
      $merge: update
      large: { $kind: alias, $ref: { $path: large-v3, $kind: build } }
"#,
            )
            .unwrap();
        assert_eq!(
            stack.matches("large", &SEARCHABLE, LeafMatch::Exact),
            [v3.clone()]
        );
        assert_eq!(
            stack.find("large", &SEARCHABLE, LeafMatch::Exact).unwrap(),
            v3
        );
        assert_eq!(
            stack
                .find("whisper/large", &SEARCHABLE, LeafMatch::Exact)
                .unwrap(),
            v3
        );
        assert_eq!(
            stack
                .find("openai/whisper/large", &SEARCHABLE, LeafMatch::Exact)
                .unwrap(),
            namespace
        );
        assert_eq!(stack.display_name(&namespace).short, "openai/whisper/large");
        assert!(
            stack
                .matches("larg", &SEARCHABLE, LeafMatch::Prefix)
                .contains(&namespace)
        );
    }

    /// An ambiguous lookup's error names each match by a spelling that finds
    /// it alone, with its kind and, when the spelling is shorter, its full
    /// name.
    #[test]
    fn test_an_ambiguity_names_a_spelling_for_each_match() {
        let stack = fixtures::example_stack().unwrap();
        let err = stack
            .find("checkpoint", &SEARCHABLE, LeafMatch::Exact)
            .unwrap_err();
        let message = err.problem_message();
        assert!(
            message.starts_with("`checkpoint` is ambiguous; name one: "),
            "{message}"
        );
        assert!(
            message
                .contains("`qwen3-0.6b/checkpoint` (resource `qwen/qwen3/qwen3-0.6b/checkpoint`)"),
            "{message}"
        );
        let found = stack.matches("checkpoint", &SEARCHABLE, LeafMatch::Exact);
        assert!(found.len() > 1);
        for name in found {
            let short = stack.short_name(&name, &SEARCHABLE);
            assert_eq!(
                stack.find(&short, &SEARCHABLE, LeafMatch::Exact).unwrap(),
                name,
                "{short}"
            );
        }
    }

    /// Under `Prefix` a leaf prefix finds the one build it starts, and one
    /// shared by several builds is ambiguous.
    #[test]
    fn test_prefix_mode() {
        let stack = fixtures::example_stack().unwrap();
        let turbo = stack
            .find("large-v3-t", &[EntryKind::Build], LeafMatch::Prefix)
            .unwrap();
        assert_eq!(turbo.leaf(), "large-v3-turbo");
        let err = stack
            .find("large", &[EntryKind::Build], LeafMatch::Prefix)
            .unwrap_err();
        assert!(err.problem_message().contains("ambiguous"));
    }

    /// Template classes are found by a shorter name, nested or at the root, and
    /// shown by their shortest unique name.
    #[test]
    fn test_template_classes_are_found_like_any_entry() {
        let stack = fixtures::example_stack().unwrap();
        let hybrid = stack
            .find("hybrid", &[EntryKind::TemplateClass], LeafMatch::Exact)
            .unwrap();
        assert_eq!(hybrid.to_string(), "qwen/qwen3/hybrid");
        assert_eq!(stack.display_name(&hybrid).short, "hybrid");
        assert_eq!(
            stack
                .find("template_class_root", &SEARCHABLE, LeafMatch::Exact)
                .unwrap()
                .to_string(),
            "template_class_root"
        );
    }

    /// A display name is the shortest unique suffix, and lengthens when a later
    /// layer adds an entry with the same leaf.
    #[test]
    fn test_display_names_lengthen_when_a_later_layer_collides() {
        let mut stack = fixtures::example_stack().unwrap();
        let vocabulary = CatalogName::parse("openai/whisper/vocabulary").unwrap();
        assert_eq!(stack.display_name(&vocabulary).short, "vocabulary");
        let tokenizer = CatalogName::parse("qwen/qwen3/qwen3-0.6b/tokenizer").unwrap();
        assert_eq!(stack.display_name(&tokenizer).short, "qwen3-0.6b/tokenizer");
        stack
            .push_yaml(
                "more",
                r#"
local:
  $kind: namespace
  $description: "Local things."
  vocabulary:
    $kind: resource
    $file: v.txt
    $format: text
    $sources: [{ $url: "https://x/v.txt" }]
"#,
            )
            .unwrap();
        let shown = stack.display_name(&vocabulary);
        assert_eq!(shown.short, "openai/vocabulary");
        assert_eq!(shown.full, vocabulary);
    }

    /// `choose(n, k)` lists every `k`-subset of `0..n` in lexicographic order.
    #[test]
    fn test_choose() {
        assert_eq!(choose(3, 0), [Vec::<usize>::new()]);
        assert_eq!(choose(3, 2), [vec![0, 1], vec![0, 2], vec![1, 2]]);
    }
}
