//! Errors: every failure is a [`BunsenError`], and every fallible catalog
//! function returns a [`BunsenResult`]. A catalog problem carries a
//! [`CatalogProblem`] as its cause: the rule it breaks, and where it was found.
//! A validation pass reports what it finds with [`catalog_errors`]: one
//! problem as itself, several together, each a member of a [`Multiple`];
//! [`CatalogErrorExt`] reads the problems back out of either.

use alloc::fmt;

use crate::errors::{
    BunsenBlame,
    BunsenCause,
    BunsenError,
    BunsenErrorCategory,
    BunsenResult,
    Multiple,
};

/// What sort of rule a [`CatalogProblem`] breaks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CatalogRule {
    /// The document doesn't parse as a catalog.
    Parse,
    /// A name or name segment is malformed.
    Name,
    /// An entry is in a place its kind can't be, or carries a field its
    /// kind or position forbids.
    Structure,
    /// Two declarations claim one name.
    Conflict,
    /// A reference names nothing, or names an entry of the wrong kind.
    Reference,
    /// An occurrence's `merge` doesn't fit the declaration it meets.
    Merge,
    /// A facet rule is broken: exclusivity, a requirement, or nesting.
    Facet,
    /// A build is in no contract, or in more than one.
    Contract,
    /// A tag value or tag permission is wrong.
    Tag,
    /// A preset set, an axis use or the template-class chain's narrowing
    /// is wrong.
    Preset,
    /// A release timestamp or release ordering is wrong.
    Release,
    /// A contract slot, or what a build binds to it, is wrong.
    Dependency,
    /// A lookup by name matched nothing, or more than one entry.
    Lookup,
    /// A preset selection is wrong for the build it selects on.
    Selection,
}

impl fmt::Display for CatalogRule {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        let name = match self {
            Self::Parse => "parse",
            Self::Name => "name",
            Self::Structure => "structure",
            Self::Conflict => "conflict",
            Self::Reference => "reference",
            Self::Merge => "merge",
            Self::Facet => "facet",
            Self::Contract => "contract",
            Self::Tag => "tag",
            Self::Preset => "preset",
            Self::Release => "release",
            Self::Dependency => "dependency",
            Self::Lookup => "lookup",
            Self::Selection => "selection",
        };
        f.write_str(name)
    }
}

/// One catalog problem, with where it was found: the cause a catalog's
/// [`BunsenError`] carries.
///
/// As a [`BunsenCause`], its category and blame are its rule's
/// ([`CatalogRule::category`], [`CatalogRule::blame`]), so `?` and `.into()`
/// build its error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CatalogProblem {
    /// The rule broken.
    pub rule: CatalogRule,
    /// What is wrong, for a person.
    pub message: String,
    /// The label of the layer being loaded, when the problem is in one.
    pub layer: Option<String>,
    /// The full name of the entry at fault, when there is one.
    pub entry: Option<String>,
}

impl CatalogRule {
    /// The category of the error a problem of this rule is: a lookup that
    /// matched nothing, or one too many, is
    /// [`Absent`](BunsenErrorCategory::Absent); every other rule is a
    /// [`Constraint`](BunsenErrorCategory::Constraint): a catalog or a
    /// request read from outside the program breaks it.
    pub fn category(self) -> BunsenErrorCategory {
        match self {
            Self::Lookup => BunsenErrorCategory::Absent,
            _ => BunsenErrorCategory::Constraint,
        }
    }

    /// The blame of the error a problem of this rule is: the
    /// [`User`](BunsenBlame::User), who wrote the catalog or the request.
    pub fn blame(self) -> BunsenBlame {
        BunsenBlame::User
    }
}

impl CatalogProblem {
    /// A problem of `rule`, not yet placed in a layer or an entry.
    pub fn new(
        rule: CatalogRule,
        message: impl Into<String>,
    ) -> Self {
        Self {
            rule,
            message: message.into(),
            layer: None,
            entry: None,
        }
    }
}

impl fmt::Display for CatalogProblem {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        if let Some(layer) = &self.layer {
            write!(f, "[{layer}] ")?;
        }
        if let Some(entry) = &self.entry {
            write!(f, "`{entry}`: ")?;
        }
        write!(f, "{} ({})", self.message, self.rule)
    }
}

impl core::error::Error for CatalogProblem {}

impl BunsenCause for CatalogProblem {
    fn category(&self) -> BunsenErrorCategory {
        self.rule.category()
    }

    fn blame(&self) -> BunsenBlame {
        self.rule.blame()
    }
}

/// The error of a [`CatalogProblem`] of `rule`.
#[track_caller]
pub fn catalog_error(
    rule: CatalogRule,
    message: impl Into<String>,
) -> BunsenError {
    CatalogProblem::new(rule, message).into()
}

/// The errors a pass found, as one, under `summary`, by
/// [`Multiple::collect`]'s collapse rule: `Ok(())` for none, the error itself
/// under a frame of `summary` for one, and a [`Multiple`] of them, whose
/// message is `summary`, otherwise. Each problem names its own place, so the
/// members are unlabelled.
///
/// # Errors
/// The one error found, under a frame of `summary`; with more, an error with a
/// [`Multiple`] cause whose message is `summary` and whose category and blame
/// are [`Multiple::pair`]'s.
#[track_caller]
pub fn catalog_errors(
    summary: impl Into<String>,
    errors: Vec<BunsenError>,
) -> BunsenResult<()> {
    let members = errors.into_iter().map(|e| (String::new(), e)).collect();
    Multiple::collect(summary, members)
}

/// What a catalog error says: its problems, and where they are.
pub trait CatalogErrorExt: Sized {
    /// The problems it carries: its own, or its members'.
    fn problems(&self) -> Vec<&CatalogProblem>;

    /// The error with each problem placed at `entry`.
    #[must_use]
    fn at(
        self,
        entry: impl fmt::Display,
    ) -> Self;

    /// The error with each problem placed in the layer `layer`, unless it is
    /// already placed.
    #[must_use]
    fn in_layer(
        self,
        layer: &str,
    ) -> Self;

    /// The errors it is made of: its members, or itself.
    fn members(self) -> Vec<BunsenError>;

    /// The first problem's rule.
    fn rule(&self) -> Option<CatalogRule> {
        self.problems().first().map(|p| p.rule)
    }

    /// The first problem's message, without where it was found.
    fn problem_message(&self) -> String;

    /// Whether any problem breaks `rule`.
    fn has(
        &self,
        rule: CatalogRule,
    ) -> bool {
        self.problems().iter().any(|p| p.rule == rule)
    }

    /// Whether any problem's message contains `text`.
    fn mentions(
        &self,
        text: &str,
    ) -> bool {
        self.problems().iter().any(|p| p.message.contains(text))
    }

    /// Each problem on a line of its own, placed.
    fn problem_lines(&self) -> String {
        self.problems()
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n")
    }
}

impl CatalogErrorExt for BunsenError {
    fn problems(&self) -> Vec<&CatalogProblem> {
        if let Some(problem) = self.find::<CatalogProblem>() {
            return vec![problem];
        }
        match self.find::<Multiple>() {
            Some(multiple) => multiple
                .members
                .iter()
                .flat_map(|(_, member)| member.problems())
                .collect(),
            None => Vec::new(),
        }
    }

    fn at(
        self,
        entry: impl fmt::Display,
    ) -> Self {
        let entry = entry.to_string();
        self.placed(&|p| p.entry = Some(entry.clone()))
    }

    fn in_layer(
        self,
        layer: &str,
    ) -> Self {
        self.placed(&|p| {
            if p.layer.is_none() {
                p.layer = Some(layer.to_string());
            }
        })
    }

    fn members(self) -> Vec<BunsenError> {
        match self.find::<Multiple>() {
            Some(multiple) if self.find::<CatalogProblem>().is_none() => {
                multiple.members.iter().map(|(_, m)| m.clone()).collect()
            }
            _ => vec![self],
        }
    }

    fn problem_message(&self) -> String {
        self.problems()
            .first()
            .map_or_else(|| self.message().to_string(), |p| p.message.clone())
    }
}

/// Placing an error's problems: the [`CatalogProblem`] that is its cause, or
/// those of its [`Multiple`]'s members, edited in place, so each error keeps
/// its category, blame, frames, blame changes and location. The report's tree
/// reads the members as they are, so it names their places.
trait Placed {
    fn placed(
        self,
        place: &dyn Fn(&mut CatalogProblem),
    ) -> Self;
}

impl Placed for BunsenError {
    fn placed(
        self,
        place: &dyn Fn(&mut CatalogProblem),
    ) -> Self {
        self.map_cause(|problem: &mut CatalogProblem| place(problem))
            .map_cause(|multiple: &mut Multiple| {
                for (_, member) in &mut multiple.members {
                    *member = member.clone().placed(place);
                }
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errors::testing::ErrorMatcher;

    /// A `CatalogProblem` converts with `?` to its rule's pair, blamed on the
    /// user: a lookup rule is `Absent`, every other rule a `Constraint`. It
    /// has no details, and the error still carries it.
    #[test]
    fn test_problem_cause() {
        let raise = |rule| -> BunsenResult<()> { Err(CatalogProblem::new(rule, "wrong"))? };
        let e = raise(CatalogRule::Lookup).unwrap_err();
        assert_eq!(e.category(), BunsenErrorCategory::Absent);
        assert_eq!(e.blame(), BunsenBlame::User);
        assert_eq!(e.details(), None);
        assert_eq!(
            e.find::<CatalogProblem>().unwrap().rule,
            CatalogRule::Lookup
        );

        let e = raise(CatalogRule::Reference).unwrap_err();
        assert_eq!(e.category(), BunsenErrorCategory::Constraint);
        assert_eq!(e.blame(), BunsenBlame::User);
        assert_eq!(e.problems()[0].rule, CatalogRule::Reference);
    }

    /// Placing a problem edits it in place: its message names the place, and
    /// the error keeps its category, blame, blame changes, frames and
    /// location. A placed layer stays.
    #[test]
    fn test_placing_keeps_the_history() {
        let e = catalog_error(CatalogRule::Reference, "names nothing")
            .with_blame(BunsenBlame::Caller)
            .context("resolving `a/b`");
        let location = e.location();
        let e = e.at("a/b").in_layer("local").in_layer("other");
        assert_eq!(e.location(), location);
        assert_eq!(e.blame_changes().len(), 1);
        ErrorMatcher::constraint()
            .blame(BunsenBlame::Caller)
            .message_eq("[local] `a/b`: names nothing (reference)")
            .frame_contains("resolving `a/b`")
            .has_cause::<CatalogProblem>()
            .assert(&e);
        assert_eq!(e.problems()[0].layer.as_deref(), Some("local"));
        assert_eq!(e.problems()[0].entry.as_deref(), Some("a/b"));
    }

    /// `catalog_errors` follows the collapse rule: none is `Ok`, one is the
    /// error itself under the summary, more a `Multiple` under it.
    #[test]
    fn test_catalog_errors_collapse() {
        assert!(catalog_errors("the layer is not valid", Vec::new()).is_ok());

        let e = catalog_errors(
            "the layer is not valid",
            vec![catalog_error(CatalogRule::Name, "bad segment")],
        )
        .unwrap_err();
        assert!(e.find::<Multiple>().is_none());
        assert_eq!(e.to_string(), "the layer is not valid: bad segment (name)");
        assert_eq!(e.rule(), Some(CatalogRule::Name));
    }

    /// Placing a `Multiple` places each member in place, each keeping its
    /// own frames, and the aggregate keeps its frames and location; its
    /// report's tree names the places.
    #[test]
    fn test_placing_a_multiple_places_its_members() {
        let e = catalog_errors(
            "the layer is not valid",
            vec![
                catalog_error(CatalogRule::Name, "bad segment").context("reading `a`"),
                catalog_error(CatalogRule::Lookup, "no build `b`"),
            ],
        )
        .unwrap_err()
        .context("checking the layer");
        let location = e.location();
        let e = e.in_layer("local");
        assert_eq!(e.location(), location);
        ErrorMatcher::constraint()
            .blame(BunsenBlame::User)
            .message_eq("the layer is not valid")
            .frame_contains("checking the layer")
            .report_contains("  | error[Constraint/User]: [local] bad segment (name)\n")
            .report_contains("  |   while reading `a` (")
            .report_contains("  | error[Absent/User]: [local] no build `b` (lookup)\n")
            .member(
                0,
                ErrorMatcher::constraint()
                    .message_eq("[local] bad segment (name)")
                    .frame_contains("reading `a`"),
            )
            .member(
                1,
                ErrorMatcher::absent().message_eq("[local] no build `b` (lookup)"),
            )
            .assert(&e);
        assert_eq!(
            e.problem_lines(),
            "[local] bad segment (name)\n[local] no build `b` (lookup)"
        );
    }
}
