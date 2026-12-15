use alloc::{
    string::String,
    vec::Vec,
};

/// What a weight load may leave unused of a checkpoint's tensors: the
/// `unused` names of a
/// [`NamedTensorsApplied`](crate::data::formats::NamedTensorsApplied), as a
/// toy test states them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Leftover<'a> {
    /// Nothing: every tensor lands.
    None,

    /// Only names that end with this suffix (`".num_batches_tracked"`, the
    /// batch norms' counters a rekey drops).
    Suffix(&'a str),

    /// Exactly these names, in this order.
    Exactly(&'a [&'a str]),

    /// Only names that match one of these patterns: the batch norms'
    /// counters and the parts of a checkpoint a model has no place for
    /// (`[Suffix(".num_batches_tracked"), Contains(".aux_head.")]`).
    AnyOf(&'a [LeftoverPattern<'a>]),
}

/// A pattern of [`Leftover::AnyOf`]: which names one allows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeftoverPattern<'a> {
    /// Names that end with this suffix (`".num_batches_tracked"`).
    Suffix(&'a str),

    /// Names that hold this part (`".dfl."`, a module the checkpoint has and
    /// the model computes without).
    Contains(&'a str),
}

impl LeftoverPattern<'_> {
    /// Whether `name` matches this pattern.
    pub fn matches(
        &self,
        name: &str,
    ) -> bool {
        match self {
            Self::Suffix(suffix) => name.ends_with(suffix),
            Self::Contains(part) => name.contains(part),
        }
    }
}

impl Leftover<'_> {
    /// Asserts `unused` is what this leftover allows.
    ///
    /// # Panics
    /// When it is not; the message names `what` and lists `unused`.
    #[track_caller]
    pub fn assert(
        &self,
        what: &str,
        unused: &[String],
    ) {
        let ok = match self {
            Self::None => unused.is_empty(),
            Self::Suffix(suffix) => unused.iter().all(|n| n.ends_with(suffix)),
            Self::Exactly(names) => unused.iter().map(String::as_str).eq(names.iter().copied()),
            Self::AnyOf(patterns) => unused.iter().all(|n| patterns.iter().any(|p| p.matches(n))),
        };
        assert!(ok, "{what}: the load left {unused:?} unused, not {self:?}");
    }
}

#[cfg(test)]
mod tests {
    use alloc::string::ToString;

    use super::*;

    fn names(names: &[&str]) -> Vec<String> {
        names.iter().map(|n| n.to_string()).collect()
    }

    /// Each kind accepts what it says, and nothing else.
    #[test]
    fn test_leftover_accepts() {
        Leftover::None.assert("toy", &[]);
        Leftover::Suffix(".num_batches_tracked").assert(
            "toy",
            &names(&[
                "bn1.num_batches_tracked",
                "layer1.0.bn2.num_batches_tracked",
            ]),
        );
        Leftover::Exactly(&["a", "b"]).assert("toy", &names(&["a", "b"]));
        Leftover::AnyOf(&[
            LeftoverPattern::Suffix(".num_batches_tracked"),
            LeftoverPattern::Contains(".dfl."),
        ])
        .assert(
            "toy",
            &names(&["bn.num_batches_tracked", "model.22.dfl.conv.weight"]),
        );
        Leftover::AnyOf(&[]).assert("toy", &[]);
    }

    /// `None` refuses any leftover, naming the leftovers.
    #[test]
    #[should_panic(expected = "toy: the load left [\"fc.weight\"] unused, not None")]
    fn test_leftover_none_refuses() {
        Leftover::None.assert("toy", &names(&["fc.weight"]));
    }

    /// `Suffix` refuses a leftover without the suffix.
    #[test]
    #[should_panic(expected = "unused, not Suffix")]
    fn test_leftover_suffix_refuses() {
        Leftover::Suffix(".num_batches_tracked").assert("toy", &names(&["fc.weight"]));
    }

    /// `AnyOf` refuses a leftover no pattern matches: a suffix matches only
    /// at the end.
    #[test]
    #[should_panic(expected = "unused, not AnyOf")]
    fn test_leftover_any_of_refuses() {
        Leftover::AnyOf(&[
            LeftoverPattern::Suffix(".num_batches_tracked"),
            LeftoverPattern::Contains(".dfl."),
        ])
        .assert("toy", &names(&["bn.num_batches_tracked.extra"]));
    }

    /// `Exactly` refuses the right names in another order.
    #[test]
    #[should_panic(expected = "unused, not Exactly")]
    fn test_leftover_exactly_is_ordered() {
        Leftover::Exactly(&["a", "b"]).assert("toy", &names(&["b", "a"]));
    }
}
