//! `BunsenCause`: a typed cause that picks its own category and blame.

use alloc::borrow::Cow;
use core::{
    error::Error,
    panic::Location,
};

use crate::errors::{
    BunsenBlame,
    BunsenError,
    BunsenErrorCategory,
};

/// A typed cause that knows what error it is: its category, its blame, its
/// multi-line details, and its advice.
///
/// A type that implements it converts into a [`BunsenError`] with `From`, so
/// `?` and `.into()` build the error: the cause's `Display` is the message,
/// [`category`](Self::category) and [`blame`](Self::blame) are the error's
/// pair, [`details`](Self::details) are its details, [`help`](Self::help) its
/// first line of [help](BunsenError::with_help), and the cause stays
/// reachable with [`find`](BunsenError::find). The pair is chosen in one place
/// per cause type, so a site cannot build an error whose category and cause
/// disagree. A boundary still changes the blame of the error it becomes, with
/// [`blame_passed`](BunsenError::blame_passed) or
/// [`with_blame`](BunsenError::with_blame).
///
/// The [category](BunsenErrorCategory) set is closed; cause types are how a
/// subsystem, in bunsen or downstream, names failures of its own. A type that
/// implements it cannot also have a `From` of its own into `BunsenError`: the
/// two impls conflict.
///
/// ```
/// use std::{
///     borrow::Cow,
///     fmt,
/// };
///
/// use bunsen::errors::{
///     BunsenBlame,
///     BunsenCause,
///     BunsenError,
///     BunsenErrorCategory,
///     BunsenResult,
/// };
///
/// /// A plan step that no device can run.
/// #[derive(Debug)]
/// struct NoDevice {
///     step: String,
///     tried: Vec<String>,
/// }
///
/// impl fmt::Display for NoDevice {
///     fn fmt(
///         &self,
///         f: &mut fmt::Formatter<'_>,
///     ) -> fmt::Result {
///         write!(f, "no device runs step {:?}", self.step)
///     }
/// }
///
/// impl std::error::Error for NoDevice {}
///
/// impl BunsenCause for NoDevice {
///     fn category(&self) -> BunsenErrorCategory {
///         BunsenErrorCategory::Unsupported
///     }
///
///     fn blame(&self) -> BunsenBlame {
///         BunsenBlame::Environment
///     }
///
///     fn details(&self) -> Option<Cow<'_, str>> {
///         Some(Cow::Owned(self.tried.join("\n")))
///     }
/// }
///
/// fn place(step: &str) -> BunsenResult<()> {
///     Err(NoDevice {
///         step: step.to_string(),
///         tried: vec!["cuda:0".to_string(), "cpu".to_string()],
///     })?
/// }
///
/// let e = place("matmul").unwrap_err();
/// assert_eq!(e.category(), BunsenErrorCategory::Unsupported);
/// assert_eq!(e.blame(), BunsenBlame::Environment);
/// assert_eq!(e.to_string(), "no device runs step \"matmul\"");
/// assert_eq!(e.details(), Some("cuda:0\ncpu"));
/// assert_eq!(e.find::<NoDevice>().unwrap().step, "matmul");
/// ```
pub trait BunsenCause: Error + Send + Sync + 'static {
    /// The category of the error this cause is: what happened.
    fn category(&self) -> BunsenErrorCategory;

    /// The blame of the error this cause is: who must change.
    ///
    /// The category's [default blame](BunsenErrorCategory::default_blame),
    /// unless the cause type knows better.
    fn blame(&self) -> BunsenBlame {
        self.category().default_blame()
    }

    /// The multi-line details, if there are any: the evidence behind the
    /// one-line `Display`, such as a diff table, a dump or a list.
    ///
    /// The error's [report](BunsenError::report) prints them under the
    /// message; its one-line `Display` leaves them out.
    fn details(&self) -> Option<Cow<'_, str>> {
        None
    }

    /// Advice for the reader, if the cause type knows the remedy: what to
    /// set, what to run.
    ///
    /// The error starts with it as its first [help](BunsenError::help) line;
    /// the report prints it as `help:`, and the one-line `Display` leaves it
    /// out.
    fn help(&self) -> Option<Cow<'_, str>> {
        None
    }
}

impl<C: BunsenCause> From<C> for BunsenError {
    /// The error `cause` is: its category, blame, details and help, with the
    /// cause kept as the error's cause and its `Display` as the message.
    #[track_caller]
    fn from(cause: C) -> Self {
        let (category, blame) = (cause.category(), cause.blame());
        let details = cause.details().map(Cow::into_owned);
        let help = cause.help().map(Cow::into_owned);
        let mut error = BunsenError::from_cause_blamed(category, blame, cause, Location::caller());
        if let Some(details) = details {
            error = error.with_details(details);
        }
        if let Some(help) = help {
            error = error.with_help(help);
        }
        error
    }
}

#[cfg(test)]
mod tests {
    use alloc::{
        string::{
            String,
            ToString,
        },
        vec,
        vec::Vec,
    };
    use core::fmt;

    use super::*;
    use crate::errors::{
        BunsenResult,
        ConstraintError,
        LookupError,
        Rule,
    };

    /// A cause type as a downstream crate writes one.
    #[derive(Debug)]
    struct Shortfall {
        needed: usize,
        got: usize,
        log: Vec<String>,
    }

    impl fmt::Display for Shortfall {
        fn fmt(
            &self,
            f: &mut fmt::Formatter<'_>,
        ) -> fmt::Result {
            write!(f, "needed {}, got {}", self.needed, self.got)
        }
    }

    impl Error for Shortfall {}

    impl BunsenCause for Shortfall {
        fn category(&self) -> BunsenErrorCategory {
            BunsenErrorCategory::Refused
        }

        fn details(&self) -> Option<Cow<'_, str>> {
            (!self.log.is_empty()).then(|| Cow::Owned(self.log.join("\n")))
        }
    }

    fn reserve(
        needed: usize,
        got: usize,
        log: Vec<String>,
    ) -> BunsenResult<()> {
        if got < needed {
            Err(Shortfall { needed, got, log })?;
        }
        Ok(())
    }

    /// A downstream cause converts with `?`: its category, its default blame
    /// (the trait's `blame` unchanged), its details, its text as the message,
    /// and the cause findable; with no details, the error has none.
    #[test]
    fn test_custom_cause_through_question_mark() {
        assert!(reserve(1, 1, vec![]).is_ok());

        let e = reserve(3, 1, vec!["a: 1".to_string(), "b: 0".to_string()]).unwrap_err();
        assert_eq!(e.category(), BunsenErrorCategory::Refused);
        assert_eq!(e.blame(), BunsenBlame::User);
        assert_eq!(e.message(), "needed 3, got 1");
        assert_eq!(e.details(), Some("a: 1\nb: 0"));
        assert_eq!(e.find::<Shortfall>().unwrap().needed, 3);

        let e = reserve(3, 1, vec![]).unwrap_err();
        assert_eq!(e.details(), None);
    }

    /// The error is built where the conversion happens: its location is the
    /// `?` or `into()`, not this module.
    #[test]
    fn test_location_is_the_conversion_site() {
        let line = line!() + 1;
        let e: BunsenError = ConstraintError::new("A", "b", Rule::ZeroOrEmpty).into();
        assert_eq!(e.location().file(), file!());
        assert_eq!(e.location().line(), line);
    }

    /// A blame change on the converted error is recorded, and leaves the
    /// cause's own pair alone.
    #[test]
    fn test_boundary_changes_the_error_not_the_cause() {
        let cause = LookupError::missing("model", "tiny");
        let e = BunsenError::from(cause.clone()).blame_passed(BunsenBlame::Resource);
        assert_eq!(e.blame(), BunsenBlame::User);
        let e = BunsenError::from(cause.clone()).with_blame(BunsenBlame::Caller);
        assert_eq!(e.blame(), BunsenBlame::Caller);
        assert_eq!(e.find::<LookupError>().unwrap().blame(), BunsenBlame::User);
    }
}
