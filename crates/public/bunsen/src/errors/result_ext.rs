//! Extension traits on results.

use alloc::borrow::Cow;
use core::{
    error::Error,
    fmt::Display,
};

use crate::errors::{
    BunsenBlame,
    BunsenError,
    BunsenErrorCategory,
    BunsenResult,
};

/// Adds [`ok_or_panic`](Self::ok_or_panic) to every `Result` whose error is
/// `Display`.
///
/// This is how the `x` half of a `try_x` / `x` pair is written:
/// `try_x(..).ok_or_panic()`. See the
/// [convention](crate::errors#convention-try_x-and-x).
pub trait WithOkOrPanic<T> {
    /// Unwraps the `Result`, or panics with the error's alternate `Display`
    /// (`{:#}`).
    ///
    /// For a [`BunsenError`](crate::errors::BunsenError), that is its full
    /// [report](crate::errors::BunsenError::report): category and blame,
    /// message, details,
    /// frames and causes, with their line breaks intact. [`Result::unwrap`]
    /// instead prints the error's `Debug` form after a fixed prefix. The panic
    /// points at the caller of `ok_or_panic`.
    #[track_caller]
    fn ok_or_panic(self) -> T;
}

impl<T, E> WithOkOrPanic<T> for Result<T, E>
where
    E: Display,
{
    #[track_caller]
    fn ok_or_panic(self) -> T {
        match self {
            Ok(t) => t,
            Err(e) => panic!("{e:#}"),
        }
    }
}

/// Adds context and blame changes to a [`BunsenResult`].
///
/// Each method leaves `Ok` untouched and changes only an `Err`. They are the
/// `Result` forms of the methods of the same names on
/// [`BunsenError`](crate::errors::BunsenError), and record the source location
/// of the call. See the [module docs](crate::errors#context-and-details).
pub trait ResultContext<T> {
    /// Adds a frame of context: what the code was doing.
    #[track_caller]
    fn context(
        self,
        frame: impl Display,
    ) -> BunsenResult<T>;

    /// Adds a frame of context built only on error.
    #[track_caller]
    fn with_context<D, F>(
        self,
        f: F,
    ) -> BunsenResult<T>
    where
        D: Display,
        F: FnOnce() -> D;

    /// Adds a frame of context with multi-line details, both built only on
    /// error: `f` returns `(frame, details)`.
    #[track_caller]
    fn context_details<M, D, F>(
        self,
        f: F,
    ) -> BunsenResult<T>
    where
        M: Display,
        D: Display,
        F: FnOnce() -> (M, D);

    /// Sets the blame outright. See
    /// [`BunsenError::with_blame`](crate::errors::BunsenError::with_blame).
    #[track_caller]
    fn with_blame(
        self,
        blame: BunsenBlame,
    ) -> BunsenResult<T>;

    /// Passes the blame, at a boundary: the value this code passed came from
    /// `blame`. See
    /// [`BunsenError::blame_passed`](crate::errors::BunsenError::blame_passed).
    #[track_caller]
    fn blame_passed(
        self,
        blame: BunsenBlame,
    ) -> BunsenResult<T>;
}

impl<T> ResultContext<T> for BunsenResult<T> {
    #[track_caller]
    fn context(
        self,
        frame: impl Display,
    ) -> BunsenResult<T> {
        match self {
            Ok(t) => Ok(t),
            Err(e) => Err(e.context(frame)),
        }
    }

    #[track_caller]
    fn with_context<D, F>(
        self,
        f: F,
    ) -> BunsenResult<T>
    where
        D: Display,
        F: FnOnce() -> D,
    {
        match self {
            Ok(t) => Ok(t),
            Err(e) => Err(e.context(f())),
        }
    }

    #[track_caller]
    fn context_details<M, D, F>(
        self,
        f: F,
    ) -> BunsenResult<T>
    where
        M: Display,
        D: Display,
        F: FnOnce() -> (M, D),
    {
        match self {
            Ok(t) => Ok(t),
            Err(e) => {
                let (frame, details) = f();
                Err(e.context_details(frame, details))
            }
        }
    }

    #[track_caller]
    fn with_blame(
        self,
        blame: BunsenBlame,
    ) -> BunsenResult<T> {
        match self {
            Ok(t) => Ok(t),
            Err(e) => Err(e.with_blame(blame)),
        }
    }

    #[track_caller]
    fn blame_passed(
        self,
        blame: BunsenBlame,
    ) -> BunsenResult<T> {
        match self {
            Ok(t) => Ok(t),
            Err(e) => Err(e.blame_passed(blame)),
        }
    }
}

/// Wraps a foreign error in a [`BunsenError`] of a stated category, keeping
/// it as the cause.
///
/// `result.or_category(category, message)` is
/// `result.map_err(|e| BunsenError::new(category, message).with_cause(e))`:
/// the error is the category's, at its
/// [default blame](BunsenErrorCategory::default_blame), with a message of the
/// caller's own, built where `or_category` is called. The foreign error stays
/// findable with [`find`](BunsenError::find), and the report prints its text
/// as "caused by", so the message need not repeat it. See the
/// [module docs](crate::errors#wrapping-a-foreign-error).
///
/// Implemented for every `Result` whose error is `Error + Send + Sync +
/// 'static`. For an `io::Error`, prefer
/// [`sys_at`](crate::errors::sys_at) or [`sys_op`](crate::errors::sys_op),
/// which sort it by its `io::ErrorKind`.
pub trait ForeignResultExt<T> {
    /// Wraps an `Err` as an error of `category` with `message`, keeping the
    /// error as its cause.
    #[track_caller]
    fn or_category(
        self,
        category: BunsenErrorCategory,
        message: impl Into<Cow<'static, str>>,
    ) -> BunsenResult<T>;

    /// Wraps an `Err` as an error of `category` with a message built only on
    /// error, keeping the error as its cause.
    #[track_caller]
    fn or_category_with<M, F>(
        self,
        category: BunsenErrorCategory,
        message: F,
    ) -> BunsenResult<T>
    where
        M: Into<Cow<'static, str>>,
        F: FnOnce() -> M;
}

impl<T, E> ForeignResultExt<T> for Result<T, E>
where
    E: Error + Send + Sync + 'static,
{
    #[track_caller]
    fn or_category(
        self,
        category: BunsenErrorCategory,
        message: impl Into<Cow<'static, str>>,
    ) -> BunsenResult<T> {
        match self {
            Ok(t) => Ok(t),
            Err(e) => Err(BunsenError::new(category, message).with_cause(e)),
        }
    }

    #[track_caller]
    fn or_category_with<M, F>(
        self,
        category: BunsenErrorCategory,
        message: F,
    ) -> BunsenResult<T>
    where
        M: Into<Cow<'static, str>>,
        F: FnOnce() -> M,
    {
        match self {
            Ok(t) => Ok(t),
            Err(e) => Err(BunsenError::new(category, message()).with_cause(e)),
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::string::{
        String,
        ToString,
    };

    use super::*;

    fn try_example(
        value: i32,
        throw: bool,
    ) -> Result<i32, String> {
        if throw {
            Err("throwing".to_string())
        } else {
            Ok(value)
        }
    }

    /// `ok_or_panic` on an `Ok` returns the value.
    #[test]
    fn test_expect_unwrap() {
        let result = try_example(42, false);
        assert_eq!(result.ok_or_panic(), 42);
    }

    /// `ok_or_panic` on an `Err` panics with the error's text.
    #[should_panic(expected = "throwing")]
    #[test]
    fn test_expect_unwrap_panic() {
        let result = try_example(42, true);
        result.ok_or_panic();
    }

    /// `ok_or_panic` on a `BunsenError` panics with its report, headed
    /// `error[<category>/<blame>]`.
    #[should_panic(expected = "error[Constraint/Caller]: stride is zero")]
    #[test]
    fn test_ok_or_panic_prints_the_report() {
        let result: BunsenResult<()> = Err(BunsenError::constraint("stride is zero"));
        result.ok_or_panic();
    }

    /// Context and blame changes on an `Ok` pass the value through.
    #[test]
    fn test_context_on_ok_is_untouched() {
        let r: BunsenResult<i32> = Ok(3);
        assert_eq!(
            r.context("x")
                .with_blame(BunsenBlame::Caller)
                .blame_passed(BunsenBlame::User)
                .unwrap(),
            3
        );
    }

    /// `or_category` builds an error of the stated category at its default
    /// blame, with the caller's message, at the call site; the foreign error is
    /// findable and prints as "caused by", not in the message.
    #[test]
    fn test_or_category_keeps_the_cause() {
        let parsed: Result<u32, core::num::ParseIntError> = "x".parse::<u32>();
        let line = line!() + 2;
        let e = parsed
            .or_category(BunsenErrorCategory::Malformed, "a port number")
            .unwrap_err();
        assert_eq!(e.category(), BunsenErrorCategory::Malformed);
        assert_eq!(e.blame(), BunsenBlame::Resource);
        assert_eq!(e.message(), "a port number");
        assert_eq!(e.to_string(), "a port number");
        assert!(e.find::<core::num::ParseIntError>().is_some());
        assert!(e.source().is_some());
        assert_eq!(e.location().line(), line);
        assert!(e.location().file().ends_with("result_ext.rs"));
        let report = alloc::format!("{e:#}");
        assert!(
            report.contains("caused by: invalid digit found in string"),
            "{report}"
        );
    }

    /// `or_category_with` builds its message only on error, and keeps the
    /// blame a later `with_blame` sets.
    #[test]
    fn test_or_category_with_is_lazy() {
        let ok: Result<u32, core::num::ParseIntError> = Ok(3);
        let value = ok
            .or_category_with(BunsenErrorCategory::Constraint, || -> String {
                panic!("built on Ok")
            })
            .unwrap();
        assert_eq!(value, 3);

        let line = line!() + 3;
        let e = "-1"
            .parse::<u32>()
            .or_category_with(BunsenErrorCategory::Constraint, || {
                alloc::format!("`--port {}` is not a port", "-1")
            })
            .with_blame(BunsenBlame::User)
            .unwrap_err();
        assert_eq!(e.category(), BunsenErrorCategory::Constraint);
        assert_eq!(e.blame(), BunsenBlame::User);
        assert_eq!(e.message(), "`--port -1` is not a port");
        assert!(e.find::<core::num::ParseIntError>().is_some());
        assert_eq!(e.location().line(), line);
    }
}
