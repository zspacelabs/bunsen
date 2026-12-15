//! `WithOkOrPanic` and `ResultContext`: extension traits on results.

use core::fmt::Display;

use crate::errors::{
    BunsenBlame,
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

#[cfg(test)]
mod tests {
    use alloc::string::{
        String,
        ToString,
    };

    use super::*;
    use crate::errors::BunsenError;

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
}
