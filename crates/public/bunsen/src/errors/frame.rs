//! `Frame` and `BlameChange`: what an error passed through.

use alloc::borrow::Cow;
use core::panic::Location;

use crate::errors::BunsenBlame;

/// One line of context on a [`BunsenError`](crate::errors::BunsenError): what
/// the code was doing when the error passed through it.
///
/// Frames are narrative. They print in the error's `Display` and in its
/// [report](crate::errors::BunsenError::report), and nothing should branch on
/// them: what went wrong is the error's category, blame and cause. A frame may
/// carry multi-line details, which only the report prints.
///
/// Frames are added with [`ResultContext`](crate::errors::ResultContext) or
/// [`BunsenError::context`](crate::errors::BunsenError::context), and record
/// the source location of that call.
#[derive(Clone, Debug)]
pub struct Frame {
    message: Cow<'static, str>,
    details: Option<Cow<'static, str>>,
    location: &'static Location<'static>,
}

impl Frame {
    pub(crate) fn new(
        message: Cow<'static, str>,
        details: Option<Cow<'static, str>>,
        location: &'static Location<'static>,
    ) -> Self {
        Self {
            message,
            details,
            location,
        }
    }

    /// The one-line message.
    pub fn message(&self) -> &str {
        &self.message
    }

    /// The multi-line details, if any.
    pub fn details(&self) -> Option<&str> {
        self.details.as_deref()
    }

    /// Where the frame was added.
    pub fn location(&self) -> &'static Location<'static> {
        self.location
    }
}

/// How a [`BlameChange`] was made.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlameChangeMode {
    /// [`with_blame`](crate::errors::BunsenError::with_blame): the site knows
    /// the blame, and sets it outright.
    Set,

    /// [`blame_passed`](crate::errors::BunsenError::blame_passed): a boundary
    /// says where the value it passed came from.
    Passed,
}

impl BlameChangeMode {
    /// The mode's name, as the report prints it: `set` or `passed`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Set => "set",
            Self::Passed => "passed",
        }
    }
}

/// A change of an error's [blame](crate::errors::BunsenBlame): a
/// [`with_blame`](crate::errors::BunsenError::with_blame) or
/// [`blame_passed`](crate::errors::BunsenError::blame_passed) that changed it.
///
/// The report prints blame changes; `Display` does not.
#[derive(Clone, Copy, Debug)]
pub struct BlameChange {
    from: BunsenBlame,
    to: BunsenBlame,
    mode: BlameChangeMode,
    location: &'static Location<'static>,
}

impl BlameChange {
    pub(crate) fn new(
        from: BunsenBlame,
        to: BunsenBlame,
        mode: BlameChangeMode,
        location: &'static Location<'static>,
    ) -> Self {
        Self {
            from,
            to,
            mode,
            location,
        }
    }

    /// The blame before the change.
    pub fn from(&self) -> BunsenBlame {
        self.from
    }

    /// The blame after the change.
    pub fn to(&self) -> BunsenBlame {
        self.to
    }

    /// How the change was made.
    pub fn mode(&self) -> BlameChangeMode {
        self.mode
    }

    /// Where the change was made.
    pub fn location(&self) -> &'static Location<'static> {
        self.location
    }
}
