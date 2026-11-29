//! `assert_meta!`: what the implementors of a `{Name}Meta` trait answer.

pub use crate::__assert_meta as assert_meta;

/// Asserts what each implementor of a `{Name}Meta` trait answers: the one
/// idiom for "the config and the module answer the meta alike"
/// ([`burner::module`](crate::burner::module)'s Config/Module/Meta rule).
///
/// - `assert_meta!([a, b, ..] => { m1: v1, m2: v2, .. })` pins each answer:
///   every implementor's `m()` is `v`. A wrong shared default fails here.
/// - `assert_meta!([a, b, ..] agree => m1, m2, ..)` checks only that every
///   implementor answers each method as the first one does.
///
/// Each implementor is its own expression, so a Meta trait need not be
/// `dyn`-compatible; a failure names the implementor and the method.
///
/// ```
/// use bunsen::support::testing::assert_meta;
///
/// trait AreaMeta {
///     fn width(&self) -> usize;
///     fn height(&self) -> usize;
///     fn area(&self) -> usize {
///         self.width() * self.height()
///     }
/// }
/// struct Config(usize, usize);
/// struct Module {
///     w: usize,
///     h: usize,
/// }
/// impl AreaMeta for Config {
///     fn width(&self) -> usize {
///         self.0
///     }
///     fn height(&self) -> usize {
///         self.1
///     }
/// }
/// impl AreaMeta for Module {
///     fn width(&self) -> usize {
///         self.w
///     }
///     fn height(&self) -> usize {
///         self.h
///     }
/// }
///
/// let (config, module) = (Config(2, 3), Module { w: 2, h: 3 });
/// assert_meta!([config, module] => { width: 2, height: 3, area: 6 });
/// assert_meta!([config, module] agree => width, height, area);
/// ```
#[doc(hidden)]
#[macro_export]
macro_rules! __assert_meta {
    ([$($who:expr),+ $(,)?] => { $($pins:tt)+ }) => {
        $crate::__assert_meta!(@pin [$($pins)+]; $($who),+);
    };
    ([$first:expr $(, $who:expr)+ $(,)?] agree => $($methods:tt)+) => {
        $crate::__assert_meta!(@agree $first; [$($methods)+]; $($who),+);
    };
    (@pin [$($pins:tt)+]; $who:expr $(, $rest:expr)*) => {
        $crate::__assert_meta!(@pin_one $who; $($pins)+);
        $crate::__assert_meta!(@pin [$($pins)+]; $($rest),*);
    };
    (@pin [$($pins:tt)+];) => {};
    (@pin_one $who:expr; $($method:ident : $value:expr),+ $(,)?) => {
        let __assert_meta_who = &$who;
        $(
            ::core::assert_eq!(
                __assert_meta_who.$method(),
                $value,
                "{}.{}()",
                ::core::stringify!($who),
                ::core::stringify!($method)
            );
        )+
    };
    (@agree $first:expr; [$($methods:tt)+]; $who:expr $(, $rest:expr)*) => {
        $crate::__assert_meta!(@agree_one $first; $who; $($methods)+);
        $crate::__assert_meta!(@agree $first; [$($methods)+]; $($rest),*);
    };
    (@agree $first:expr; [$($methods:tt)+];) => {};
    (@agree_one $first:expr; $who:expr; $($method:ident),+ $(,)?) => {
        let (__assert_meta_first, __assert_meta_who) = (&$first, &$who);
        $(
            ::core::assert_eq!(
                __assert_meta_who.$method(),
                __assert_meta_first.$method(),
                "{}.{}() against {}'s",
                ::core::stringify!($who),
                ::core::stringify!($method),
                ::core::stringify!($first)
            );
        )+
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    trait PairMeta {
        fn a(&self) -> usize;
        fn b(&self) -> usize {
            self.a() * 2
        }
    }
    struct One(usize);
    struct Two(usize, usize);
    impl PairMeta for One {
        fn a(&self) -> usize {
            self.0
        }
    }
    impl PairMeta for Two {
        fn a(&self) -> usize {
            self.0
        }

        fn b(&self) -> usize {
            self.1
        }
    }

    /// The pin form passes when every implementor answers each method with
    /// its pinned value.
    #[test]
    fn test_assert_meta_pins() {
        assert_meta!([One(3), Two(3, 6)] => { a: 3, b: 6 });
    }

    /// The `agree` form passes when every implementor answers each method
    /// alike.
    #[test]
    fn test_assert_meta_agrees() {
        assert_meta!([One(3), Two(3, 6)] agree => a, b);
    }

    /// A pin that misses panics, naming the implementor and the method.
    #[test]
    #[should_panic(expected = "Two(3, 7).b()")]
    fn test_assert_meta_pin_names_the_implementor() {
        assert_meta!([One(3), Two(3, 7)] => { a: 3, b: 6 });
    }

    /// A disagreement panics, naming the implementor that differs and the first
    /// one it is checked against.
    #[test]
    #[should_panic(expected = "Two(3, 7).b() against One(3)'s")]
    fn test_assert_meta_agree_names_both() {
        assert_meta!([One(3), Two(3, 7)] agree => a, b);
    }
}
