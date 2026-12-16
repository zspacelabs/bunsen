//! A row's name in a test path, and a crate's row lists and row tests.

/// A model id's segment in a test path, and an image row's fixture name:
/// its last `/` part, `-` and `.` as `_` (`qwen3-0.6b` is `qwen3_0_6b`,
/// `timm/resnet50.a1_in1k` is `resnet50_a1_in1k`), and the `@` of a row at a
/// revision as `__` (`m-base@stage1-step1` is `m_base__stage1_step1`).
///
/// `cargo validate` selects a model's tests by it, so a crate's test path
/// for a row is this segment.
pub fn segment(model: &str) -> String {
    model
        .rsplit('/')
        .next()
        .unwrap_or(model)
        .replace('@', "__")
        .replace(['-', '.'], "_")
}

/// A crate's rows, from one list of `test => "row"` pairs: given
/// `const NAME`, the rows as a `&[&str]` const, in the list's order; given a
/// check fn, one `#[test]` per row, named `test`, calling the check with the
/// row.
///
/// A crate writes each of its row lists once, as a `macro_rules!` that hands
/// its pairs to this macro, and calls that macro for the list's const and in
/// each module that tests the rows:
///
/// ```text
/// macro_rules! rows {
///     ($($with:tt)+) => {
///         validation_support::row_tests!($($with)+;
///             qwen3_0_6b => "qwen3-0.6b",
///             qwen3_1_7b => "qwen3-1.7b",
///         );
///     };
/// }
/// rows!(
///     /// The rows `testdata/transformers.json` holds.
///     pub const ROWS
/// );
///
/// // In `greedy.rs`: the tests `greedy::qwen3_0_6b` and `greedy::qwen3_1_7b`.
/// rows!(check_row);
/// ```
///
/// A test's name is its row's test-path [`segment`], as `cargo validate`
/// selects a row's tests by it, unless a crate names its tests otherwise.
/// Every test is `#[serial_test::serial]` (the calling crate depends on
/// `serial_test`): a row's check loads its model. Attributes before the
/// check fn go on every test (`#[ignore = "..."] check_row`), those before
/// a pair on that row's test alone; the const takes the attributes before
/// `const` (its docs) and leaves the pairs' out.
#[macro_export]
macro_rules! row_tests {
    (@each [$($attrs:tt)*] $check:path;) => {};
    (
        @each [$($attrs:tt)*] $check:path;
        $(#[$test_attr:meta])* $test:ident => $row:literal $(, $($rest:tt)*)?
    ) => {
        $($attrs)*
        $(#[$test_attr])*
        #[test]
        #[serial_test::serial]
        #[allow(non_snake_case)]
        fn $test() {
            $check($row);
        }

        $crate::row_tests!(@each [$($attrs)*] $check; $($($rest)*)?);
    };
    (
        $(#[$attr:meta])*
        $vis:vis const $name:ident;
        $($(#[$test_attr:meta])* $test:ident => $row:literal),* $(,)?
    ) => {
        $(#[$attr])*
        $vis const $name: &[&str] = &[$($row),*];
    };
    ($(#[$attr:meta])* $check:path; $($pairs:tt)*) => {
        $crate::row_tests!(@each [$(#[$attr])*] $check; $($pairs)*);
    };
}

/// The rows of `lists`, in order, as one array of `N`, their count: a
/// crate's list of every row over the lists [`row_tests!`] writes its tests
/// from.
///
/// # Panics
/// When `N` is not the rows' count; in a `const`, at compile time.
pub const fn concat_rows<const N: usize>(lists: &[&[&'static str]]) -> [&'static str; N] {
    let mut rows = [""; N];
    let mut n = 0;
    let mut i = 0;
    while i < lists.len() {
        let mut j = 0;
        while j < lists[i].len() {
            rows[n] = lists[i][j];
            n += 1;
            j += 1;
        }
        i += 1;
    }
    assert!(n == N, "`N` is not the rows' count");
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    macro_rules! sample_rows {
        ($($with:tt)+) => {
            crate::row_tests!($($with)+;
                qwen3_0_6b => "qwen3-0.6b",
                /// A pair's attributes go on its test alone.
                olmicro_275m_base__stage1_step0161186 => "olmicro-275m-base@stage1-step0161186",
                resnet50_a1_in1k => "timm/resnet50.a1_in1k",
            );
        };
    }
    sample_rows!(
        /// The sample's rows.
        const SAMPLE_ROWS
    );

    /// Each row's test calls its check with one of the list's rows.
    fn check_sample_row(row: &str) {
        assert!(SAMPLE_ROWS.contains(&row), "{row}");
    }

    mod sample {
        use super::*;

        sample_rows!(check_sample_row);
    }

    #[test]
    fn test_row_tests_const() {
        assert_eq!(
            SAMPLE_ROWS,
            [
                "qwen3-0.6b",
                "olmicro-275m-base@stage1-step0161186",
                "timm/resnet50.a1_in1k"
            ]
        );
    }

    #[test]
    fn test_concat_rows() {
        const ROWS: &[&str] = &concat_rows::<{ SAMPLE_ROWS.len() + 1 }>(&[SAMPLE_ROWS, &["x"]]);
        assert_eq!(ROWS[..3], *SAMPLE_ROWS);
        assert_eq!(ROWS[3], "x");
    }

    #[test]
    fn test_segment() {
        assert_eq!(segment("qwen3-0.6b"), "qwen3_0_6b");
        assert_eq!(segment("openai/base"), "base");
        assert_eq!(
            segment("mistralai/voxtral-mini-4b-realtime-2602"),
            "voxtral_mini_4b_realtime_2602"
        );
        assert_eq!(segment("sortformer-v2.1"), "sortformer_v2_1");
        assert_eq!(segment("timm/resnet50.a1_in1k"), "resnet50_a1_in1k");
        assert_eq!(
            segment("olmicro-275m-base@stage1-step0100000"),
            "olmicro_275m_base__stage1_step0100000"
        );
    }
}
