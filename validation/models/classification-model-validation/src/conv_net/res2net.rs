//! The `res2net` kit's rows, against timm: `Res2Net` and `Res2NeXt`.

use validation_support::photos::PhotoFixtureLayout;

/// The `test => "row"` pairs of [`ROWS`]: `rows!(check)` writes a
/// test of each row ([`validation_support::row_tests!`]).
macro_rules! rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            res2net50_26w_4s_in1k => "timm/res2net50_26w_4s.in1k",
            res2next50_in1k => "timm/res2next50.in1k",
            res2net50d_in1k => "timm/res2net50d.in1k",
        );
    };
}
rows!(
    /// The family's rows.
    pub const ROWS
);

/// Where the family's fixtures are.
pub const FIXTURES: PhotoFixtureLayout = crate::FIXTURES.in_testdata(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/testdata/conv_net/res2net"
));

rows!(
    #[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
    crate::checks::check_row
);
