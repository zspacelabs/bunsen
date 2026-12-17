//! The `resnest` kit's rows, against timm: `ResNeSt`'s split attention.

use validation_support::photos::PhotoFixtureLayout;

/// The `test => "row"` pairs of [`ROWS`]: `rows!(check)` writes a
/// test of each row ([`validation_support::row_tests!`]).
macro_rules! rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            resnest14d_gluon_in1k => "timm/resnest14d.gluon_in1k",
            resnest50d_in1k => "timm/resnest50d.in1k",
            resnest50d_4s2x40d_in1k => "timm/resnest50d_4s2x40d.in1k",
            resnest50d_1s4x24d_in1k => "timm/resnest50d_1s4x24d.in1k",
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
    "/testdata/conv_net/resnest"
));

rows!(
    #[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
    crate::checks::check_row
);
