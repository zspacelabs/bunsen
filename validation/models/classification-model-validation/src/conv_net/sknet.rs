//! The `sknet` kit's rows, against timm: the selective-kernel `ResNets`.

use validation_support::photos::PhotoFixtureLayout;

/// The `test => "row"` pairs of [`ROWS`]: `rows!(check)` writes a
/// test of each row ([`validation_support::row_tests!`]).
macro_rules! rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            skresnet18_ra_in1k => "timm/skresnet18.ra_in1k",
            skresnet34_ra_in1k => "timm/skresnet34.ra_in1k",
            skresnext50_32x4d_ra_in1k => "timm/skresnext50_32x4d.ra_in1k",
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
    "/testdata/conv_net/sknet"
));

rows!(
    #[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
    crate::checks::check_row
);
