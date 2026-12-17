//! The `cait` kit's rows, against timm: `CaiT`'s class attention.

use validation_support::photos::PhotoFixtureLayout;

/// The `test => "row"` pairs of [`ROWS`]: `rows!(check)` writes a
/// test of each row ([`validation_support::row_tests!`]).
macro_rules! rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            cait_xxs24_224_fb_dist_in1k => "timm/cait_xxs24_224.fb_dist_in1k",
            cait_xs24_384_fb_dist_in1k => "timm/cait_xs24_384.fb_dist_in1k",
            cait_s24_224_fb_dist_in1k => "timm/cait_s24_224.fb_dist_in1k",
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
    "/testdata/vision_encoder/cait"
));

rows!(
    #[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
    crate::checks::check_row
);
