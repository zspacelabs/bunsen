//! The `xcit` kit's rows, against timm: `XCiT`'s cross-covariance attention.

use validation_support::photos::PhotoFixtureLayout;

/// The `test => "row"` pairs of [`ROWS`]: `rows!(check)` writes a
/// test of each row ([`validation_support::row_tests!`]).
macro_rules! rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            xcit_nano_12_p16_224_fb_in1k => "timm/xcit_nano_12_p16_224.fb_in1k",
            xcit_tiny_12_p8_224_fb_dist_in1k => "timm/xcit_tiny_12_p8_224.fb_dist_in1k",
            xcit_small_24_p16_384_fb_dist_in1k => "timm/xcit_small_24_p16_384.fb_dist_in1k",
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
    "/testdata/vision_encoder/xcit"
));

rows!(
    #[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
    crate::checks::check_row
);
