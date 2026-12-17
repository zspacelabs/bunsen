//! The `deit` kit's rows, against timm: `DeiT`, distilled, and `DeiT III`.

use validation_support::photos::PhotoFixtureLayout;

/// The `test => "row"` pairs of [`ROWS`]: `rows!(check)` writes a
/// test of each row ([`validation_support::row_tests!`]).
macro_rules! rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            deit_small_patch16_224_fb_in1k => "timm/deit_small_patch16_224.fb_in1k",
            deit_base_distilled_patch16_224_fb_in1k => "timm/deit_base_distilled_patch16_224.fb_in1k",
            deit3_small_patch16_224_fb_in1k => "timm/deit3_small_patch16_224.fb_in1k",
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
    "/testdata/vision_encoder/deit"
));

rows!(
    #[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
    crate::checks::check_row
);
