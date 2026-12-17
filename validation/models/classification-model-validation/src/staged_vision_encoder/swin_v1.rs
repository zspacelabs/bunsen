//! The `swin_v1` kit's rows, against timm: Swin and `Swin S3`.

use validation_support::photos::PhotoFixtureLayout;

/// The `test => "row"` pairs of [`ROWS`]: `rows!(check)` writes a
/// test of each row ([`validation_support::row_tests!`]).
macro_rules! rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            swin_tiny_patch4_window7_224_ms_in1k => "timm/swin_tiny_patch4_window7_224.ms_in1k",
            swin_base_patch4_window12_384_ms_in22k_ft_in1k => "timm/swin_base_patch4_window12_384.ms_in22k_ft_in1k",
            swin_s3_tiny_224_ms_in1k => "timm/swin_s3_tiny_224.ms_in1k",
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
    "/testdata/staged_vision_encoder/swin_v1"
));

rows!(
    #[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
    crate::checks::check_row
);
