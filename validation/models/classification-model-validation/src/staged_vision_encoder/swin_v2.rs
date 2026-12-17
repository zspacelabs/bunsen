//! The `swin_v2` kit's rows, against timm: `Swin V2`.

use validation_support::photos::PhotoFixtureLayout;

/// The `test => "row"` pairs of [`ROWS`]: `rows!(check)` writes a
/// test of each row ([`validation_support::row_tests!`]).
macro_rules! rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            swinv2_tiny_window8_256_ms_in1k => "timm/swinv2_tiny_window8_256.ms_in1k",
            swinv2_tiny_window16_256_ms_in1k => "timm/swinv2_tiny_window16_256.ms_in1k",
            swinv2_base_window12to16_192to256_ms_in22k_ft_in1k => "timm/swinv2_base_window12to16_192to256.ms_in22k_ft_in1k",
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
    "/testdata/staged_vision_encoder/swin_v2"
));

rows!(
    #[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
    crate::checks::check_row
);
