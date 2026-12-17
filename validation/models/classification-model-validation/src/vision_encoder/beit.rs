//! The `beit` kit's rows, against timm: `BEiT` and `BEiT v2`.

use validation_support::photos::PhotoFixtureLayout;

/// The `test => "row"` pairs of [`ROWS`]: `rows!(check)` writes a
/// test of each row ([`validation_support::row_tests!`]).
macro_rules! rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            beit_base_patch16_224_in22k_ft_in22k_in1k => "timm/beit_base_patch16_224.in22k_ft_in22k_in1k",
            beit_base_patch16_384_in22k_ft_in22k_in1k => "timm/beit_base_patch16_384.in22k_ft_in22k_in1k",
            beitv2_base_patch16_224_in1k_ft_in22k_in1k => "timm/beitv2_base_patch16_224.in1k_ft_in22k_in1k",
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
    "/testdata/vision_encoder/beit"
));

rows!(
    #[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
    crate::checks::check_row
);
