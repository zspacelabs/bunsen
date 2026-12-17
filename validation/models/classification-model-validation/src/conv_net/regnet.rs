//! The `regnet` kit's rows, against timm: `RegNetX`, Y, V and Z.

use validation_support::photos::PhotoFixtureLayout;

/// The `test => "row"` pairs of [`ROWS`]: `rows!(check)` writes a
/// test of each row ([`validation_support::row_tests!`]).
macro_rules! rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            regnetx_002_pycls_in1k => "timm/regnetx_002.pycls_in1k",
            regnety_032_ra_in1k => "timm/regnety_032.ra_in1k",
            regnety_008_tv_tv2_in1k => "timm/regnety_008_tv.tv2_in1k",
            regnety_120_sw_in12k => "timm/regnety_120.sw_in12k",
            regnety_320_seer => "timm/regnety_320.seer",
            regnety_160_swag_ft_in1k => "timm/regnety_160.swag_ft_in1k",
            regnetv_040_ra3_in1k => "timm/regnetv_040.ra3_in1k",
            regnetv_064_ra3_in1k => "timm/regnetv_064.ra3_in1k",
            regnetz_040_ra3_in1k => "timm/regnetz_040.ra3_in1k",
            regnetz_040_h_ra3_in1k => "timm/regnetz_040_h.ra3_in1k",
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
    "/testdata/conv_net/regnet"
));

rows!(
    #[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
    crate::checks::check_row
);
