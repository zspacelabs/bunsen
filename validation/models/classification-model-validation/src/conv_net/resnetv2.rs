//! The `resnetv2` kit's rows, against timm: the pre-activation `ResNets` (`BiT`
//! among them).

use validation_support::photos::PhotoFixtureLayout;

/// The `test => "row"` pairs of [`ROWS`]: `rows!(check)` writes a
/// test of each row ([`validation_support::row_tests!`]).
macro_rules! rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            resnetv2_50x1_bit_goog_in21k_ft_in1k => "timm/resnetv2_50x1_bit.goog_in21k_ft_in1k",
            resnetv2_50x1_bit_goog_in21k => "timm/resnetv2_50x1_bit.goog_in21k",
            resnetv2_50_a1h_in1k => "timm/resnetv2_50.a1h_in1k",
            resnetv2_18d_ra4_e3600_r224_in1k => "timm/resnetv2_18d.ra4_e3600_r224_in1k",
            resnetv2_50d_gn_ah_in1k => "timm/resnetv2_50d_gn.ah_in1k",
            resnetv2_50d_evos_ah_in1k => "timm/resnetv2_50d_evos.ah_in1k",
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
    "/testdata/conv_net/resnetv2"
));

rows!(
    #[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
    crate::checks::check_row
);
