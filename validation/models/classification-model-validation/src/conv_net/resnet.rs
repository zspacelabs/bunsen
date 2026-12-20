//! The `resnet` kit's rows, against timm: torchvision's `ResNets`, and timm's
//! hub `ResNets` and their kin (`ResNeXt`, wide, SE, ECA, blur-pooled,
//! anti-aliased, `ResNet-RS`).

use validation_support::photos::PhotoFixtureLayout;

/// The `test => "row"` pairs of [`ROWS`]: `rows!(check)` writes a
/// test of each row ([`validation_support::row_tests!`]).
macro_rules! rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            resnet18 => "torchvision/resnet18",
            resnet50 => "torchvision/resnet50",
            resnet18_a1_in1k => "timm/resnet18.a1_in1k",
            resnet26_bt_in1k => "timm/resnet26.bt_in1k",
            resnet50_a1_in1k => "timm/resnet50.a1_in1k",
            resnet101_tv2_in1k => "timm/resnet101.tv2_in1k",
            resnet50_gn_a1h_in1k => "timm/resnet50_gn.a1h_in1k",
            resnext50_32x4d_a1h_in1k => "timm/resnext50_32x4d.a1h_in1k",
            wide_resnet50_2_racm_in1k => "timm/wide_resnet50_2.racm_in1k",
            resnet50d_a1_in1k => "timm/resnet50d.a1_in1k",
            resnet26t_ra2_in1k => "timm/resnet26t.ra2_in1k",
            resnet50s_gluon_in1k => "timm/resnet50s.gluon_in1k",
            seresnet50_a1_in1k => "timm/seresnet50.a1_in1k",
            ecaresnet50d_miil_in1k => "timm/ecaresnet50d.miil_in1k",
            resnetblur50_bt_in1k => "timm/resnetblur50.bt_in1k",
            resnetaa50_a1h_in1k => "timm/resnetaa50.a1h_in1k",
            seresnextaa101d_32x8d_sw_in12k_ft_in1k_288 => "timm/seresnextaa101d_32x8d.sw_in12k_ft_in1k_288",
            resnetrs50_tf_in1k => "timm/resnetrs50.tf_in1k",
            resnetaa50d_sw_in12k => "timm/resnetaa50d.sw_in12k",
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
    "/testdata/conv_net/resnet"
));

rows!(
    #[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
    crate::checks::check_row
);
