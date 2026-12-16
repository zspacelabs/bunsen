//! The YOLO dense predictors' shared catalog contract.

/// The name the Ultralytics tier's shared contracts are gathered under,
/// beside the kits'.
pub const ULTRALYTICS_KIT: &str = "ultralytics";

/// What every YOLO dense predictor's loader reads beside its geometry, as
/// an abstract build-catalog contract, `yolo-dense`: the release file
/// (`checkpoint`) and the `eval_transform`. The detector's, the semantic
/// segmenter's and the depth estimator's contracts extend it (`$base`)
/// with their geometry. Gathered by
/// [`kit_catalog_contracts`](crate::kits::support::pretrained::catalog_contracts::kit_catalog_contracts).
pub const YOLO_DENSE_CONTRACT: &str = include_str!("contract.yml");

/// The YOLO dense predictors' shared contract, by its name in the built-in
/// catalog's `$contracts`.
pub const YOLO_DENSE_CATALOG_CONTRACT: &str = "yolo-dense";

#[cfg(all(test, feature = "store"))]
mod tests {
    use super::*;
    use crate::{
        data::builds::CHECKPOINT,
        kits::{
            images::{
                detection::yolo::pretrained::{
                    YOLO_DET_CATALOG_CONTRACT,
                    YOLO_DET_CONTRACT,
                },
                support::card::EVAL_TRANSFORM,
            },
            support::pretrained::catalog_contracts::testing::assert_contract_slots,
        },
    };

    /// `yolo-dense` holds the release file and the eval transform, by the
    /// names the loaders read; the detector's contract extends it with its
    /// geometry.
    #[test]
    fn test_the_yolo_dense_contract() {
        assert_contract_slots(
            YOLO_DENSE_CONTRACT,
            YOLO_DENSE_CATALOG_CONTRACT,
            &[
                "abstract".to_string(),
                format!("{CHECKPOINT} [pytorch]"),
                format!("{EVAL_TRANSFORM}?: \"$object\""),
            ],
        );
        assert_contract_slots(
            YOLO_DET_CONTRACT,
            YOLO_DET_CATALOG_CONTRACT,
            &[
                format!("{CHECKPOINT} [pytorch]"),
                format!("{EVAL_TRANSFORM}?: \"$object\""),
                "geometry: \"geometry\"".to_string(),
            ],
        );
    }
}
