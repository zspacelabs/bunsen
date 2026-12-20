//! The `yolo_cls` kit's rows, the Ultralytics classifiers, against the
//! `ultralytics` package: their fixtures come from
//! `validation/tools/agpl/gen_ultralytics_cls_fixtures.py` (AGPL-3.0), in the
//! same form, from the same plan, as the timm families'.

use validation_support::photos::PhotoFixtureLayout;

/// The `test => "row"` pairs of [`ROWS`]: `ultralytics_rows!(check)` writes a
/// test of each row ([`validation_support::row_tests!`]).
#[macro_export]
macro_rules! ultralytics_rows {
    ($($with:tt)+) => {
        validation_support::row_tests!($($with)+;
            yolov8n_cls => "ultralytics/yolov8n-cls",
            yolov8s_cls => "ultralytics/yolov8s-cls",
            yolov8m_cls => "ultralytics/yolov8m-cls",
            yolov8l_cls => "ultralytics/yolov8l-cls",
            yolov8x_cls => "ultralytics/yolov8x-cls",
            yolo11n_cls => "ultralytics/yolo11n-cls",
            yolo11s_cls => "ultralytics/yolo11s-cls",
            yolo11m_cls => "ultralytics/yolo11m-cls",
            yolo11l_cls => "ultralytics/yolo11l-cls",
            yolo11x_cls => "ultralytics/yolo11x-cls",
            yolo26n_cls => "ultralytics/yolo26n-cls",
            yolo26s_cls => "ultralytics/yolo26s-cls",
            yolo26m_cls => "ultralytics/yolo26m-cls",
            yolo26l_cls => "ultralytics/yolo26l-cls",
            yolo26x_cls => "ultralytics/yolo26x-cls",
        );
    };
}
ultralytics_rows!(
    /// The family's rows.
    pub const ROWS
);

/// Where the family's fixtures are.
pub const FIXTURES: PhotoFixtureLayout = crate::FIXTURES.in_testdata(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/testdata/conv_net/yolo_cls"
));

ultralytics_rows!(
    #[cfg(all(test, feature = "checkpoints", feature = "gpu-tests"))]
    crate::checks::check_row
);
