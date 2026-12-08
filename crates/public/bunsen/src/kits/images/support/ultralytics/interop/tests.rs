//! A release file's container, read from a toy.
//!
//! `testdata/yolo/toy_v8_cls.pt` is a tiny seeded `YOLOv8` classifier saved as
//! the release files are
//! (`validation/tools/agpl/gen_yolo_cls_toy_fixtures.py`): a pickle whose
//! `model` is the pickled module, in float16, with an `epoch` beside it.

use burn::tensor::DType;

use super::*;
use crate::{
    errors::testing::ErrorMatcher,
    support::testing::testdata,
};

/// The module's state dict reads from the pickle's `model`, every float in
/// float16 and every counter `int64`, under the layer table's names.
#[test]
fn test_the_toy_reads_as_its_state_dict() {
    let tensors = read_ultralytics_tensors(&testdata!("yolo").join("toy_v8_cls.pt")).unwrap();
    let find = |name: &str| {
        tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("{name}"))
    };
    let stem = find("model.0.conv.weight");
    assert_eq!(
        (stem.shape.as_slice(), stem.dtype),
        (&[8, 3, 3, 3][..], DType::F16)
    );
    let unit = find("model.2.m.0.cv1.bn.running_var");
    assert_eq!((unit.shape.as_slice(), unit.dtype), (&[8][..], DType::F16));
    assert_eq!(find("model.2.cv1.bn.num_batches_tracked").dtype, DType::I64);
    let head = find("model.9.linear.weight");
    assert_eq!(head.shape.as_slice(), &[10, 1280]);
    assert!(
        tensors.iter().all(|t| t.name.starts_with("model.")),
        "only the module's tensors"
    );
}

/// The layer rekey of a conv layer's names, the counters dropped, maps the
/// toy's stem; a name no layer claims keeps its own.
#[test]
fn test_the_layers_rekey() {
    let rekey = ultralytics_layers_rekey([(0, "stem.steps.0.".into(), ultralytics_conv_rekey())]);
    assert_eq!(
        rekey.apply("model.0.bn.bias").as_deref(),
        Some("stem.steps.0.norm.bias")
    );
    assert_eq!(rekey.apply("model.0.bn.num_batches_tracked"), None);
    assert_eq!(
        rekey.apply("model.1.conv.weight").as_deref(),
        Some("model.1.conv.weight")
    );
}

/// A file that is not there is a `Lookup`; a pickle with no `model` is not
/// a release file.
#[test]
fn test_not_a_release_file() {
    let dir = tempfile::tempdir().unwrap();
    ErrorMatcher::lookup().assert_err(&read_ultralytics_tensors(&dir.path().join("absent.pt")));
    ErrorMatcher::invalid_resource().assert_err(&read_ultralytics_tensors(
        &testdata!("yolo").join("toy_v8_cls.safetensors"),
    ));
}
