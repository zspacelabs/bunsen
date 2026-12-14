//! A `PyTorch` checkpoint's pickle, read for its non-tensor values.

use alloc::{
    format,
    string::{
        String,
        ToString,
    },
    vec::Vec,
};
use std::{
    io::Read,
    path::Path,
};

use uast_core::PickleNode;

use super::pickle::{
    PickleTree,
    PickleValue,
};
use crate::errors::{
    BunsenError,
    BunsenResult,
    sys_at,
};

/// The pickle of a `torch.save` archive: its `data.pkl`, read as an object
/// graph. Nothing is imported, called or evaluated.
fn read_archive_pickle(path: &Path) -> BunsenResult<PickleTree> {
    let file = std::fs::File::open(path).map_err(sys_at("open a checkpoint", path))?;
    let invalid =
        |what: String| BunsenError::invalid_resource(format!("{}: {what}", path.display()));
    let mut archive =
        zip::ZipArchive::new(file).map_err(|e| invalid(format!("not a zip archive ({e})")))?;
    let name = archive
        .file_names()
        .filter_map(Result::ok)
        .map(|n| n.into_owned())
        .find(|n| n == "data.pkl" || n.ends_with("/data.pkl"))
        .ok_or_else(|| invalid("no data.pkl".to_string()))?;
    let mut bytes = Vec::new();
    archive
        .by_name(&name)
        .map_err(|e| invalid(format!("{name}: {e}")))?
        .read_to_end(&mut bytes)
        .map_err(sys_at("read a checkpoint's pickle", path))?;
    PickleTree::parse(&bytes).map_err(|e| e.context(format!("{}: {name}", path.display())))
}

/// The attribute `attribute` of the object a `torch.save` archive's pickle
/// holds under its top-level dict's `top_level_key` (a checkpoint's
/// `"model"`, a pickled module): one of the object's own attributes, which
/// [`read_pytorch_tensors_under`](super::read_pytorch_tensors_under) does not
/// read (it reads a module as its `state_dict()`). The pickle is read as an
/// object graph; nothing in it runs.
///
/// # Returns
/// The attribute as plain data; `None` when the object has no such attribute.
///
/// # Errors
/// [`InvalidResource`](crate::errors::BunsenErrorKind::InvalidResource) for a
/// file that is not a `torch.save` zip archive, a pickle that does not read,
/// a top level that is not a dict with `top_level_key`, or a value there that
/// is not an object with an attribute dict; the `io::Error` of a file that
/// cannot be read, through [`sys_at`].
pub fn read_pytorch_object_attribute(
    path: &Path,
    top_level_key: &str,
    attribute: &str,
) -> BunsenResult<Option<PickleValue>> {
    let tree = read_archive_pickle(path)?;
    let invalid = |what: &str| BunsenError::invalid_resource(format!("{}: {what}", path.display()));
    let root = tree.root().ok_or_else(|| invalid("an empty pickle"))?;
    if tree.kind(root) != Some(PickleNode::Dict) {
        return Err(invalid("a pickle whose top level is not a dict"));
    }
    let object = tree
        .entry(root, top_level_key)
        .ok_or_else(|| invalid(&format!("no `{top_level_key}` in the pickle's top level")))?;
    let state = tree.object_state(object).ok_or_else(|| {
        invalid(&format!(
            "`{top_level_key}` is not an object with attributes"
        ))
    })?;
    Ok(tree.entry(state, attribute).map(|v| tree.value(v)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        errors::testing::ErrorMatcher,
        support::testing::testdata,
    };

    /// The toy YOLO detector's pickled model: its `names` dict (index to
    /// text), its `yaml` config (a dict holding `nc`), an attribute it lacks.
    #[test]
    fn test_reads_a_pickled_models_attributes() {
        let path = testdata!("yolo/toy_v8_det.pt");
        let Some(PickleValue::Dict(names)) =
            read_pytorch_object_attribute(&path, "model", "names").unwrap()
        else {
            panic!("a names dict");
        };
        assert_eq!(names.len(), 10);
        assert_eq!(
            names[3],
            (PickleValue::Int(3), PickleValue::Str("3".to_string()))
        );
        let Some(PickleValue::Dict(yaml)) =
            read_pytorch_object_attribute(&path, "model", "yaml").unwrap()
        else {
            panic!("a yaml dict");
        };
        assert!(yaml.contains(&(PickleValue::Str("nc".to_string()), PickleValue::Int(10))));
        assert_eq!(
            read_pytorch_object_attribute(&path, "model", "no_such_attribute").unwrap(),
            None
        );
    }

    /// No such top-level key, and a file that is not a `torch.save` archive,
    /// are `InvalidResource`.
    #[test]
    fn test_refusals() {
        ErrorMatcher::invalid_resource()
            .message_contains("no `ema_model`")
            .assert_err(&read_pytorch_object_attribute(
                &testdata!("yolo/toy_v8_det.pt"),
                "ema_model",
                "names",
            ));
        ErrorMatcher::invalid_resource()
            .message_contains("not a zip archive")
            .assert_err(&read_pytorch_object_attribute(
                &testdata!("yolo/toy_v8_det.safetensors"),
                "model",
                "names",
            ));
    }
}
