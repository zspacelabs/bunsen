//! A release file's class names.

use alloc::{
    format,
    string::String,
    vec::Vec,
};
use std::path::Path;

use super::ULTRALYTICS_MODEL_KEY;
use crate::{
    data::formats::{
        PickleValue,
        read_pytorch_object_attribute,
    },
    errors::{
        BunsenError,
        BunsenResult,
    },
};

/// The class names a release file's pickled model carries (its `names`, a
/// dict from class index to name), in class order: COCO's for a detector,
/// `WordNet` ids for a classifier. Read from the pickle as data
/// ([`read_pytorch_object_attribute`]); the package that wrote it is not
/// needed.
///
/// # Errors
/// As [`read_pytorch_object_attribute`];
/// [`InvalidResource`](crate::errors::BunsenErrorKind::InvalidResource) for a
/// model without `names`, or names that are not text indexed `0..n`.
pub fn read_ultralytics_class_names(path: &Path) -> BunsenResult<Vec<String>> {
    let invalid = |what: &str| {
        BunsenError::invalid_resource(format!("{}'s class names: {what}", path.display()))
    };
    let Some(PickleValue::Dict(entries)) =
        read_pytorch_object_attribute(path, ULTRALYTICS_MODEL_KEY, "names")?
    else {
        return Err(invalid("the model has no `names` dict"));
    };
    entries
        .into_iter()
        .enumerate()
        .map(|(i, entry)| match entry {
            (PickleValue::Int(k), PickleValue::Str(name)) if k == i as i64 => Ok(name),
            _ => Err(invalid(&format!("entry {i} is not `{i}: <text>`"))),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use alloc::string::ToString;

    use super::*;
    use crate::support::testing::testdata;

    /// The toy release files' names, in class order.
    #[test]
    fn test_reads_the_class_names() {
        for toy in ["toy_v8_det", "toy_v8_cls"] {
            let names =
                read_ultralytics_class_names(&testdata!("yolo").join(format!("{toy}.pt"))).unwrap();
            assert_eq!(
                names,
                (0..10).map(|i| i.to_string()).collect::<Vec<_>>(),
                "{toy}"
            );
        }
    }
}
