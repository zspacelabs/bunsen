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

use uast_core::{
    NodeId,
    PickleNode,
    Tree,
    Uast,
    tree::AttributeValue,
};
use uast_pickle::PickleParser;

use crate::errors::{
    BunsenError,
    BunsenResult,
    sys_at,
};

/// A non-tensor value from a checkpoint's pickle, as plain data.
#[derive(Debug, Clone, PartialEq)]
pub enum PickleValue {
    /// `None`.
    None,
    /// A boolean.
    Bool(bool),
    /// An integer that fits 64 bits.
    Int(i64),
    /// A float.
    Float(f64),
    /// Text.
    Str(String),
    /// A tuple, list or set's items, in order.
    Seq(Vec<PickleValue>),
    /// A dict's entries, in order.
    Dict(Vec<(PickleValue, PickleValue)>),
    /// Anything else (an object, a tensor, a call): its pickle node's kind.
    Other(String),
}

/// The pickle of a `torch.save` archive: its `data.pkl`, read as an object
/// graph. Nothing is imported, called or evaluated.
fn read_archive_pickle(path: &Path) -> BunsenResult<Tree> {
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
    match PickleParser::parse(&bytes).map_err(|e| invalid(format!("{name}: {e}")))? {
        Uast::Tree(tree) => Ok(tree),
        _ => Err(invalid(format!("{name}: not a pickle tree"))),
    }
}

/// A node's kind.
fn kind(
    tree: &Tree,
    id: NodeId,
) -> Option<PickleNode> {
    PickleNode::from_type(tree.node(id).node_type)
}

/// The node a `Ref` points at (a shared object's later use), else the node.
fn resolve(
    tree: &Tree,
    id: NodeId,
) -> NodeId {
    match (kind(tree, id), tree.node(id).attribute("target")) {
        (Some(PickleNode::Ref), Some(AttributeValue::NodeRef(target))) => *target,
        _ => id,
    }
}

/// A dict node's entries, references resolved.
fn entries(
    tree: &Tree,
    dict: NodeId,
) -> Vec<(NodeId, NodeId)> {
    tree.node(dict)
        .children
        .iter()
        .filter(|e| kind(tree, **e) == Some(PickleNode::Entry))
        .filter_map(|e| match tree.node(*e).children.as_slice() {
            [k, v] => Some((resolve(tree, *k), resolve(tree, *v))),
            _ => None,
        })
        .collect()
}

/// The value of a dict node's entry whose key is the text `key`.
fn entry(
    tree: &Tree,
    dict: NodeId,
    key: &str,
) -> Option<NodeId> {
    entries(tree, dict)
        .into_iter()
        .find(|(k, _)| text(tree, *k) == Some(key))
        .map(|(_, v)| v)
}

/// A text node's text.
fn text(
    tree: &Tree,
    id: NodeId,
) -> Option<&str> {
    match kind(tree, id) {
        Some(PickleNode::Str) => tree
            .node(id)
            .attribute("value")
            .and_then(AttributeValue::as_text),
        _ => None,
    }
}

/// An object's attribute dict: the state its `BUILD` sets (a dict, or the
/// first of a `(state, slots)` pair).
fn object_state(
    tree: &Tree,
    object: NodeId,
) -> Option<NodeId> {
    let build = tree
        .node(object)
        .children
        .iter()
        .find(|c| kind(tree, **c) == Some(PickleNode::Build))?;
    let state = resolve(tree, *tree.node(*build).children.first()?);
    match kind(tree, state) {
        Some(PickleNode::Dict) => Some(state),
        Some(PickleNode::Tuple) => tree
            .node(state)
            .children
            .first()
            .map(|s| resolve(tree, *s))
            .filter(|s| kind(tree, *s) == Some(PickleNode::Dict)),
        _ => None,
    }
}

/// A node as plain data.
fn value(
    tree: &Tree,
    id: NodeId,
) -> PickleValue {
    let id = resolve(tree, id);
    let node = tree.node(id);
    let items = |id| node_items(tree, id);
    match kind(tree, id) {
        Some(PickleNode::None) => PickleValue::None,
        Some(PickleNode::Bool) => match node.attribute("value") {
            Some(AttributeValue::Flag(b)) => PickleValue::Bool(*b),
            _ => PickleValue::Other("Bool".to_string()),
        },
        Some(PickleNode::Int) => match node.attribute("value") {
            Some(AttributeValue::Integer(i)) => PickleValue::Int(*i),
            _ => PickleValue::Other("Int".to_string()),
        },
        Some(PickleNode::Float) => match node.attribute("bits") {
            Some(AttributeValue::Integer(bits)) => PickleValue::Float(f64::from_bits(*bits as u64)),
            _ => PickleValue::Other("Float".to_string()),
        },
        Some(PickleNode::Str) => text(tree, id).map_or_else(
            || PickleValue::Other("Str".to_string()),
            |t| PickleValue::Str(t.to_string()),
        ),
        Some(PickleNode::Tuple | PickleNode::List | PickleNode::Set | PickleNode::FrozenSet) => {
            PickleValue::Seq(items(id))
        }
        Some(PickleNode::Dict) => PickleValue::Dict(
            entries(tree, id)
                .into_iter()
                .map(|(k, v)| (value(tree, k), value(tree, v)))
                .collect(),
        ),
        other => PickleValue::Other(format!("{other:?}")),
    }
}

/// A sequence node's items as plain data.
fn node_items(
    tree: &Tree,
    id: NodeId,
) -> Vec<PickleValue> {
    tree.node(id)
        .children
        .iter()
        .map(|c| value(tree, *c))
        .collect()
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
    let body = tree.body().ok_or_else(|| invalid("an empty pickle"))?;
    let root = tree
        .node(body)
        .children
        .first()
        .map(|r| resolve(&tree, *r))
        .filter(|r| kind(&tree, *r) == Some(PickleNode::Dict))
        .ok_or_else(|| invalid("a pickle whose top level is not a dict"))?;
    let object = entry(&tree, root, top_level_key)
        .ok_or_else(|| invalid(&format!("no `{top_level_key}` in the pickle's top level")))?;
    let state = object_state(&tree, object).ok_or_else(|| {
        invalid(&format!(
            "`{top_level_key}` is not an object with attributes"
        ))
    })?;
    Ok(entry(&tree, state, attribute).map(|v| value(&tree, v)))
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
