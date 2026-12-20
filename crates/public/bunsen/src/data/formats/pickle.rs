//! Python pickles, read as an object graph, and their values as plain data.

use alloc::{
    format,
    string::{
        String,
        ToString,
    },
    vec::Vec,
};

use uast_core::{
    NodeId,
    PickleNode,
    Tree,
    Uast,
    tree::AttributeValue,
};
use uast_pickle::{
    PickleParser,
    latin1_bytes,
};

use crate::errors::{
    BunsenError,
    BunsenErrorCategory,
    BunsenResult,
    ForeignResultExt,
};

/// A value from a pickle, as plain data.
///
/// Every pickle bunsen reads goes through `uast-pickle`: a `torch.save`
/// archive's `data.pkl` (persistent ids, classes that are not importable),
/// and a pickled `tiktoken` `Encoding`. The parser runs a pickle's opcodes
/// without building a Python object: nothing is imported, called or
/// evaluated, and a class it names is a node of the tree.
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
    /// A `bytes` or `bytearray`'s bytes.
    Bytes(Vec<u8>),
    /// A tuple, list or set's items, in order.
    Seq(Vec<PickleValue>),
    /// A dict's entries, in order.
    Dict(Vec<(PickleValue, PickleValue)>),
    /// Anything else (an object, a tensor, a call): its pickle node's kind.
    Other(String),
}

impl PickleValue {
    /// The value of a dict's entry whose key is the text `key`: `None` when
    /// the dict has no such entry, or the value is not a dict.
    pub fn entry(
        &self,
        key: &str,
    ) -> Option<&PickleValue> {
        match self {
            Self::Dict(entries) => entries
                .iter()
                .find(|(k, _)| matches!(k, Self::Str(k) if k == key))
                .map(|(_, v)| v),
            _ => None,
        }
    }
}

/// A pickle, parsed: the tree of the object graph its opcodes build, which
/// the methods walk.
pub(crate) struct PickleTree {
    tree: Tree,
}

impl PickleTree {
    /// Parses `pickle`.
    ///
    /// # Errors
    /// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed),
    /// with the parser's error as its cause, for bytes that are not a pickle.
    pub(crate) fn parse(pickle: &[u8]) -> BunsenResult<Self> {
        match PickleParser::parse(pickle)
            .or_category(BunsenErrorCategory::Malformed, "not a pickle")?
        {
            Uast::Tree(tree) => Ok(Self { tree }),
            _ => Err(BunsenError::malformed("not a pickle tree")),
        }
    }

    /// The pickle's value, `None` for an empty pickle.
    pub(crate) fn root(&self) -> Option<NodeId> {
        let body = self.tree.body()?;
        self.tree
            .node(body)
            .children
            .first()
            .map(|r| self.resolve(*r))
    }

    /// A node's kind.
    pub(crate) fn kind(
        &self,
        id: NodeId,
    ) -> Option<PickleNode> {
        PickleNode::from_type(self.tree.node(id).node_type)
    }

    /// The node a `Ref` points at (a shared object's later use), else the
    /// node.
    fn resolve(
        &self,
        id: NodeId,
    ) -> NodeId {
        match (self.kind(id), self.tree.node(id).attribute("target")) {
            (Some(PickleNode::Ref), Some(AttributeValue::NodeRef(target))) => *target,
            _ => id,
        }
    }

    /// A dict node's entries, references resolved.
    fn entries(
        &self,
        dict: NodeId,
    ) -> Vec<(NodeId, NodeId)> {
        self.tree
            .node(dict)
            .children
            .iter()
            .filter(|e| self.kind(**e) == Some(PickleNode::Entry))
            .filter_map(|e| match self.tree.node(*e).children.as_slice() {
                [k, v] => Some((self.resolve(*k), self.resolve(*v))),
                _ => None,
            })
            .collect()
    }

    /// The value of a dict node's entry whose key is the text `key`.
    #[cfg(feature = "store")]
    pub(crate) fn entry(
        &self,
        dict: NodeId,
        key: &str,
    ) -> Option<NodeId> {
        self.entries(dict)
            .into_iter()
            .find(|(k, _)| self.text(*k) == Some(key))
            .map(|(_, v)| v)
    }

    /// A text node's text.
    fn text(
        &self,
        id: NodeId,
    ) -> Option<&str> {
        match self.kind(id) {
            Some(PickleNode::Str) => self
                .tree
                .node(id)
                .attribute("value")
                .and_then(AttributeValue::as_text),
            _ => None,
        }
    }

    /// An object's attribute dict: the state its `BUILD` sets (a dict, or
    /// the first of a `(state, slots)` pair). `None` for a node that is not
    /// an object given a dict.
    pub(crate) fn object_state(
        &self,
        object: NodeId,
    ) -> Option<NodeId> {
        let build = self
            .tree
            .node(object)
            .children
            .iter()
            .find(|c| self.kind(**c) == Some(PickleNode::Build))?;
        let state = self.resolve(*self.tree.node(*build).children.first()?);
        match self.kind(state) {
            Some(PickleNode::Dict) => Some(state),
            Some(PickleNode::Tuple) => self
                .tree
                .node(state)
                .children
                .first()
                .map(|s| self.resolve(*s))
                .filter(|s| self.kind(*s) == Some(PickleNode::Dict)),
            _ => None,
        }
    }

    /// A node as plain data.
    pub(crate) fn value(
        &self,
        id: NodeId,
    ) -> PickleValue {
        let id = self.resolve(id);
        let node = self.tree.node(id);
        match self.kind(id) {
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
                Some(AttributeValue::Integer(bits)) => {
                    PickleValue::Float(f64::from_bits(*bits as u64))
                }
                _ => PickleValue::Other("Float".to_string()),
            },
            Some(PickleNode::Str) => self.text(id).map_or_else(
                || PickleValue::Other("Str".to_string()),
                |t| PickleValue::Str(t.to_string()),
            ),
            Some(kind @ (PickleNode::Bytes | PickleNode::ByteArray)) => node
                .attribute("latin1")
                .and_then(AttributeValue::as_text)
                .and_then(latin1_bytes)
                .map_or_else(
                    || PickleValue::Other(format!("{kind:?}")),
                    PickleValue::Bytes,
                ),
            Some(
                PickleNode::Tuple | PickleNode::List | PickleNode::Set | PickleNode::FrozenSet,
            ) => PickleValue::Seq(node.children.iter().map(|c| self.value(*c)).collect()),
            Some(PickleNode::Dict) => PickleValue::Dict(
                self.entries(id)
                    .into_iter()
                    .map(|(k, v)| (self.value(k), self.value(v)))
                    .collect(),
            ),
            other => PickleValue::Other(format!("{other:?}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use uast_pickle::{
        PickleGraph,
        PickleWriter,
        Protocol,
    };

    use super::*;
    use crate::errors::testing::ErrorMatcher;

    /// Writes the tree of `graph`'s `root` as a protocol 4 pickle.
    fn written(
        graph: PickleGraph,
        root: uast_pickle::VertexId,
    ) -> Vec<u8> {
        let tree = graph.into_tree(root, Protocol::DEFAULT).unwrap();
        PickleWriter::write(&tree, None).unwrap()
    }

    /// Plain values read back as the data they were written from: a dict
    /// of text, bytes, ints, a float, a bool, `None` and a list, in order.
    #[test]
    fn test_plain_values() {
        let mut g = PickleGraph::new();
        let entry = |g: &mut PickleGraph, key: &str, value| {
            let key = g.str(key);
            g.holding(PickleNode::Entry, vec![key, value])
        };
        let values = [
            ("text", g.str("é")),
            ("bytes", g.bytes(&[0, 0xFF, b'a'])),
            ("int", g.int(-7)),
            ("float", g.float(0.5)),
            ("bool", g.boolean(true)),
            ("none", g.none()),
        ];
        let mut entries: Vec<_> = values
            .into_iter()
            .map(|(k, v)| entry(&mut g, k, v))
            .collect();
        let items = vec![g.int(1), g.int(2)];
        let list = g.holding(PickleNode::List, items);
        entries.push(entry(&mut g, "list", list));
        let dict = g.holding(PickleNode::Dict, entries);
        let pickle = written(g, dict);

        let tree = PickleTree::parse(&pickle).unwrap();
        let value = tree.value(tree.root().unwrap());
        let field = |k: &str| value.entry(k).unwrap().clone();
        assert_eq!(field("text"), PickleValue::Str("é".to_string()));
        assert_eq!(field("bytes"), PickleValue::Bytes(vec![0, 0xFF, b'a']));
        assert_eq!(field("int"), PickleValue::Int(-7));
        assert_eq!(field("float"), PickleValue::Float(0.5));
        assert_eq!(field("bool"), PickleValue::Bool(true));
        assert_eq!(field("none"), PickleValue::None);
        assert_eq!(
            field("list"),
            PickleValue::Seq(vec![PickleValue::Int(1), PickleValue::Int(2)])
        );
        assert_eq!(value.entry("absent"), None);
        assert_eq!(PickleValue::Int(1).entry("int"), None);
    }

    /// An object's state is the dict its `BUILD` sets; the object itself is
    /// `Other`, and a value that is not an object has no state.
    #[test]
    fn test_object_state() {
        let mut g = PickleGraph::new();
        let class = g.global("some.module", "Thing");
        let args = g.holding(PickleNode::Tuple, Vec::new());
        let object = g.holding(PickleNode::New, vec![class, args]);
        let key = g.str("size");
        let size = g.int(3);
        let entry = g.holding(PickleNode::Entry, vec![key, size]);
        let state = g.holding(PickleNode::Dict, vec![entry]);
        g.fill(object, PickleNode::Build, vec![state]);
        let pickle = written(g, object);

        let tree = PickleTree::parse(&pickle).unwrap();
        let root = tree.root().unwrap();
        assert!(matches!(tree.value(root), PickleValue::Other(_)));
        let state = tree.object_state(root).unwrap();
        assert_eq!(
            tree.value(tree.entry(state, "size").unwrap()),
            PickleValue::Int(3)
        );
        assert_eq!(tree.object_state(state), None);
    }

    /// Bytes that are not a pickle are `Malformed`.
    #[test]
    fn test_refuses_what_is_not_a_pickle() {
        ErrorMatcher::malformed()
            .message_contains("not a pickle")
            .assert_err(&PickleTree::parse(b"junk").map(|_| ()));
    }
}
