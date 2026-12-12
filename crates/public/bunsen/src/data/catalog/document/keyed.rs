//! The keyed form's reader and writer, through an order-keeping tree.

use alloc::{
    collections::{
        BTreeMap,
        BTreeSet,
    },
    fmt,
};

use serde::{
    Deserialize,
    Deserializer,
    Serialize,
    Serializer,
    de::{
        self,
        DeserializeOwned,
        MapAccess,
        SeqAccess,
        Visitor,
    },
    ser::{
        SerializeMap,
        SerializeSeq,
    },
};
use serde_json::Value;

use crate::{
    data::catalog::{
        document::{
            AliasEntry,
            AxisEntry,
            AxisUse,
            BuildEntry,
            BunsenCatalog,
            CatalogEntry,
            ContractEntry,
            EntryKind,
            FacetEntry,
            FormatEntry,
            GroupEntry,
            PresetEntry,
            PresetSetEntry,
            ReleaseEntry,
            ResourceEntry,
            TagEntry,
            TemplateClassEntry,
            TypeEntry,
            support::{
                empty_object,
                is_empty_object,
            },
        },
        error::{
            CatalogErrorExt,
            CatalogRule,
            catalog_error,
        },
        name::CatalogRef,
    },
    errors::{
        BunsenError,
        BunsenResult,
    },
};

/// A YAML or JSON document as a tree whose maps keep their order and hold
/// each key once: the form a catalog is read and written through.
///
/// A catalog editor reads a document as a tree, changes it, and writes it
/// back with every map's order kept, as written;
/// [`BunsenCatalog::from_node`] reads the catalog the tree writes, and
/// [`BunsenCatalog::to_node`] writes one back. A repeated key is refused
/// when the tree is read.
#[derive(Clone, Debug, PartialEq)]
pub enum OrderedNode {
    /// A map, in the order written; its keys are strings, each once.
    Map(Vec<(String, OrderedNode)>),
    /// A list.
    Seq(Vec<OrderedNode>),
    /// A scalar: null, a bool, a number or a string.
    Scalar(Value),
}

impl OrderedNode {
    /// Reads a YAML document.
    ///
    /// # Errors
    /// [`CatalogRule::Parse`] when it isn't YAML, or repeats a key.
    pub fn from_yaml(yaml: &str) -> BunsenResult<Self> {
        serde_saphyr::from_str(yaml).map_err(|e| parse_error("", e))
    }

    /// Reads a JSON document.
    ///
    /// # Errors
    /// [`CatalogRule::Parse`] when it isn't JSON, or repeats a key.
    pub fn from_json(json: &str) -> BunsenResult<Self> {
        serde_json::from_str(json).map_err(|e| parse_error("", e))
    }

    /// Writes the tree as YAML, in its order.
    ///
    /// # Errors
    /// [`CatalogRule::Parse`] when it doesn't serialize.
    pub fn to_yaml(&self) -> BunsenResult<String> {
        serde_saphyr::to_string(self).map_err(|e| parse_error("", e))
    }

    /// Writes the tree as pretty JSON, in its order.
    ///
    /// # Errors
    /// [`CatalogRule::Parse`] when it doesn't serialize.
    pub fn to_json(&self) -> BunsenResult<String> {
        serde_json::to_string_pretty(self).map_err(|e| parse_error("", e))
    }

    /// `value` as a tree, its maps in serialization order.
    ///
    /// # Errors
    /// [`CatalogRule::Parse`] when it doesn't serialize.
    pub fn from_serialize<T: Serialize>(value: &T) -> BunsenResult<Self> {
        let text = serde_json::to_string(value).map_err(|e| parse_error("", e))?;
        Self::from_json(&text)
    }

    /// The value under `key`, in a map.
    pub fn get(
        &self,
        key: &str,
    ) -> Option<&OrderedNode> {
        match self {
            Self::Map(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// The value under `key`, in a map, to edit.
    pub fn get_mut(
        &mut self,
        key: &str,
    ) -> Option<&mut OrderedNode> {
        match self {
            Self::Map(entries) => entries.iter_mut().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// The node at `path`, key by key from this one.
    pub fn at(
        &self,
        path: &[String],
    ) -> Option<&OrderedNode> {
        path.iter()
            .try_fold(self, |node, segment| node.get(segment))
    }

    /// The node at `path`, key by key from this one, to edit.
    pub fn at_mut(
        &mut self,
        path: &[String],
    ) -> Option<&mut OrderedNode> {
        path.iter()
            .try_fold(self, |node, segment| node.get_mut(segment))
    }

    /// Sets `key` in a map: in place when it is there, else at the end. A
    /// node that isn't a map is left as it is.
    pub fn set(
        &mut self,
        key: &str,
        value: OrderedNode,
    ) {
        if let Self::Map(entries) = self {
            match entries.iter_mut().find(|(k, _)| k == key) {
                Some((_, slot)) => *slot = value,
                None => entries.push((key.to_string(), value)),
            }
        }
    }

    /// Removes `key` from a map, and returns its value.
    pub fn take(
        &mut self,
        key: &str,
    ) -> Option<OrderedNode> {
        let Self::Map(entries) = self else {
            return None;
        };
        let at = entries.iter().position(|(k, _)| k == key)?;
        Some(entries.remove(at).1)
    }

    /// The map under `key`, set to an empty one when there is none.
    ///
    /// # Panics
    /// When this node isn't a map, so `key` can't be set.
    pub fn get_or_insert_map(
        &mut self,
        key: &str,
    ) -> &mut OrderedNode {
        if self.get(key).is_none() {
            self.set(key, Self::Map(Vec::new()));
        }
        self.get_mut(key).expect("a map holds the key just set")
    }

    /// The entry's `$kind`, when this is an entry.
    pub fn kind(&self) -> Option<&str> {
        match self.get("$kind") {
            Some(Self::Scalar(Value::String(kind))) => Some(kind),
            _ => None,
        }
    }

    /// The children of an entry or a document: its bare keys whose values
    /// are entries, in order.
    pub fn children(&self) -> impl Iterator<Item = (&String, &OrderedNode)> {
        let entries: &[(String, OrderedNode)] = match self {
            Self::Map(entries) => entries,
            _ => &[],
        };
        entries
            .iter()
            .filter(|(k, v)| !k.starts_with('$') && v.is_entry())
            .map(|(k, v)| (k, v))
    }

    /// The string under `key`.
    ///
    /// # Errors
    /// [`CatalogRule::Structure`] when there is none, or it isn't a string.
    pub fn string_field(
        &self,
        key: &str,
    ) -> BunsenResult<&str> {
        match self.get(key) {
            Some(Self::Scalar(Value::String(s))) => Ok(s),
            _ => Err(catalog_error(
                CatalogRule::Structure,
                format!("`{key}` is a string"),
            )),
        }
    }

    /// The string under `key`, when there is one.
    ///
    /// # Errors
    /// [`CatalogRule::Structure`] when it isn't a string.
    pub fn string_opt(
        &self,
        key: &str,
    ) -> BunsenResult<Option<String>> {
        match self.get(key) {
            None => Ok(None),
            Some(Self::Scalar(Value::String(s))) => Ok(Some(s.clone())),
            Some(_) => Err(catalog_error(
                CatalogRule::Structure,
                format!("`{key}` is a string"),
            )),
        }
    }

    /// The whole number under `key`, when there is one.
    ///
    /// # Errors
    /// [`CatalogRule::Structure`] when it isn't a whole number.
    pub fn u64_opt(
        &self,
        key: &str,
    ) -> BunsenResult<Option<u64>> {
        let not = || catalog_error(CatalogRule::Structure, format!("`{key}` is a whole number"));
        match self.get(key) {
            None => Ok(None),
            Some(Self::Scalar(v)) => v.as_u64().map(Some).ok_or_else(not),
            Some(_) => Err(not()),
        }
    }

    /// Whether this is an entry: a map with a `$kind` key.
    pub fn is_entry(&self) -> bool {
        matches!(self, Self::Map(entries) if entries.iter().any(|(k, _)| k == "$kind"))
    }

    /// The tree as a JSON value; a map's order is lost.
    pub fn into_value(self) -> Value {
        match self {
            Self::Map(entries) => Value::Object(
                entries
                    .into_iter()
                    .map(|(k, v)| (k, v.into_value()))
                    .collect(),
            ),
            Self::Seq(items) => Value::Array(items.into_iter().map(Self::into_value).collect()),
            Self::Scalar(value) => value,
        }
    }

    /// `value` as a tree, for the catalog's own types, which always
    /// serialize.
    fn of<T: Serialize>(value: &T) -> Self {
        Self::from_serialize(value).expect("the catalog's types serialize")
    }
}

impl<'de> Deserialize<'de> for OrderedNode {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(OrderedNodeVisitor)
    }
}

struct OrderedNodeVisitor;

impl<'de> Visitor<'de> for OrderedNodeVisitor {
    type Value = OrderedNode;

    fn expecting(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        f.write_str("a YAML or JSON value")
    }

    fn visit_bool<E>(
        self,
        v: bool,
    ) -> Result<OrderedNode, E> {
        Ok(OrderedNode::Scalar(Value::Bool(v)))
    }

    fn visit_i64<E>(
        self,
        v: i64,
    ) -> Result<OrderedNode, E> {
        Ok(OrderedNode::Scalar(Value::from(v)))
    }

    fn visit_u64<E>(
        self,
        v: u64,
    ) -> Result<OrderedNode, E> {
        Ok(OrderedNode::Scalar(Value::from(v)))
    }

    fn visit_f64<E: de::Error>(
        self,
        v: f64,
    ) -> Result<OrderedNode, E> {
        serde_json::Number::from_f64(v)
            .map(|n| OrderedNode::Scalar(Value::Number(n)))
            .ok_or_else(|| E::custom(format!("{v} is not a finite number")))
    }

    fn visit_str<E>(
        self,
        v: &str,
    ) -> Result<OrderedNode, E> {
        Ok(OrderedNode::Scalar(Value::String(v.to_string())))
    }

    fn visit_string<E>(
        self,
        v: String,
    ) -> Result<OrderedNode, E> {
        Ok(OrderedNode::Scalar(Value::String(v)))
    }

    fn visit_unit<E>(self) -> Result<OrderedNode, E> {
        Ok(OrderedNode::Scalar(Value::Null))
    }

    fn visit_none<E>(self) -> Result<OrderedNode, E> {
        Ok(OrderedNode::Scalar(Value::Null))
    }

    fn visit_some<D: Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<OrderedNode, D::Error> {
        OrderedNode::deserialize(deserializer)
    }

    fn visit_seq<A: SeqAccess<'de>>(
        self,
        mut seq: A,
    ) -> Result<OrderedNode, A::Error> {
        let mut items = Vec::new();
        while let Some(item) = seq.next_element()? {
            items.push(item);
        }
        Ok(OrderedNode::Seq(items))
    }

    fn visit_map<A: MapAccess<'de>>(
        self,
        mut map: A,
    ) -> Result<OrderedNode, A::Error> {
        let mut entries = Vec::new();
        let mut seen = BTreeSet::new();
        while let Some(key) = map.next_key::<String>()? {
            if !seen.insert(key.clone()) {
                return Err(de::Error::custom(format!("the key `{key}` is repeated")));
            }
            entries.push((key, map.next_value()?));
        }
        Ok(OrderedNode::Map(entries))
    }
}

impl Serialize for OrderedNode {
    fn serialize<S: Serializer>(
        &self,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        match self {
            Self::Map(entries) => {
                let mut map = serializer.serialize_map(Some(entries.len()))?;
                for (k, v) in entries {
                    map.serialize_entry(k, v)?;
                }
                map.end()
            }
            Self::Seq(items) => {
                let mut seq = serializer.serialize_seq(Some(items.len()))?;
                for item in items {
                    seq.serialize_element(item)?;
                }
                seq.end()
            }
            Self::Scalar(value) => value.serialize(serializer),
        }
    }
}

impl Serialize for BunsenCatalog {
    fn serialize<S: Serializer>(
        &self,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        self.write_keyed().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for BunsenCatalog {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        BunsenCatalog::read_keyed(OrderedNode::deserialize(deserializer)?)
            .map_err(de::Error::custom)
    }
}

impl Serialize for CatalogEntry {
    fn serialize<S: Serializer>(
        &self,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        write_entry(self).serialize(serializer)
    }
}

fn parse_error(
    path: &str,
    message: impl fmt::Display,
) -> BunsenError {
    let error = catalog_error(CatalogRule::Parse, message.to_string());
    if path.is_empty() {
        error
    } else {
        error.at(path)
    }
}

fn child_path(
    path: &str,
    key: &str,
) -> String {
    if path.is_empty() {
        key.to_string()
    } else {
        format!("{path}/{key}")
    }
}

fn expect_map(
    node: OrderedNode,
    path: &str,
    what: &str,
) -> BunsenResult<Vec<(String, OrderedNode)>> {
    match node {
        OrderedNode::Map(entries) => Ok(entries),
        _ => Err(parse_error(path, format!("{what} is not a map"))),
    }
}

fn typed<T: DeserializeOwned>(
    fields: serde_json::Map<String, Value>,
    path: &str,
    what: &str,
) -> BunsenResult<T> {
    serde_json::from_value(Value::Object(fields))
        .map_err(|e| parse_error(path, format!("{what}: {e}")))
}

impl BunsenCatalog {
    /// Reads a catalog document from its tree.
    pub(super) fn read_keyed(node: OrderedNode) -> BunsenResult<Self> {
        let mut catalog = Self::default();
        for (key, value) in expect_map(node, "", "the catalog")? {
            match key.as_str() {
                "$description" => match value {
                    OrderedNode::Scalar(Value::String(text)) => catalog.description = Some(text),
                    _ => return Err(parse_error("", "`$description` is not a string")),
                },
                "$contracts" => {
                    let mut contracts = Vec::new();
                    for (name, node) in expect_map(value, "$contracts", "`$contracts`")? {
                        let path = child_path("$contracts", &name);
                        contracts.push(read_entry(name, node, &path)?);
                    }
                    catalog.contracts = Some(contracts);
                }
                "$formats" => {
                    let mut formats = Vec::new();
                    for (name, node) in expect_map(value, "$formats", "`$formats`")? {
                        let path = child_path("$formats", &name);
                        let mut format: FormatEntry = serde_json::from_value(node.into_value())
                            .map_err(|e| parse_error(&path, format!("a format: {e}")))?;
                        format.name = name;
                        formats.push(format);
                    }
                    catalog.formats = Some(formats);
                }
                _ if key.starts_with('$') => {
                    return Err(parse_error(
                        "",
                        format!(
                            "the catalog has no `{key}`: its `$` words are `$description`, \
                         `$contracts` and `$formats`"
                        ),
                    ));
                }
                _ => {
                    let path = key.clone();
                    catalog.entries.push(read_entry(key, value, &path)?);
                }
            }
        }
        Ok(catalog)
    }
}

fn entry_kind(
    text: &str,
    path: &str,
) -> BunsenResult<EntryKind> {
    EntryKind::from_name(text).ok_or_else(|| parse_error(path, format!("`{text}` is not a kind")))
}

fn read_entry(
    name: String,
    node: OrderedNode,
    path: &str,
) -> BunsenResult<CatalogEntry> {
    let entries = expect_map(node, path, "an entry")?;
    let kind = match entries.iter().find(|(k, _)| k == "$kind") {
        Some((_, OrderedNode::Scalar(Value::String(kind)))) => entry_kind(kind, path)?,
        Some(_) => return Err(parse_error(path, "`$kind` is not a string")),
        None => return Err(parse_error(path, "an entry has no `$kind`")),
    };
    let has_presets = matches!(kind, EntryKind::Build | EntryKind::TemplateClass);
    let mut fields = serde_json::Map::new();
    let mut presets = PresetSetEntry::default();
    let mut tags = BTreeMap::new();
    let mut children = Vec::new();
    for (key, value) in entries {
        if key == "$kind" {
            continue;
        }
        if key == "$presets" && has_presets {
            presets = PresetSetEntry::read_keyed(value, path)?;
        } else if key.starts_with('$') {
            fields.insert(key, value.into_value());
        } else {
            let child = match kind {
                EntryKind::Namespace | EntryKind::Contract => true,
                EntryKind::Build => value.is_entry(),
                EntryKind::TemplateClass => false,
                _ => {
                    return Err(parse_error(
                        path,
                        format!(
                            "{} has no bare keys: `{key}` is neither a `$` word nor allowed",
                            crate::data::catalog::stack::with_article(kind.as_str())
                        ),
                    ));
                }
            };
            if child {
                let child_path = child_path(path, &key);
                children.push(read_entry(key, value, &child_path)?);
            } else {
                let tag = CatalogRef::parse(&key).map_err(|e| {
                    parse_error(path, format!("the tag `{key}`: {}", e.problem_message()))
                })?;
                tags.insert(tag, value.into_value());
            }
        }
    }
    let what = kind.as_str();
    Ok(match kind {
        EntryKind::Namespace => CatalogEntry::Namespace(GroupEntry {
            name,
            children,
            ..typed(fields, path, what)?
        }),
        EntryKind::Contract => CatalogEntry::Contract(ContractEntry {
            name,
            children,
            ..typed(fields, path, what)?
        }),
        EntryKind::Release => CatalogEntry::Release(ReleaseEntry {
            name,
            ..typed(fields, path, what)?
        }),
        EntryKind::Build => CatalogEntry::Build(BuildEntry {
            name,
            tags,
            presets,
            children,
            ..typed(fields, path, what)?
        }),
        EntryKind::TemplateClass => CatalogEntry::TemplateClass(TemplateClassEntry {
            name,
            tags,
            presets,
            ..typed(fields, path, what)?
        }),
        EntryKind::Tag => CatalogEntry::Tag(TagEntry {
            name,
            ..typed(fields, path, what)?
        }),
        EntryKind::Axis => CatalogEntry::Axis(AxisEntry {
            name,
            ..typed(fields, path, what)?
        }),
        EntryKind::Facet => CatalogEntry::Facet(FacetEntry {
            name,
            ..typed(fields, path, what)?
        }),
        EntryKind::Resource => CatalogEntry::Resource(ResourceEntry {
            name,
            ..typed(fields, path, what)?
        }),
        EntryKind::Alias => CatalogEntry::Alias(AliasEntry {
            name,
            ..typed(fields, path, what)?
        }),
        EntryKind::Type => CatalogEntry::Type(TypeEntry {
            name,
            ..typed(fields, path, what)?
        }),
    })
}

/// An axis use's fields, under its key in `$axes`.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct AxisUseFields {
    #[serde(rename = "$offers")]
    offers: Vec<String>,
    #[serde(rename = "$default")]
    default: String,
}

impl PresetSetEntry {
    /// Reads a `$presets` set from its tree: its `$common`, `$axes` and
    /// `$default`, and each other key as a preset. `path` is the document path
    /// of the set, used in errors.
    fn read_keyed(
        node: OrderedNode,
        path: &str,
    ) -> BunsenResult<Self> {
        let mut set = Self::default();
        for (key, value) in expect_map(node, path, "`$presets`")? {
            match key.as_str() {
                "$common" => {
                    set.common = value.into_value();
                    if set.common.is_null() {
                        set.common = empty_object();
                    }
                }
                "$default" => {
                    set.default = serde_json::from_value(value.into_value())
                        .map_err(|e| parse_error(path, format!("`$presets.$default`: {e}")))?;
                }
                "$axes" => {
                    for (axis, value) in expect_map(value, path, "`$presets.$axes`")? {
                        let what = format!("the use of `{axis}`");
                        let OrderedNode::Map(entries) = value else {
                            return Err(parse_error(path, format!("{what} is not a map")));
                        };
                        let fields: AxisUseFields = typed(
                            entries
                                .into_iter()
                                .map(|(k, v)| (k, v.into_value()))
                                .collect(),
                            path,
                            &what,
                        )?;
                        let axis = CatalogRef::parse(&axis).map_err(|e| {
                            parse_error(path, format!("{what}: {}", e.problem_message()))
                        })?;
                        set.axes.push(AxisUse {
                            axis,
                            offers: fields.offers,
                            default: fields.default,
                        });
                    }
                }
                _ if key.starts_with('$') => {
                    return Err(parse_error(
                        path,
                        format!(
                            "`$presets` has no `{key}`: its `$` words are `$common`, `$axes` and \
                         `$default`, and its other keys are presets"
                        ),
                    ));
                }
                _ => {
                    let what = format!("the preset `{key}`");
                    let OrderedNode::Map(entries) = value else {
                        return Err(parse_error(path, format!("{what} is not a map")));
                    };
                    let preset: PresetEntry = typed(
                        entries
                            .into_iter()
                            .map(|(k, v)| (k, v.into_value()))
                            .collect(),
                        path,
                        &what,
                    )?;
                    set.presets.push(PresetEntry {
                        name: key,
                        ..preset
                    });
                }
            }
        }
        Ok(set)
    }
}

impl BunsenCatalog {
    /// Writes a catalog document as its tree.
    pub(super) fn write_keyed(&self) -> OrderedNode {
        let mut entries = Vec::new();
        if let Some(description) = &self.description {
            entries.push((
                "$description".to_string(),
                OrderedNode::Scalar(Value::String(description.clone())),
            ));
        }
        if let Some(contracts) = &self.contracts {
            let written = contracts
                .iter()
                .map(|c| (c.name().to_string(), write_entry(c)))
                .collect();
            entries.push(("$contracts".to_string(), OrderedNode::Map(written)));
        }
        if let Some(formats) = &self.formats {
            let written = formats
                .iter()
                .map(|f| (f.name.clone(), OrderedNode::of(f)))
                .collect();
            entries.push(("$formats".to_string(), OrderedNode::Map(written)));
        }
        for entry in &self.entries {
            entries.push((entry.name().to_string(), write_entry(entry)));
        }
        OrderedNode::Map(entries)
    }
}

/// An entry's keyed form, without its name: `$kind`, its fields in their
/// declared order, its tags, `$presets`, then its children.
pub(super) fn write_entry(entry: &CatalogEntry) -> OrderedNode {
    let (fields, presets, tags, children) = match entry {
        CatalogEntry::Namespace(e) => (OrderedNode::of(e), None, None, e.children.as_slice()),
        CatalogEntry::Contract(e) => (OrderedNode::of(e), None, None, e.children.as_slice()),
        CatalogEntry::Release(e) => (OrderedNode::of(e), None, None, &[][..]),
        CatalogEntry::Build(e) => (
            OrderedNode::of(e),
            Some(&e.presets),
            Some(&e.tags),
            e.children.as_slice(),
        ),
        CatalogEntry::TemplateClass(e) => {
            (OrderedNode::of(e), Some(&e.presets), Some(&e.tags), &[][..])
        }
        CatalogEntry::Tag(e) => (OrderedNode::of(e), None, None, &[][..]),
        CatalogEntry::Axis(e) => (OrderedNode::of(e), None, None, &[][..]),
        CatalogEntry::Facet(e) => (OrderedNode::of(e), None, None, &[][..]),
        CatalogEntry::Resource(e) => (OrderedNode::of(e), None, None, &[][..]),
        CatalogEntry::Alias(e) => (OrderedNode::of(e), None, None, &[][..]),
        CatalogEntry::Type(e) => (OrderedNode::of(e), None, None, &[][..]),
    };
    let mut out = vec![(
        "$kind".to_string(),
        OrderedNode::Scalar(Value::String(entry.kind().as_str().to_string())),
    )];
    if let OrderedNode::Map(fields) = fields {
        out.extend(fields);
    }
    for (tag, value) in tags.into_iter().flatten() {
        out.push((tag.to_string(), OrderedNode::of(value)));
    }
    if let Some(presets) = presets
        && !presets.is_empty()
    {
        out.push(("$presets".to_string(), presets.write_keyed()));
    }
    for child in children {
        out.push((child.name().to_string(), write_entry(child)));
    }
    OrderedNode::Map(out)
}

impl PresetSetEntry {
    /// Writes this `$presets` set as its tree: its `$common`, `$axes` and
    /// `$default` when set, then each preset under its name, in order.
    fn write_keyed(&self) -> OrderedNode {
        let mut out = Vec::new();
        if !is_empty_object(&self.common) {
            out.push(("$common".to_string(), OrderedNode::of(&self.common)));
        }
        if !self.axes.is_empty() {
            let axes = self
                .axes
                .iter()
                .map(|using| {
                    let fields = AxisUseFields {
                        offers: using.offers.clone(),
                        default: using.default.clone(),
                    };
                    (using.axis.to_string(), OrderedNode::of(&fields))
                })
                .collect();
            out.push(("$axes".to_string(), OrderedNode::Map(axes)));
        }
        if !self.default.is_empty() {
            out.push(("$default".to_string(), OrderedNode::of(&self.default)));
        }
        for preset in &self.presets {
            out.push((preset.name.clone(), OrderedNode::of(preset)));
        }
        OrderedNode::Map(out)
    }
}
