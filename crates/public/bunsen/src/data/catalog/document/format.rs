//! [`FormatEntry`]: a resource format, as the base catalog declares it.

use alloc::{
    string::String,
    vec::Vec,
};

use serde::{
    Deserialize,
    Serialize,
};

/// A resource format a loader reads, as the base catalog declares it under
/// `$formats`: what it is, and the file names it takes.
///
/// Every resource's `$format`, and every contract slot's, is one the base
/// catalog declares. A probe binds a slot to the file of the repo's whose
/// name one of the slot's formats takes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FormatEntry {
    /// The format's name: `safetensors`, `pytorch fp16`.
    #[serde(skip)]
    pub name: String,

    /// What the format is, for a person.
    #[serde(rename = "$description")]
    pub description: String,

    /// The file names it takes, as patterns whose `*` matches any run of
    /// characters (`*.safetensors`, `tokenizer.json`); none for a format no
    /// file name tells (a directory's, say).
    #[serde(rename = "$files", default)]
    pub files: Vec<String>,
}

impl FormatEntry {
    /// Whether `file`, a path in a repo, is named as the format takes: its
    /// last segment matches one of [`files`](Self::files).
    pub fn takes(
        &self,
        file: &str,
    ) -> bool {
        let name = file.rsplit('/').next().unwrap_or(file);
        self.files.iter().any(|pattern| glob_matches(pattern, name))
    }
}

/// Whether `text` matches `pattern`, whose `*` matches any run of characters.
fn glob_matches(
    pattern: &str,
    text: &str,
) -> bool {
    let mut parts = pattern.split('*');
    let first = parts.next().unwrap_or("");
    let Some(mut rest) = text.strip_prefix(first) else {
        return false;
    };
    let parts: Vec<&str> = parts.collect();
    let Some((last, middle)) = parts.split_last() else {
        return rest.is_empty();
    };
    for part in middle {
        match rest.find(part) {
            Some(at) => rest = &rest[at + part.len()..],
            None => return false,
        }
    }
    rest.len() >= last.len() && rest.ends_with(last)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pattern's `*` matches any run, the rest exactly; only a file's last
    /// segment is matched.
    #[test]
    fn test_a_format_takes_its_file_names() {
        let format = FormatEntry {
            name: "safetensors".into(),
            description: "d".into(),
            files: vec!["*.safetensors".into(), "weights".into()],
        };
        assert!(format.takes("model.safetensors"));
        assert!(format.takes("sub/model-00001-of-00002.safetensors"));
        assert!(format.takes("weights"));
        assert!(!format.takes("model.safetensors.index.json"));
        assert!(!format.takes("weights.bin"));
        assert!(glob_matches("a*b*c", "aXbYc"));
        assert!(glob_matches("*", ""));
        assert!(!glob_matches("a*a", "a"));
        assert!(glob_matches("tokenizer.json", "tokenizer.json"));
    }
}
