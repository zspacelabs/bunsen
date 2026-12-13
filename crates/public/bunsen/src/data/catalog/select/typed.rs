//! The typed tests the run shares: how a requested language matches a
//! `languages` tag (RFC 4647).

use serde_json::Value;

/// How a requested language matches a build's languages, best first
/// (RFC 4647). A build may handle a language it doesn't list, less well, so
/// every build matches every language, if only as [`Unlisted`](Self::Unlisted).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum LanguageMatch {
    /// A tag the request filters to (`en` matches `en`, `en-US`).
    Filtered,
    /// A tag matched only once the request is truncated (`en-GB` to `en`).
    Truncated,
    /// None of the build's languages, or a build that lists none.
    Unlisted,
}

/// `request` (a BCP 47 tag, or `"*"` for any language) against a
/// `languages` value, case-insensitively. Any build is a `Filtered` match
/// for `"*"`.
pub fn match_language(
    request: &str,
    languages: &Value,
) -> LanguageMatch {
    let tags: Vec<String> = match languages {
        Value::String(s) => vec![s.to_ascii_lowercase()],
        Value::Array(items) => items
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_ascii_lowercase)
            .collect(),
        _ => Vec::new(),
    };
    let request = request.to_ascii_lowercase();
    if request == "*" {
        return LanguageMatch::Filtered;
    }
    let filters = |range: &str, tag: &str| {
        tag == range || (tag.starts_with(range) && tag.as_bytes().get(range.len()) == Some(&b'-'))
    };
    if tags.iter().any(|t| filters(&request, t)) {
        return LanguageMatch::Filtered;
    }
    let mut range = request.as_str();
    while let Some(cut) = range.rfind('-') {
        range = &range[..cut];
        if let Some(cut) = range.rfind('-')
            && range.len() - cut == 2
        {
            range = &range[..cut];
        }
        if tags.iter().any(|t| t == range) {
            return LanguageMatch::Truncated;
        }
    }
    LanguageMatch::Unlisted
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// A request matches a listed tag it filters to (`Filtered`: `zh` to
    /// `zh-Hans`), one it reaches once truncated (`Truncated`), or none
    /// (`Unlisted`); `*` matches any list.
    #[test]
    fn test_language_matching() {
        let langs = json!(["en", "zh-Hans"]);
        assert_eq!(match_language("en", &langs), LanguageMatch::Filtered);
        assert_eq!(match_language("zh", &langs), LanguageMatch::Filtered);
        assert_eq!(match_language("en-GB", &langs), LanguageMatch::Truncated);
        assert_eq!(match_language("fr", &langs), LanguageMatch::Unlisted);
        assert_eq!(match_language("*", &langs), LanguageMatch::Filtered);
        assert_eq!(
            match_language("de-x-y", &json!(["de"])),
            LanguageMatch::Truncated
        );
    }
}
