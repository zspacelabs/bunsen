//! `TransformersConfigJson`: a `transformers` `config.json`, by field.
use serde_json::Value;

use crate::errors::{
    BunsenError,
    BunsenErrorCategory,
    BunsenResult,
    ForeignResultExt,
};

/// A `transformers` `config.json`, or one section of it, read field by
/// field: what a kit maps onto its own config when a build's files carry
/// one.
///
/// Every accessor names the field's dotted path in its error, so a repo
/// whose config a kit cannot read says which field.
#[derive(Clone, Debug)]
pub struct TransformersConfigJson {
    path: String,
    value: Value,
}

impl TransformersConfigJson {
    /// Parses a `config.json`.
    ///
    /// # Errors
    /// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed)
    /// when it is not a JSON object.
    pub fn parse(json: &str) -> BunsenResult<Self> {
        let value: Value = serde_json::from_str(json)
            .or_category(BunsenErrorCategory::Malformed, "a config.json")?;
        if !value.is_object() {
            return Err(BunsenError::malformed(
                "a config.json that is not an object",
            ));
        }
        Ok(Self {
            path: String::new(),
            value,
        })
    }

    /// This file or section as the typed mirror `T`, for the fields a kit
    /// reads as a whole (its own ids, its kind): one parse of the file serves
    /// both. Fields `T` does not name are ignored.
    ///
    /// # Errors
    /// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed)
    /// naming the section, with the parser's error as its cause, when it does
    /// not fit `T`.
    pub fn mirror<T: serde::de::DeserializeOwned>(&self) -> BunsenResult<T> {
        serde_json::from_value(self.value.clone()).or_category_with(
            BunsenErrorCategory::Malformed,
            || {
                let at = if self.path.is_empty() {
                    String::new()
                } else {
                    format!(" `{}`", self.path)
                };
                format!("config.json{at}")
            },
        )
    }

    fn field(
        &self,
        name: &str,
    ) -> String {
        if self.path.is_empty() {
            name.to_string()
        } else {
            format!("{}.{name}", self.path)
        }
    }

    fn get(
        &self,
        name: &str,
    ) -> Option<&Value> {
        self.value.get(name).filter(|v| !v.is_null())
    }

    fn missing(
        &self,
        name: &str,
        what: &str,
    ) -> BunsenError {
        BunsenError::malformed(format!(
            "config.json: `{}` is missing or not {what}",
            self.field(name)
        ))
    }

    /// The object at `name`.
    ///
    /// # Errors
    /// [`Malformed`](crate::errors::BunsenErrorCategory::Malformed)
    /// naming the field when it is missing or not an object.
    pub fn section(
        &self,
        name: &str,
    ) -> BunsenResult<Self> {
        match self.get(name) {
            Some(v) if v.is_object() => Ok(Self {
                path: self.field(name),
                value: v.clone(),
            }),
            _ => Err(self.missing(name, "an object")),
        }
    }

    /// The non-negative integer at `name`.
    ///
    /// # Errors
    /// As [`section`](Self::section), for a missing field or one that is not
    /// a non-negative integer.
    pub fn usize(
        &self,
        name: &str,
    ) -> BunsenResult<usize> {
        self.get(name)
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .ok_or_else(|| self.missing(name, "a non-negative integer"))
    }

    /// The number at `name`.
    ///
    /// # Errors
    /// As [`section`](Self::section), for a missing field or one that is not
    /// a number.
    pub fn f64(
        &self,
        name: &str,
    ) -> BunsenResult<f64> {
        self.get(name)
            .and_then(Value::as_f64)
            .ok_or_else(|| self.missing(name, "a number"))
    }

    /// The string at `name`.
    ///
    /// # Errors
    /// As [`section`](Self::section), for a missing field or one that is not
    /// a string.
    pub fn str(
        &self,
        name: &str,
    ) -> BunsenResult<&str> {
        self.get(name)
            .and_then(Value::as_str)
            .ok_or_else(|| self.missing(name, "a string"))
    }

    /// The boolean at `name`, or `default` when it is absent.
    ///
    /// # Errors
    /// As [`section`](Self::section), for a field that is present and not a
    /// boolean.
    pub fn bool_or(
        &self,
        name: &str,
        default: bool,
    ) -> BunsenResult<bool> {
        match self.get(name) {
            None => Ok(default),
            Some(v) => v.as_bool().ok_or_else(|| self.missing(name, "a boolean")),
        }
    }

    /// The non-negative integer at `name`, or `None` when it is absent or
    /// `null`.
    ///
    /// # Errors
    /// As [`section`](Self::section), for a field that is present and not a
    /// non-negative integer.
    pub fn usize_opt(
        &self,
        name: &str,
    ) -> BunsenResult<Option<usize>> {
        match self.get(name) {
            None => Ok(None),
            Some(_) => self.usize(name).map(Some),
        }
    }

    /// The number at `name`, or `None` when it is absent or `null`.
    ///
    /// # Errors
    /// As [`section`](Self::section), for a field that is present and not a
    /// number.
    pub fn f64_opt(
        &self,
        name: &str,
    ) -> BunsenResult<Option<f64>> {
        match self.get(name) {
            None => Ok(None),
            Some(_) => self.f64(name).map(Some),
        }
    }

    /// The object at `name`, or `None` when it is absent or `null`.
    ///
    /// # Errors
    /// As [`section`](Self::section), for a field that is present and not an
    /// object.
    pub fn section_opt(
        &self,
        name: &str,
    ) -> BunsenResult<Option<Self>> {
        match self.get(name) {
            None => Ok(None),
            Some(_) => self.section(name).map(Some),
        }
    }

    /// The string at `name`, or `None` when it is absent or `null`.
    ///
    /// # Errors
    /// As [`section`](Self::section), for a field that is present and not a
    /// string.
    pub fn str_opt(
        &self,
        name: &str,
    ) -> BunsenResult<Option<&str>> {
        match self.get(name) {
            None => Ok(None),
            Some(_) => self.str(name).map(Some),
        }
    }

    /// The array of strings at `name`, or `None` when it is absent or `null`.
    ///
    /// # Errors
    /// As [`section`](Self::section), for a field that is present and not an
    /// array of strings.
    pub fn strs_opt(
        &self,
        name: &str,
    ) -> BunsenResult<Option<Vec<String>>> {
        match self.get(name) {
            None => Ok(None),
            Some(v) => v
                .as_array()
                .and_then(|a| {
                    a.iter()
                        .map(|v| v.as_str().map(str::to_string))
                        .collect::<Option<Vec<_>>>()
                })
                .map(Some)
                .ok_or_else(|| self.missing(name, "an array of strings")),
        }
    }

    /// The array of non-negative integers at `name`.
    ///
    /// # Errors
    /// As [`section`](Self::section), for a missing field or one that is not
    /// such an array.
    pub fn usizes(
        &self,
        name: &str,
    ) -> BunsenResult<Vec<usize>> {
        self.get(name)
            .and_then(Value::as_array)
            .and_then(|a| {
                a.iter()
                    .map(|v| v.as_u64().map(|v| v as usize))
                    .collect::<Option<Vec<_>>>()
            })
            .ok_or_else(|| self.missing(name, "an array of non-negative integers"))
    }

    /// The array of numbers at `name`.
    ///
    /// # Errors
    /// As [`section`](Self::section), for a missing field or one that is not
    /// such an array.
    pub fn f64s(
        &self,
        name: &str,
    ) -> BunsenResult<Vec<f64>> {
        self.get(name)
            .and_then(Value::as_array)
            .and_then(|a| a.iter().map(Value::as_f64).collect::<Option<Vec<_>>>())
            .ok_or_else(|| self.missing(name, "an array of numbers"))
    }

    /// The array of non-negative integers at `name`, or `None` when it is
    /// absent or `null`.
    ///
    /// # Errors
    /// As [`section`](Self::section), for a field that is present and not
    /// such an array.
    pub fn usizes_opt(
        &self,
        name: &str,
    ) -> BunsenResult<Option<Vec<usize>>> {
        match self.get(name) {
            None => Ok(None),
            Some(_) => self.usizes(name).map(Some),
        }
    }

    /// Requires the string at `name` to be `expected`.
    ///
    /// # Errors
    /// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported), naming
    /// the field and both values, when it is another; as
    /// [`str`](Self::str) when it is not a string.
    pub fn check_str(
        &self,
        name: &str,
        expected: &str,
    ) -> BunsenResult<()> {
        let found = self.str(name)?;
        if found == expected {
            Ok(())
        } else {
            Err(BunsenError::unsupported(format!(
                "config.json: `{}` is {found:?}, and only {expected:?} is supported",
                self.field(name)
            )))
        }
    }

    /// Requires `found`, read from `name`, to be `expected`: a field whose
    /// value the kit's model fixes.
    ///
    /// # Errors
    /// [`Unsupported`](crate::errors::BunsenErrorCategory::Unsupported), naming
    /// the field and both values, when they differ.
    pub fn check_eq<T: PartialEq + core::fmt::Debug>(
        &self,
        name: &str,
        found: T,
        expected: T,
    ) -> BunsenResult<()> {
        if found == expected {
            Ok(())
        } else {
            Err(BunsenError::unsupported(format!(
                "config.json: `{}` is {found:?}, and only {expected:?} is supported",
                self.field(name)
            )))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errors::testing::ErrorMatcher;

    /// A config with a field of each type and a `sub` section.
    fn sample() -> TransformersConfigJson {
        TransformersConfigJson::parse(
            r#"{"model_type": "x", "n": 3, "eps": 1e-6, "flag": true,
                "durations": [0, 1, 2], "factors": [1, 1.5],
                "sub": {"d": 8, "missing": null}}"#,
        )
        .unwrap()
    }

    /// The accessors read each field type, a section's fields included; a
    /// `bool_or` of an absent field is its default.
    #[test]
    fn test_fields() {
        let c = sample();
        assert_eq!(c.usize("n").unwrap(), 3);
        assert_eq!(c.f64("eps").unwrap(), 1e-6);
        assert!(c.bool_or("flag", false).unwrap());
        assert!(c.bool_or("absent", true).unwrap());
        assert_eq!(c.usizes("durations").unwrap(), [0, 1, 2]);
        assert_eq!(c.f64s("factors").unwrap(), [1.0, 1.5]);
        c.check_str("model_type", "x").unwrap();

        let sub = c.section("sub").unwrap();
        assert_eq!(sub.usize("d").unwrap(), 8);
    }

    /// A `null` or mistyped required field is `Malformed` naming its path;
    /// an `expect_*` mismatch is `Unsupported` naming the field and its
    /// value; a file that is not an object is `Malformed`.
    #[test]
    fn test_field_errors() {
        let c = sample();
        let sub = c.section("sub").unwrap();
        ErrorMatcher::malformed()
            .message_contains("`sub.missing`")
            .assert_err(&sub.usize("missing"));
        ErrorMatcher::unsupported()
            .message_contains("`model_type` is \"x\"")
            .assert_err(&c.check_str("model_type", "y"));
        ErrorMatcher::unsupported()
            .message_contains("`sub.d` is 8")
            .assert_err(&sub.check_eq("d", 8, 16));
        ErrorMatcher::malformed()
            .message_contains("`model_type` is missing or not an array of numbers")
            .assert_err(&c.f64s("model_type"));
        ErrorMatcher::malformed().assert_err(&TransformersConfigJson::parse("[1]"));
    }

    /// The optional accessors: `None` for an absent or `null` field, the
    /// value for a present one, an error for one of the wrong type.
    #[test]
    fn test_optional_fields() {
        let c = TransformersConfigJson::parse(
            r#"{"cap": 30.0, "none": null, "name": "linear", "rope": {"factor": 8}}"#,
        )
        .unwrap();
        assert_eq!(c.f64_opt("cap").unwrap(), Some(30.0));
        assert_eq!(c.f64_opt("none").unwrap(), None);
        assert_eq!(c.f64_opt("absent").unwrap(), None);
        assert_eq!(c.str_opt("name").unwrap(), Some("linear"));
        assert_eq!(c.str_opt("none").unwrap(), None);
        assert_eq!(
            c.section_opt("rope")
                .unwrap()
                .unwrap()
                .f64("factor")
                .unwrap(),
            8.0
        );
        assert!(c.section_opt("none").unwrap().is_none());
        ErrorMatcher::malformed()
            .message_contains("`name`")
            .assert_err(&c.f64_opt("name"));
        ErrorMatcher::malformed()
            .message_contains("`cap`")
            .assert_err(&c.section_opt("cap"));
    }
}
