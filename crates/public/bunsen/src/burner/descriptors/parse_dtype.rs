use burn::tensor::{
    BoolStore,
    DType,
    quantization::QuantScheme,
};

use crate::errors::{
    BunsenError,
    BunsenErrorCategory,
    BunsenResult,
    ParseError,
};

/// Converts a string to a [`DType`].
///
/// Attempts to parse the format produced by [`Display`](std::fmt::Display).
///
/// A bare `"QFloat"` parses as [`DType::QFloat`] with the default
/// [`QuantScheme`]; a `QFloat(..)` with a scheme does not parse.
///
/// # Errors
/// - [`Constraint`](BunsenErrorCategory::Constraint), with a [`ParseError`]
///   cause, for text that is not a dtype name;
/// - [`Unsupported`](BunsenErrorCategory::Unsupported) for a `QFloat(..)` with
///   a scheme.
///
/// A caller that parses text from outside the program passes the
/// `Constraint` error's blame on
/// ([`blame_passed`](crate::errors::ResultContext::blame_passed)).
pub fn dtype_from_str(dtype: &str) -> BunsenResult<DType> {
    let dtype = dtype.trim();
    let lower = dtype.to_ascii_lowercase();
    if let Some(result) = match lower.as_str() {
        "f64" => Some(DType::F64),
        "f32" => Some(DType::F32),
        "flex32" => Some(DType::Flex32),
        "f16" => Some(DType::F16),
        "bf16" => Some(DType::BF16),
        "i64" => Some(DType::I64),
        "i32" => Some(DType::I32),
        "i16" => Some(DType::I16),
        "i8" => Some(DType::I8),
        "u64" => Some(DType::U64),
        "u32" => Some(DType::U32),
        "u16" => Some(DType::U16),
        "u8" => Some(DType::U8),
        "bool" => Some(DType::Bool(BoolStore::Native)),
        "bool(native)" => Some(DType::Bool(BoolStore::Native)),
        "bool(u8)" => Some(DType::Bool(BoolStore::U8)),
        "bool(u32)" => Some(DType::Bool(BoolStore::U32)),
        "qfloat" => Some(DType::QFloat(QuantScheme::default())),
        _ => None,
    } {
        return Ok(result);
    }

    if let Some(buf) = dtype
        .strip_prefix("QFloat")
        .or_else(|| dtype.strip_prefix("qfloat"))
        && let buf = buf.trim()
        && let Some(buf) = buf.strip_prefix("(")
        && let buf = buf.trim()
        && let Some(_buf) = buf.strip_suffix(")")
    {
        return Err(BunsenError::unsupported(format!(
            "parsing a QFloat QuantScheme is not supported: {dtype:?}",
        )));
    }

    Err(BunsenError::from_cause(
        BunsenErrorCategory::Constraint,
        ParseError::new("dtype").input(dtype),
    ))
}

#[cfg(test)]
mod tests {
    use burn::tensor::{
        BoolStore,
        DType,
        quantization::QuantScheme,
    };

    use super::*;
    use crate::errors::testing::ErrorMatcher;

    /// `dtype_from_str` reads back each dtype's `Debug` form, `Bool` as native
    /// and `QFloat` as the default scheme; it refuses a `QFloat` with a scheme
    /// as `Unsupported`, and an unknown name as `Constraint` with a
    /// `ParseError` cause.
    #[test]
    fn test_dtype_from_str() -> BunsenResult<()> {
        for dtype in [
            DType::F64,
            DType::F32,
            DType::Flex32,
            DType::F16,
            DType::BF16,
            DType::I64,
            DType::I32,
            DType::I16,
            DType::I8,
            DType::U64,
            DType::U32,
            DType::U16,
            DType::U8,
            DType::Bool(BoolStore::Native),
            DType::Bool(BoolStore::U8),
            DType::Bool(BoolStore::U32),
        ] {
            let result = dtype_from_str(&format!("{:?}", dtype))?;
            assert_eq!(result, dtype);
        }

        assert_eq!(dtype_from_str("Bool")?, DType::Bool(BoolStore::Native));
        assert_eq!(
            dtype_from_str("QFloat")?,
            DType::QFloat(QuantScheme::default())
        );

        ErrorMatcher::unsupported()
            .message_eq(&format!(
                "parsing a QFloat QuantScheme is not supported: \"{:?}\"",
                DType::QFloat(QuantScheme::default())
            ))
            .assert_err(&dtype_from_str(
                format!("{:?}", DType::QFloat(QuantScheme::default())).as_str(),
            ));

        ErrorMatcher::constraint()
            .message_eq("cannot parse dtype \"f99\"")
            .has_cause::<ParseError>()
            .assert_err(&dtype_from_str(" f99 "));

        Ok(())
    }
}
