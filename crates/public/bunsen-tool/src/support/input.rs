//! A command's text input: an argument, a file, or stdin.

use std::{
    io::Read,
    path::Path,
};

use bunsen::errors::{
    BunsenResult,
    sys_at,
};

/// All of stdin, as text.
///
/// # Errors
/// The read's failure.
pub fn read_stdin() -> BunsenResult<String> {
    let mut text = String::new();
    std::io::stdin()
        .read_to_string(&mut text)
        .map_err(sys_at("read", "stdin"))?;
    Ok(text)
}

/// `arg`, or all of stdin without it.
///
/// # Errors
/// As [`read_stdin`].
pub fn text_or_stdin(arg: Option<&str>) -> BunsenResult<String> {
    match arg {
        Some(text) => Ok(text.to_string()),
        None => read_stdin(),
    }
}

/// The file at `path`, or all of stdin without it, with where it came from
/// (the path, or `stdin`) for a message about it.
///
/// # Errors
/// The read's failure.
pub fn file_or_stdin(path: Option<&Path>) -> BunsenResult<(String, String)> {
    match path {
        Some(path) => Ok((
            std::fs::read_to_string(path).map_err(sys_at("read", path))?,
            path.display().to_string(),
        )),
        None => Ok((read_stdin()?, "stdin".to_string())),
    }
}
