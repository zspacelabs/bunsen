//! The slot keys and file names many kits share.

/// The key a `transformers` `config.json` rides under.
pub const CONFIG: &str = "config";

/// The key a build's checkpoint rides under, unless its kit names another:
/// every kit's `CHECKPOINT` is this.
pub const CHECKPOINT: &str = "checkpoint";

/// The tokenizer file `transformers` writes, by its name: the file's path
/// and its format.
pub const TOKENIZER_JSON: &str = "tokenizer.json";

/// The tokenizer settings file `transformers` writes, by its name: path and
/// format.
pub const TOKENIZER_CONFIG_JSON: &str = "tokenizer_config.json";

/// The generation settings file `transformers` writes, by its name: path
/// and format.
pub const GENERATION_CONFIG_JSON: &str = "generation_config.json";

/// The chat template file `transformers` writes, by its name: path and
/// format.
pub const CHAT_TEMPLATE_JINJA: &str = "chat_template.jinja";
