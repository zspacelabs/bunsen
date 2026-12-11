//! The chat model families, and each one's own generation flags.

/// A family's own generation flags.
pub trait ChatModelFamilyFlags: clap::Args + std::fmt::Debug {
    /// The presets the flags select, each with the flag that selects it:
    /// they keep only the builds that offer them, and are applied to the
    /// chosen one. None for the checkpoint's default.
    fn presets(&self) -> Vec<(&'static str, &'static str)> {
        Vec::new()
    }

    /// Whether a reply's thinking is hidden from the stream.
    fn hide_thinking(&self) -> bool {
        false
    }
}

/// Thinking: Qwen3's own flags.
#[derive(clap::Args, Debug)]
pub struct ChatThinkFlags {
    /// Let the model think first: its `[thinking]` preset.
    ///
    /// Chooses among the checkpoints that offer `[thinking]` (Qwen3's hybrid
    /// models, whose default it is, and Qwen3.5's, which answer at once by
    /// default), and applies it, under the card's thinking sampling: as
    /// `--on thinking`.
    #[arg(long, conflicts_with = "no_think")]
    think: bool,

    /// Ask the model not to think: its `[no-thinking]` preset.
    ///
    /// Chooses among the checkpoints that offer it, under the card's
    /// non-thinking sampling: as `--off thinking`.
    #[arg(long)]
    no_think: bool,

    /// Show the model's thinking as it streams, not just its answer.
    #[arg(long)]
    show_thinking: bool,
}

impl ChatModelFamilyFlags for ChatThinkFlags {
    /// `[thinking]` or `[no-thinking]`: the `thinking-mode` axis, which also
    /// sets the model card's sampling for the mode.
    fn presets(&self) -> Vec<(&'static str, &'static str)> {
        match (self.think, self.no_think) {
            (true, _) => vec![("thinking", "--think")],
            (_, true) => vec![("no-thinking", "--no-think")],
            _ => Vec::new(),
        }
    }

    fn hide_thinking(&self) -> bool {
        !self.show_thinking
    }
}

/// The flags of a family that does not think (Gemma, Llama, nanochat): none.
#[derive(clap::Args, Debug)]
pub struct ChatPlainFlags {}

impl ChatModelFamilyFlags for ChatPlainFlags {}
