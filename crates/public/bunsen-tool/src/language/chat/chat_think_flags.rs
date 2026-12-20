//! [`ChatThinkFlags`]: the thinking families' own generation flags.

/// Thinking: the flags of the families that think (Qwen3, Qwen3.5), on any
/// family's command; a model that offers no thinking preset is not chosen
/// under `--think` or `--no-think`.
#[derive(clap::Args, Debug)]
#[command(next_help_heading = "Thinking (Qwen3, Qwen3.5)")]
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

impl ChatThinkFlags {
    /// The presets the flags select, each with the flag that selects it:
    /// `[thinking]` or `[no-thinking]`, the `thinking-mode` axis, which also
    /// sets the model card's sampling for the mode. They keep only the builds
    /// that offer them, and are applied to the chosen one; none for the
    /// checkpoint's default.
    pub fn presets(&self) -> Vec<(&'static str, &'static str)> {
        match (self.think, self.no_think) {
            (true, _) => vec![("thinking", "--think")],
            (_, true) => vec![("no-thinking", "--no-think")],
            _ => Vec::new(),
        }
    }

    /// Whether a reply's thinking is hidden from the stream: unless
    /// `--show-thinking`.
    pub fn hide_thinking(&self) -> bool {
        !self.show_thinking
    }
}
