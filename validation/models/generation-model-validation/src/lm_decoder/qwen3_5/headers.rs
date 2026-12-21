//! The mixtures of experts too large for this machine's memory, checked
//! from their checkpoints' headers alone (`header::`): each shard's header
//! read by a range request, nothing fetched past it, and the tensors it
//! describes held to the model the row's `config.json` builds, on the CPU,
//! its parameters never allocated.

use bunsen::kits::language::generation::hybrid_lm::pretrained::Qwen3_5ConstructConfig;
use validation_support::{
    lm::assert_row_header,
    row_tests,
};

/// `row`'s checkpoint, from its shards' headers, held to its model as the
/// kit's loader would load it ([`assert_row_header`]): every parameter
/// loaded, every shape right; unused, the vision tower's tensors and the
/// multi-token prediction head's alone (the text model has neither).
fn check_row_header(row: &str) {
    assert_row_header::<Qwen3_5ConstructConfig>(row, &["model.visual.", "mtp."]);
}

mod header {
    use super::*;

    row_tests!(check_row_header;
        qwen3_5_122b_a10b => "qwen3.5-122b-a10b",
        qwen3_5_397b_a17b => "qwen3.5-397b-a17b",
    );
}
