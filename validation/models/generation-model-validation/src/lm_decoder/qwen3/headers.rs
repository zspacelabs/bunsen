//! The mixtures of experts too large for this machine's memory, checked
//! from their checkpoints' headers alone (`header::`): each shard's header
//! read by a range request, nothing fetched past it, and the tensors it
//! describes held to the model the row's `config.json` builds, on the CPU,
//! its parameters never allocated.

use bunsen::kits::language::generation::attention_lm::pretrained::Qwen3ConstructConfig;
use validation_support::{
    lm::assert_row_header,
    row_tests,
};

/// `row`'s checkpoint, from its shards' headers, held to its model as the
/// kit's loader would load it ([`assert_row_header`]): every parameter
/// loaded, every shape right; no tensor left unused.
fn check_row_header(row: &str) {
    assert_row_header::<Qwen3ConstructConfig>(row, &[]);
}

mod header {
    use super::*;

    row_tests!(check_row_header;
        qwen3_235b_a22b => "qwen3-235b-a22b",
        qwen3_coder_480b_a35b_instruct => "qwen3-coder-480b-a35b-instruct",
    );
}
