//! The chat rows checked from their checkpoints' headers alone (`header::`):
//! each shard's header read by a range request, nothing fetched past it, and
//! the tensors it describes held to the model the row's `config.json`
//! builds, on the CPU, its parameters never allocated.

use bunsen::kits::language::generation::attention_lm::pretrained::OlmoeConstructConfig;
use validation_support::lm::assert_row_header;

/// `row`'s checkpoint, from its shards' headers, held to its model as the
/// kit's loader would load it ([`assert_row_header`]): every parameter
/// loaded, every shape right; no tensor left unused.
fn check_row_header(row: &str) {
    assert_row_header::<OlmoeConstructConfig>(row, &[]);
}

mod header {
    use super::*;

    header_rows!(check_row_header);
}
