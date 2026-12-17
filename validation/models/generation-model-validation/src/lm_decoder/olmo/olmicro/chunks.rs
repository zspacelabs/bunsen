//! bunsen's float32 decodes after a prompt of several of the delta rule's
//! chunks against `transformers`': a prefill whose linear layers carry their
//! state from chunk to chunk, and a decode from where it ends, inside one.

use super::*;

fn check_row(row: &str) {
    crate::lm_decoder::olmo::olmicro::greedy::check_row_against(
        row,
        &transformers_chunks_reference(),
    );
}

olmicro_rows!(check_row);
