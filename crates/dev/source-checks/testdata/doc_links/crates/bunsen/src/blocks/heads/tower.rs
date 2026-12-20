//! The tower head.

/// A tower head: the home item, defined below its registry path, with a
/// figure in its own lines: ![Passes][fig:passes]
///
/// ## Architecture
///
#[doc = architecture_doc!("dense_heads/summary")]
///
/// [mp:dense_heads/towers]: https://zspacelabs.ai/bunsen/book/modelopedia/d-heads.html#towers
#[doc = embed_doc_image::embed_image!("fig:passes", "doc/architecture/fig/passes.svg")]
pub struct TowerHead;
