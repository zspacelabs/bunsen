//! Pyramid fusion: the home item, missing `merges` and `unused`.
//!
//! ## Architecture
//!
#![doc = architecture_doc!("pyramid_fusion/summary")]
//!
#![doc = architecture_doc!("pyramid_fusion/passes")]
//!
//! [mp:pyramid_fusion/merges]: https://zspacelabs.ai/bunsen/book/modelopedia/d-pyramid.html#merges
//! [ref:he2016]: https://arxiv.org/abs/1512.03385
//! [ref:lin2017fpn]: https://arxiv.org/abs/1612.03144
#![doc = embed_doc_image::embed_image!("fig:passes", "doc/architecture/fig/passes.svg")]

/// A fusion: another item, with the summary and a link to the page.
///
/// ## Architecture
///
#[doc = architecture_doc!("pyramid_fusion/summary")]
///
/// See [Pyramid fusion][mp:pyramid_fusion].
///
/// [mp:pyramid_fusion]: https://zspacelabs.ai/bunsen/book/modelopedia/d-pyramid.html
/// [ref:lin2017fpn]: https://arxiv.org/abs/1612.03144
pub struct PyramidFusion;

/// A reassemble: another item, with a section and no link to the page.
#[doc = architecture_doc!("pyramid_fusion/summary")]
#[doc = architecture_doc!("pyramid_fusion/merges")]
///
/// [ref:lin2017fpn]: https://arxiv.org/abs/1612.03144
pub struct PyramidReassemble;

/// An item the registry doesn't list.
#[doc = architecture_doc!("pyramid_fusion/summary")]
///
/// See [Pyramid fusion][mp:pyramid_fusion].
///
/// [mp:pyramid_fusion]: https://zspacelabs.ai/bunsen/book/modelopedia/d-pyramid.html
/// [ref:lin2017fpn]: https://arxiv.org/abs/1612.03144
pub struct Unlisted;

/// An include of a fragment that isn't there.
#[doc = architecture_doc!("pyramid_fusion/gone")]
pub fn missing() {}
