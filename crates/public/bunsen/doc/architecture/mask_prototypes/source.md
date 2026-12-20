### Back to the source image

A mask comes out in the model input's pixels, where the eval transform drew
the image, letterboxed or stretched. A mask is binary, so it returns to the
source image by the nearest pixel: each source pixel takes the input pixel
under its centre, through the letterbox's offset and scale, and a source pixel
whose input pixel falls outside the input is unset.

The masks of one image may overlap, since each is its own detection's. Drawn
as one map of labels, the better detection's mask covers the worse one's.

A class map comes back by another route: its logits are resized to the source
first, and thresholded or arg-maxed there
([Class Maps][mp:class_maps/source]). A mask is thresholded at the input's
size, then mapped, so its edge keeps the input's pixel grid: a source larger
than the input shows it as steps.
