### Back to the source image

The model's input is the source image after its eval transform: resized, and
letterboxed into a padded input or stretched to fill it. The decoder undoes
that in three steps:

1. resize the logits to the input's size, bilinearly with half-pixel centres;
2. cut them to the **content**, the span of the input the image was drawn
   into, leaving the padding;
3. resize the cut logits to the source's size, the same way;

then takes the argmax at each pixel. The two resizes are kept apart: their
composition is not one resize, and the cut sits between them. A depth map
comes back by the same three steps, with its model's own resize and no argmax
([Depth Outputs][mp:depth_outputs/source]).

A class map covers the whole source image, so an image its transform
cropped is refused: the part cut away has no logits to resize.
