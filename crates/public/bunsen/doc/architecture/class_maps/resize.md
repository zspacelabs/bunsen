### Resize, then argmax

At stride 8 each logit stands for an 8 × 8 block of input pixels. Taking the
argmax there, then enlarging the labels, puts every edge on the blocks' grid:
a staircase. Resizing the logits first, then taking the argmax at each pixel,
puts the edges where the interpolated logits cross. The two orders differ,
since an argmax does not commute with a resize.

Bilinear interpolation is linear, so the resize of zᵢ − zⱼ is the difference
of the resizes. The edge between classes i and j is where that difference
crosses 0: a line through the interpolated map, between the sample points,
not on the block grid. A model of one class is a sigmoid, not a softmax, and
its map marks the pixels whose resized logit is above 0.

![Resize, then argmax][fig:class_resize]

**Resize, then argmax.** Along one row of a stride-8 map, three classes'
logits at the cells' centres (the dots) and resized bilinearly to every input
pixel (the lines). Taking the argmax at the cells and enlarging by 8 puts the
edges on the cells' borders; resizing first puts them where the lines cross,
a few pixels away.

The resized logits are large: every class at the source's size. A decoder can
resize a few classes at a time and carry, at each pixel, the best class so far
and its logit, with the same map as a result.
