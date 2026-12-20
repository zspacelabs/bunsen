### Back to the source image

A depth map comes back to the source image by the steps a class map takes
([back to the source][mp:class_maps/source]): resized to the model's input,
cut to the image's content, resized to the source's size. No argmax follows;
the values are the depth. The card names the resize, as each model's
reference does it:

| model | filter | samples |
|---|---|---|
| YOLO26's depth estimators | bilinear | corners aligned |
| Depth Anything V2 | bicubic | half-pixel centres |
| Video Depth Anything, and its metric model | bilinear | corners aligned |

**Corner-aligned** sampling puts the map's corner samples on the image's
corner pixels, stretching h − 1 intervals over H − 1; **half-pixel** sampling
puts each sample at the centre of the block it stands for, stretching h over
H. The two place the samples up to half a map cell apart, most at the edges.
A map reproduces its reference only under the reference's choice. Bicubic
interpolation overshoots at a sharp edge: beside a depth step it runs past the
values on either side, so a resized map can hold values a little outside the
head's range, below 0 among them. Bilinear interpolation stays between its
samples.

A map is resized in the kind its model gives, and resizing inverse depth is
not resizing depth. Halfway between a surface at 1 m and one at 10 m, inverse
depth interpolates to (1 + 0.1) / 2 = 0.55, a depth of about 1.8 m, not 5.5 m.

A depth map covers the whole source image, so an image its transform cropped
is refused, as for a class map.
