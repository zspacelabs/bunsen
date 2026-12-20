### Backbones and taps

A backbone is a classifier without its pool and head. It turns the image into a
list of feature maps, each with its channels and its total stride, the input's
size over the map's, at strides that never decrease:

- the maps of a **conv net** are its stem's output (before any stem pool) and
  each stage's output. YOLO's conv net has a stride-2 stem and four stages that
  each halve the grid: maps at strides 2, 4, 8, 16 and 32;
- the maps of a **vision encoder** are its transformer layers' outputs, one per
  layer, each layer's patch tokens laid out on the patch grid: all at the patch
  stride `p`, all at the model's width. The prefix tokens (class,
  distillation, registers) are left out, and each map may be taken through the
  encoder's final norm.

The **taps** pick the maps the rest of the model reads, by index, strictly
increasing, so the levels come finest first. A YOLO model taps its conv net's
last three stages, at strides 8, 16 and 32. [DPT][ref:ranftl2021dpt] taps four
transformer layers spread through the depth of a ViT; they all sit at the patch
stride, which is why DPT needs a reassemble.
