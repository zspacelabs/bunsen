A dense predictor answers at every position of an image. It maps an image to
one or more maps over the input's grid, or over a coarser grid at a stride of
it: a detector's maps hold a box and class scores at each position of three
grids, a depth model's one map a depth per pixel. bunsen builds every dense
model as one generic model of four parts: a **backbone** whose feature maps are
**tapped** at several strides, an optional **reassemble** that makes the taps a
pyramid, a **pyramid fusion** that mixes the pyramid's levels, and **heads**
that read the fused levels. The heads return **named sets of raw maps**.
Turning them into boxes, masks, class maps or depth is a decoder's work,
outside the model.

sets = heads ∘ fusion ∘ \[reassemble\] ∘ taps ∘ backbone

The YOLO detectors, segmenters and depth estimator are this model on a conv
net; DPT's depth models (Depth Anything, Video Depth Anything) are this model
on a vision transformer. A family is a policy that fills the four parts.
