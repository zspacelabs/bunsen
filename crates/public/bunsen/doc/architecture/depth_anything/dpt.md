### DPT: a dense transformer

**Design.** A ViT keeps one resolution from its patch embedding to its last
layer. DPT reads four of its layers: 3, 6, 9 and 12 of ViT-Base's twelve, or 5,
12, 18 and 24 of ViT-Large's twenty-four. DPT-Hybrid embeds its patches from a
ResNet-50's map instead and taps two of its stages and layers 9 and 12. Each tap
is **reassembled** into a level: its readout token, the class token, dropped,
added to every patch token, or concatenated to each and projected back; the
tokens laid out on the patch grid; then a projection and a resample to a
quarter, a half, one and two times the patch stride, so strides 4, 8, 16 and 32
on 16-pixel patches ([Reassemble][mp:pyramid_fusion/reassemble]). Fusion blocks
after [RefineNet][ref:lin2017refinenet] merge the levels top-down at 256
channels, each upsampling ×2 ([DPT's refine][mp:pyramid_fusion/refine]), and a
head of three convs halves the width and resizes to the input after its first
([Map heads][mp:dense_heads/maps]). The decoder has no batch norm. As a conv net
does, it runs at sizes other than its training's, the position table
interpolated to the grid.

**Why.** A conv net downsamples to grow its receptive field, and the resolution
it gives up is lost to the maps it ends with. A transformer keeps its resolution
and sees the whole image at every layer, so each of DPT's levels comes from a
layer that saw everything. Transformers want data, and depth has it: DPT trained
on about 1.4 million images, [MiDaS][ref:ranftl2020midas]'s datasets and five
more, with MiDaS's scale-and-shift-invariant loss on inverse depth ([scale and
shift][mp:depth_outputs/alignment]). On datasets it never saw, its depth beat
MiDaS's conv net by up to 28%, and the same model set the state of the art in
semantic segmentation on ADE20K.
