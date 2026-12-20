### Keyframes across windows

Run as separate windows, a clip would be separate short clips: each window's
maps consistent within it, and free to drift from the last window's, a relative
model's in scale and shift above all. So Video Depth Anything's windowed driver
opens each window after the first with inputs the last window already ran: two
**keyframes**, the clip's first frame and the last window's thirteenth, then the
last window's final eight frames. Twenty-two new frames follow, so each window
re-feeds ten of its 32 inputs.

Inside the window, the new frames attend to the re-fed ones. They are computed
in the light of what the last window saw: its final frames, for continuity, and
the clip's first frame, in every window, as one reference for the whole clip.
Video Depth Anything credits the keyframes with much less scale drift over long
videos. The first frame is re-fed at the head of each window, so it takes the
table's first row in every window, as at the start of the clip.

The re-fed frames' maps also serve the stitching that follows the model. The
keyframes' align each window onto the last by a scale and shift, and the final
eight's blend the two windows ([windows of a clip][mp:depth_outputs/video]).
