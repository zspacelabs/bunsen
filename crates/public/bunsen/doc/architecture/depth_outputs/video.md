### Windows of a clip

A video depth model mixes the frames of a clip
([Frame Attention][mp:frame_attention]), and a clip of any length runs as
**windows** of the model's frames, 32 for
[Video Depth Anything][ref:chen2025vda]. Each window's maps of a relative
model have a scale and shift of their own, so two windows' maps would jump
where they meet. Video Depth Anything's windowed inference joins them three
ways.

- **Re-fed keyframes.** Each window after the first opens with inputs the
  last window already ran: its first and thirteenth frames, to align on, and
  its last eight, to blend over. Twenty-two new frames follow. The first
  keyframe is the clip's first frame in every window, since each window
  re-feeds the last one's first.
- **Alignment.** The two align frames show the same images in both windows,
  so their maps should agree. The scale and shift that best map the new
  window's two onto the **reference**, by least squares over every pixel of
  both ([scale and shift][mp:depth_outputs/alignment]), put the whole window
  on the reference's scale. Every map of the window is scaled, shifted and
  clamped at 0. The reference is the clip's first frame as the first window
  gave it, and the last window's thirteenth frame, aligned: the first anchors
  every window to one scale, and the second follows the scene as it changes.
  A metric model's windows are not aligned; they are in metres already.
- **Blend.** The last window's final eight maps and this window's maps of the
  same frames are averaged, the weight of this window's rising linearly from
  0 on the first to 1 on the eighth (i / 7). A frame is final once no later
  window blends it, so each window but the last holds its last eight for the
  next.

![A clip in windows][fig:depth_windows]

**A clip in windows.** Each row is a window's 32 inputs, drawn at their
frames in the clip. The orange inputs are re-fed to align on: frame 0 in
every window, and the last window's thirteenth. The blue ones are blended:
a window's last eight fade out as the next window's copies of them fade in.
The line under each row spans the frames that window makes final: 0 to 23,
24 to 45, 46 to 67.

The streaming mode runs one frame at a time, its frame attentions reading the
cached features of earlier frames ([the cache][mp:frame_attention/stream]), and
needs neither: each map goes back to the source as it is, with no alignment and
no blend.
