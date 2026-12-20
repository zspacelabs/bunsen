### The streaming frame cache

Live video cannot wait for a window. Video Depth Anything's **streaming** mode
runs one frame at a time and returns its map at once. The model runs on the
frame alone, and each frame attention reads a **cache** of earlier frames. A
frame attention's cache of a frame holds each attention sublayer's normed input
at every position, before the table: what that sublayer's later frames attend
to. A new frame joins its own normed input after the cached frames', oldest
first, adds the table's first rows, one per frame, and attends; only its own
token's output is kept, so it is the only query that matters. The residual
stream, the feed-forward and the projections are the new frame's alone. Each
frame leaves its own cache for the frames after it.

Which earlier frames a frame reads is the driver's choice, and upstream's is
a list of caches:

- The first frame attends to itself alone. Then the list holds 32 copies of its
  cache, as if the clip had held still before it.
- Each later frame attends to the list's first two entries and its last 29: 31
  cached frames and its own, the window's 32 table rows. Its cache then joins
  the end of the list.
- Once the list holds 42 entries, each cache that joins it drops its second
  entry.

In steady state, frame k attends to the clip's first frame at row 0, frame
k − 41 at row 1, frames k − 29 to k − 1 at rows 2 to 30, and itself at row 31.
That is a window's layout: the first frame at the head, a far frame second, then
recent ones. And 41 is the farthest a window's last frame lies from its second
keyframe. The driver holds at most 42 frames' caches, and never the frames.

![The streaming frame cache][fig:frame_stream]

**The streaming frame cache.** Each row is what frame k attends to, by table
row, each cell the clip frame there. Early rows are mostly copies of the first
frame's cache. Frame 12, outlined, moves a row earlier with every frame, leaves
the recent frames, and returns as the far frame.

Keys and values are not cached, as a language model caches them ([the KV
cache][mp:decoding_state/kv]). The table is added before the projections to keys
and values, and a cached frame's row moves: for frame k, a recent frame j sits
at row 31 − (k − j), one row earlier with every frame. Its keys and values move
with its row, so each frame projects all 32 tokens afresh, and what is cached is
what stays fixed, the normed input.

A stream is not the windowed forward. In a window each frame also sees the
frames after it; streamed, a frame sees only its past. A cached frame's inputs
past its first sublayer, or past the model's first frame attention, were
computed when it was the newest, from its past then. Only a lone frame attention
of one sublayer, whose normed input is the frame's own, makes a streamed frame
exactly the last frame of a window of its history. And with no alignment and no
blend, each map goes straight back to the source image.
