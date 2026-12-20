A **frame attention** lets the frames of a clip see each other. A model of
single images runs on each frame alone, so its maps of one scene flicker from
frame to frame. Given a clip's maps, a frame attention takes each position in
turn and runs self-attention over that position's frames: a frame's features
there are a token, and the clip's tokens at a position are one short sequence.
Frames mix; positions and clips don't. The block is a small transformer, a group
norm and a projection in, layer-normed self-attention with a sinusoidal position
table, a gated feed-forward, and a projection out added to its input, so it
keeps a map's shape and goes wherever a step does.

[clips · T, C, H, W] → [clips · T, C, H, W], clips · H · W sequences of T
frames, each attended alone

[AnimateDiff][ref:guo2024animatediff] built it as a motion module, to animate an
image diffusion model, and [Video Depth Anything][ref:chen2025vda] puts four in
its depth model's fusion. The block reads clips of a fixed length, so a longer
clip runs as windows that re-feed earlier frames, and a live stream runs a frame
at a time against a cache of the frames before it.
