### The block

The block, on a clip's maps x:

1. A **group norm** of each map, then a linear map from its C channels to a
   token of width C at each position.
2. Each **attention sublayer**, on the tokens h: h ← h + attention(LN(h) + P).
   LN is a layer norm and P the **position table**, a row per frame, added to
   the normed tokens. The attention has several heads and no mask: each frame
   attends to every frame of its clip, earlier and later.
3. A **feed-forward**, h ← h + FF(LN(h)), with FF a GEGLU ([gated
   MLPs][mp:mlp/glu]): W₃ (GELU(h W₁) ⊙ h W₂).
4. A linear map back to C channels, as maps, plus x.

![A frame attention][fig:frame_attention]

**A frame attention.** Top: a clip's maps and one position's frames as a
sequence of tokens, each attending to all. Bottom: the block. Each attention
sublayer adds the table to its normed input; the residuals add back the
sublayer's output, the feed-forward's, and at the end the block's input.

Video Depth Anything's block has one layer of two attention sublayers, each
with its own norm, eight heads, and a feed-forward four times the width.

The table is [the Transformer][ref:vaswani2017]'s sinusoidal position encoding:
for frame p, each frequency ωᵢ's sine and cosine, side by side.

P(p, 2i) = sin(p · ωᵢ), P(p, 2i + 1) = cos(p · ωᵢ), ωᵢ = 10000^(−2i / C)

It is all that tells the frames apart. Attention treats its tokens as a set:
without the table, reordering a clip's frames would reorder the block's outputs
and change nothing else, and AnimateDiff finds the table essential. It is added
to each sublayer's normed input, not to the tokens the sublayer adds back to, so
every attention sees the frames' positions afresh, and the stream carries only
what the attentions made of them.
