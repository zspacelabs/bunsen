### Attention across frames

A clip's maps arrive as a batch, the T frames of one clip and then the T of the
next. The block rearranges the batch so that each clip and position is a
sequence: [clips · T, C, H, W] becomes clips · H · W sequences of T tokens of
width C. Attention runs on each sequence alone, and the result is rearranged
back. Attention's cost grows with the square of a sequence's length, and these
are short: T² per position, where attention over a map's positions costs
(H · W)² per frame ([self-attention][mp:self_attention/cost]).

AnimateDiff inserts such modules between the blocks of a trained text-to-image
diffusion model, whose own layers go on running on each frame alone, and trains
only the modules, on video, with the image model frozen. Each module's output
projection starts at zero, so with the residual a new module is the identity,
and the image model starts as it was. What is learned is a temporal mixer alone:
how a position's features change from frame to frame.

Video Depth Anything does the same for depth. Its encoder, fusion and head have
the form of Depth Anything V2's, a model of single images, and four frame
attentions in the fusion are what make its maps a clip's. A frame attention
compares the frames at one position, so it is blind to an object that moves to
another position between frames. Video Depth Anything places them at the two
coarsest levels, where positions are fewest, attention is cheapest, and a moving
object crosses the fewest positions.
