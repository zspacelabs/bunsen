### The ReLU heads

Depth Anything V2's relative models and Video Depth Anything end the depth
head in a ReLU: x where it is positive, 0 elsewhere. The map is relative
inverse depth. It reaches down to 0, at the sky or the farthest the model
sees, and has no top.

Metric Video Depth Anything keeps that head, its ReLU too, trained to give
metres: depth from 0, with no largest depth to choose. The head is the same;
the training and the card's kind differ. The same 0 means opposite things in
the two: the farthest a relative inverse map goes, and the camera itself for
depth in metres.

![Three tails][fig:depth_tails]

**Three tails.** The depth each head gives for its last conv's value x. Left:
YOLO26's exponential of the clamped log-depth, uncalibrated (a = 1, b = 0),
on a log scale: a line between the clamp's ends, flat outside them. Middle:
Depth Anything V2's indoor metric head, 20 m times a sigmoid, which
approaches its bound and never passes it. Right: a ReLU, 0 below 0 and
unbounded above, read as inverse depth or as metres by the model's kind.
