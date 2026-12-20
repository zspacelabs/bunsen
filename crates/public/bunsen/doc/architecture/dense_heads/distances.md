### Distribution box regression

One number per side asks the tower for a point estimate where the image is
often ambiguous: an occluded, blurred or shadowed edge has several plausible
places. [Generalized Focal Loss][ref:li2020gfl] (GFL) predicts a distribution
instead. For each side the tower gives n logits, one for each of the distances
0, 1, …, n − 1 cells; a softmax makes them probabilities, and the distance is
their expectation:

d = Σᵢ i · softmax(z)ᵢ,  i = 0 … n − 1

So the box tower emits 4n channels: 64 for YOLOv8 and YOLO11, at n = 16. The
expectation is smooth in the logits, and it is not limited to whole cells: two
neighbouring bins that share the mass give any value between them. It is
bounded: a side reaches at most n − 1 cells, 15 cells or 120 pixels at stride
8, and 480 at stride 32, where the large objects are.

GFL trains the distribution with its **Distribution Focal Loss** (DFL), which
puts the mass on the two bins either side of the true distance. Where an edge
is clear the distribution is one sharp peak; where it is not, the mass spreads
over the places it might be. Inference needs only the expectation, not the
loss. YOLO26 goes back to one number per side, unbounded: its towers emit the
four distances themselves.

![A grid point's box, from four distributions][fig:box_decode]

**A grid point's box, from four distributions.** On a level of stride s, the
point sits at its cell's centre. The box tower gives, for each side, a
distribution over the distances 0 to 15 cells; its expectation, the
highlighted line, is the side's distance, times s in pixels. Three sides are
clear edges, their mass on two neighbouring bins; the bottom side's mass
spreads, an edge the tower is unsure of.
