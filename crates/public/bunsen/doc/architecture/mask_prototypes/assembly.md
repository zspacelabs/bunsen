### Assembling a mask

After selection, each kept detection becomes a mask in five steps:

1. **gather**: its k coefficients, at its point's index;
2. **combine**: the coefficients of n detections, n × k, times the
   prototypes, k × (h · w): one matrix product, n maps of logits at the
   prototypes' stride;
3. **resize** the logits bilinearly to the model input's size;
4. **threshold** at 0: σ(z) > ½ exactly where z > 0, so the sigmoid is never
   computed;
5. **cut to the box**: keep pixel (x, y) when x₁ ≤ x < x₂ and y₁ ≤ y < y₂.

The order matters. Resizing the logits, not a thresholded mask, puts the edge
where the interpolated logit crosses 0, between prototype pixels, not on
their 4-pixel grid. The cut matters too. The combination covers the whole
image and can reach past its object, onto a touching one or onto something
alike elsewhere; the box comes from the box towers, a separate estimate of
where the object is. YOLACT cuts to the predicted box at inference, and to the
true box in training, so the loss of a small object is not lost among the
background's pixels. A detection whose mask comes out empty is dropped.

![Two instance masks from one set of prototypes][fig:mask_assembly]

**Two instance masks from one set of prototypes.** Four prototypes, drawn by
hand to show the idea: the objects, the left and the right of the image, the
surround. Detections A and B weigh them differently: each combination is high
on its own object and reaches onto the other's near side. The sign of the
logit is the mask before the cut; each box removes what spills past it.

The cost is per detection, not per point: thousands of points hold
coefficients, but only the selected detections, at most the selection's cap,
meet the prototypes, a chunk of them at a time.
