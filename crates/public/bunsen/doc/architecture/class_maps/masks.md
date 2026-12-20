### Class maps and instance masks

A class map and a set of instance masks both label pixels, but they answer
different questions:

| | class map | instance masks |
|---|---|---|
| a label for | every pixel | each detection's pixels |
| instances | none: touching objects of a class are one region | each object its own mask |
| overlaps | none: a partition | masks may overlap |
| classes | compete: the argmax over logits | the detection's, scored on its own by a sigmoid |
| the head | a map of logits, one channel per class | k prototypes, whatever the classes, and k coefficients per point |
| resolution | stride 8, logits resized to the source | stride 4, logits resized to the input, thresholded, cut to the box |

A class map suits regions without a count, such as road, sky and vegetation;
instance masks suit things one counts, such as people and cars. A class map's
cost grows with the classes, one channel each, and a mask's with the
detections ([Mask Prototypes][mp:mask_prototypes]).
