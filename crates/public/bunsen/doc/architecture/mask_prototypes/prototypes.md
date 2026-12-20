### Prototypes and coefficients

A conv net's map is the same function at every position, so a map that fires
on one car fires on every car. A prototype alone cannot tell two instances
apart; the coefficients do. They come from the detection's own grid point, so
each detection weighs the prototypes its own way, and the prototypes need only
divide the image in ways a weighted sum can use: an object from its surround,
one side of an edge from the other. YOLACT found its prototypes learn such
divisions with no target of their own: the loss is on the assembled masks
alone, so a prototype is whatever helps the combinations.

The combination is linear, so a mask's logits are a point in a space of k
maps, fixed per image. The prototypes end in an activation, so they are
nearly non-negative; the coefficients have any sign, so a detection adds some
prototypes and subtracts others. YOLACT bounds its coefficients with a tanh;
YOLO26's come raw from a plain `1x1` conv, as every tower's output does. A
sigmoid of the combination gives each pixel's probability, and a mask is the
pixels above ½.

k is small beside what it serves: YOLO26 has 32 prototypes at every size, for
any number of detections of any of 80 classes. The prototypes have no class:
the class is the detection's.
