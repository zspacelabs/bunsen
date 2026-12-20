### One policy: a generation and a scale

A generation's tables state each layer's **nominal** width and each block's
nominal repeat. A scale is three numbers: a depth multiple d, a width multiple w
and a cap. A layer of nominal width c gets

channels = 8 · ⌈min(c, cap) · w / 8⌉

and a block of nominal repeat n > 1 gets max(round(n · d), 1) units, rounding
half to even; a block of one unit keeps it. So at YOLOv8's size n the last
stage, nominal 1024, has 256 channels, and the six-unit stages 2 units each; at
size m the cap holds the same stage to 768, which makes 576 channels, and those
stages have 4 units. The detectors' scales:

| size | YOLOv8: d, w, cap | YOLO11, YOLO26: d, w, cap |
|---|---|---|
| n | 0.33, 0.25, 1024 | 0.5, 0.25, 1024 |
| s | 0.33, 0.5, 1024 | 0.5, 0.5, 1024 |
| m | 0.67, 0.75, 768 | 0.5, 1.0, 512; nested |
| l | 1.0, 1.0, 512 | 1.0, 1.0, 512; nested |
| x | 1.0, 1.25, 512 | 1.0, 1.5, 512; nested |

A **nested** scale changes a unit kind as well as a count: every narrow residual
pair in an aggregation becomes a nested aggregation, a C3k ([Cross-stage
aggregation][mp:map_algebra/aggregation]). So YOLO11's and YOLO26's sizes m, l
and x are deeper in kind as well as in count. The sizes trade along both axes,
and the cap holds the coarsest stage back at the large sizes, where it would be
widest. The classifiers take the same rule; YOLOv8's cap them at 1024 at every
size.
