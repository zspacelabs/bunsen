### Drop

A **drop** wraps steps and applies [DropBlock][ref:ghiasi2018] at their
regularizer site: it runs the steps and zeroes contiguous squares of the map
where the last one puts a regularizer, between a conv block's norm and its
activation, else on its output. It is the identity outside training and at a
drop probability of 0, and its channels and geometry are its steps'. A conv
net's unit wraps its spatial mixer in one, the place timm's units drop blocks.

Drops nest like any step, in a residual's path, an aggregation's chain or
another drop's steps. A sequence lists its drops in forward order, nested ones
included, and setting a sequence's drop options sets every drop in it.

Drop path, the other structural regularizer, isn't a step: it belongs to a
residual, since it needs the shortcut a dropped path leaves.
[Structured Regularizers][mp:structured_dropout] covers both.
