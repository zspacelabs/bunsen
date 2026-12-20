A **depth model** returns one map: at every pixel, how far the scene is from
the camera. It is a dense model whose head ends in one channel, and what that
channel holds is the model's own choice. A **metric** model gives depth in
metres. A **relative** model gives **inverse depth** up to a scale and a shift
of its own on each image: near is large, and the map's shape is fixed, its
numbers are not.

d(y, x) ≈ s · 1 / Z(y, x) + t, Z the depth, s > 0 and t unknown

The model's card says which kind its map holds, and how its reference resizes
the map to the source image. The head's last steps set the values' range: an
exponential of a clamped log-depth, a sigmoid times a largest depth, or a
ReLU. A video model runs a clip in windows, and its relative maps are aligned
window to window by the scale and shift that best join them.
