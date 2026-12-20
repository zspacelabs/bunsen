### The calibrated exponential

YOLO26's depth head regresses **log-depth**. Its last conv gives one value x
at each pixel, and the depth is

Z = exp(a · clamp(x, −4, 5) + b), in metres

Ending in an exponential makes every depth positive, and makes a step in x a
ratio of depth: with a = 1, an error of 0.1 in x is about 10% of the depth,
near or far.
That is how depth errors are usually judged, relative to the depth.

The clamp bounds x before the exponential, which grows fast: with a = 1 and
b = 0, depth runs from e⁻⁴ ≈ 0.018 m to e⁵ ≈ 148 m, a ratio of about 8,100,
and a stray large value cannot overflow. The scale a and shift b are a
**calibration**: one pair per channel, stored in the release file beside the
conv's weights, applied after the clamp. Built fresh they are 1 and 0, the
plain exponential. With a > 0 the bounds in metres are exp(b − 4a) and
exp(b + 5a).

The tail is a step of the map algebra
([regression tails][mp:map_algebra/tails]), the last of the map head inside
YOLO26's fused depth head ([the fused head][mp:dense_heads/fused]).
