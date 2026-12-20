### Scale and shift

[MiDaS][ref:ranftl2020midas] trains one relative model on datasets that
disagree on scale and shift, with losses that ignore both. Before a prediction
d meets its ground truth d\*, the two are aligned. The first alignment is
least squares over the image's pixels, a line fit of d\* against d:

(s, t) = argmin Σᵢ (s · dᵢ + t − d\*ᵢ)²

It has a closed form, from two equations in s and t:

s · Σ dᵢ² + t · Σ dᵢ = Σ dᵢ d\*ᵢ and s · Σ dᵢ + t · n = Σ d\*ᵢ

The loss is the error left after the fit, so a model is not charged for a
scale and shift it cannot know. Least squares lets outliers pull the fit, and
the loss MiDaS trains with in the end aligns each map on its own instead, by
its median and its mean absolute deviation, then drops the largest fifth of
the residuals. Its evaluations align by least squares, per image, in inverse
depth, before any error is measured.

The same fit joins two relative maps: least squares of one onto the other,
over the pixels both cover, puts the first on the second's scale and shift. A
video model run in windows uses it to put each window on the last
([windows][mp:depth_outputs/video]). If every predicted value is the same, the
two equations are singular and no fit exists; the map keeps scale 1 and shift
0. A metric map has its scale already, and is not aligned.
