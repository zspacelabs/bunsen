A **semantic segmenter** labels every pixel of an image with a class: road,
car, sky. Its head returns a map of **class logits**, one channel per class, at
a stride of the input. A decoder outside the model brings the logits back onto
the source image, and each pixel takes the class whose logit is largest:

class(y, x) = argmaxₖ zₖ(y, x), z the logits resized to the source

The result is a **class map**, one label per pixel. It is
[FCN][ref:long2015fcn]'s per-pixel classifier. Unlike a detector's instance
masks, it partitions the image: every pixel has one class, and two touching
cars are one region of the class car.
