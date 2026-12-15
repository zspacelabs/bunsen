//! A map over an image's pixels: one value per pixel, row-major.

use alloc::{
    format,
    string::ToString,
    vec::Vec,
};

use crate::errors::{
    BunsenResult,
    ConstraintError,
    Rule,
    WithOkOrPanic,
};

/// A map over an image's pixels: one value per pixel of a `[height, width]`
/// grid, row-major. A dense driver's result is one at its source image's
/// size: a depth per pixel, a class index per pixel, an instance mask's set
/// pixels.
///
/// ```rust
/// use bunsen::kits::images::support::source_map::SourceMap;
///
/// let map = SourceMap::try_new([2, 3], vec![1, 2, 3, 4, 5, 6]).unwrap();
/// assert_eq!(map.get(1, 0), 4);
/// assert_eq!(map.rows().last(), Some(&[4, 5, 6][..]));
/// assert!(SourceMap::try_new([2, 3], vec![0; 5]).is_err());
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceMap<T> {
    size: [usize; 2],
    values: Vec<T>,
}

impl<T> SourceMap<T> {
    /// The map of `size` (`[height, width]`) holding `values`, row-major.
    ///
    /// See the [errors convention](crate::errors#convention-try_x-and-x).
    ///
    /// # Errors
    /// [`Constraint`](crate::errors::BunsenErrorCategory::Constraint), a
    /// [`ConstraintError`] on `values`, for other than `size[0] · size[1]`
    /// values.
    pub fn try_new(
        size: [usize; 2],
        values: Vec<T>,
    ) -> BunsenResult<Self> {
        let [height, width] = size;
        if height.checked_mul(width) != Some(values.len()) {
            return Err(ConstraintError::new(
                "SourceMap",
                "values",
                Rule::Relation {
                    lhs: ("values.len()".into(), values.len().to_string()),
                    op: "==",
                    rhs: ("height * width".into(), format!("{height} * {width}")),
                },
            )
            .into());
        }
        Ok(Self { size, values })
    }

    /// The map of `size` (`[height, width]`) holding `values`, row-major.
    ///
    /// The panicking twin of [`try_new`](Self::try_new).
    ///
    /// # Panics
    /// With [`try_new`](Self::try_new)'s error report.
    pub fn new(
        size: [usize; 2],
        values: Vec<T>,
    ) -> Self {
        Self::try_new(size, values).ok_or_panic()
    }

    /// The map's `[height, width]`.
    pub fn size(&self) -> [usize; 2] {
        self.size
    }

    /// Each pixel's value, row-major: `size[0] · size[1]` of them.
    pub fn values(&self) -> &[T] {
        &self.values
    }

    /// Each pixel's value, row-major, to change in place; the size stays.
    pub fn values_mut(&mut self) -> &mut [T] {
        &mut self.values
    }

    /// The map's values, row-major.
    pub fn into_values(self) -> Vec<T> {
        self.values
    }

    /// The map of `f` of each value, at the same size.
    ///
    /// ```rust
    /// use bunsen::kits::images::support::source_map::SourceMap;
    ///
    /// let depth = SourceMap::new([1, 2], vec![2.0f32, 4.0]);
    /// assert_eq!(depth.map_values(|d| d.recip()).values(), [0.5, 0.25]);
    /// ```
    pub fn map_values<U>(
        &self,
        f: impl FnMut(&T) -> U,
    ) -> SourceMap<U> {
        SourceMap {
            size: self.size,
            values: self.values.iter().map(f).collect(),
        }
    }

    /// The map's rows, top first: `size[0]` of them, each `size[1]` values.
    pub fn rows(&self) -> impl ExactSizeIterator<Item = &[T]> {
        let [height, width] = self.size;
        (0..height).map(move |y| &self.values[y * width..(y + 1) * width])
    }

    /// The value at `(y, x)`.
    ///
    /// # Panics
    /// Outside the map.
    pub fn get(
        &self,
        y: usize,
        x: usize,
    ) -> T
    where
        T: Copy,
    {
        let [height, width] = self.size;
        assert!(
            y < height && x < width,
            "({y}, {x}) outside {:?}",
            self.size
        );
        self.values[y * width + x]
    }
}

impl SourceMap<f32> {
    /// The least and the greatest value; `None` for an empty map.
    pub fn range(&self) -> Option<[f32; 2]> {
        self.values.iter().fold(None, |range, &v| {
            Some(match range {
                None => [v, v],
                Some([low, high]) => [low.min(v), high.max(v)],
            })
        })
    }

    /// The mean value, summed in f64; `None` for an empty map.
    pub fn mean(&self) -> Option<f64> {
        (!self.values.is_empty()).then(|| {
            self.values.iter().map(|&v| f64::from(v)).sum::<f64>() / self.values.len() as f64
        })
    }
}

#[cfg(test)]
mod tests {
    use alloc::{
        vec,
        vec::Vec,
    };

    use super::*;
    use crate::errors::testing::ErrorMatcher;

    /// A map reads back by pixel and by row; its values are row-major.
    #[test]
    fn test_get_and_rows() {
        let map = SourceMap::new([2, 3], vec![1, 2, 3, 4, 5, 6]);
        assert_eq!(map.size(), [2, 3]);
        assert_eq!((map.get(0, 2), map.get(1, 0)), (3, 4));
        let rows: Vec<&[i32]> = map.rows().collect();
        assert_eq!(rows, [&[1, 2, 3][..], &[4, 5, 6][..]]);
        assert_eq!(map.clone().into_values(), map.values());

        let narrow = SourceMap::<u8>::new([2, 0], vec![]);
        assert_eq!(narrow.rows().map(<[u8]>::len).collect::<Vec<_>>(), [0, 0]);
    }

    /// A map's values change in place at its size; a mapped map keeps the
    /// size.
    #[test]
    fn test_values_mut_and_map_values() {
        let mut map = SourceMap::new([2, 2], vec![1, 2, 3, 4]);
        map.values_mut()[3] = 9;
        assert_eq!(map.get(1, 1), 9);
        let doubled = map.map_values(|&v| f64::from(v) * 2.0);
        assert_eq!(doubled, SourceMap::new([2, 2], vec![2.0, 4.0, 6.0, 18.0]));
    }

    /// Values of another count than the size's pixels are refused.
    #[test]
    fn test_try_new_refuses_a_miscount() {
        ErrorMatcher::constraint()
            .constraint_on("SourceMap", "values")
            .assert_err(&SourceMap::try_new([2, 3], vec![0u8; 5]));
        ErrorMatcher::constraint()
            .constraint_on("SourceMap", "values")
            .assert_err(&SourceMap::try_new([usize::MAX, 2], vec![0u8; 2]));
    }

    /// Outside the map, `get` panics.
    #[test]
    #[should_panic(expected = "(2, 0) outside [2, 3]")]
    fn test_get_outside_panics() {
        SourceMap::new([2, 3], vec![0u8; 6]).get(2, 0);
    }

    /// A float map's range and mean; an empty map has neither.
    #[test]
    fn test_range_and_mean() {
        let map = SourceMap::new([1, 4], vec![2.0, 1.0, 4.0, 1.0]);
        assert_eq!(map.range(), Some([1.0, 4.0]));
        assert_eq!(map.mean(), Some(2.0));
        let empty = SourceMap::<f32>::new([0, 3], vec![]);
        assert_eq!((empty.range(), empty.mean()), (None, None));
    }
}
