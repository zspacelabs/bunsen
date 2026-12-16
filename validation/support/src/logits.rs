//! The top index of a model's scores.

use burn::Tensor;

/// The greedy token of `[1, vocab]` logits: burn's `argmax(1)`.
pub fn argmax(logits: &Tensor<2>) -> i64 {
    logits.clone().argmax(1).into_scalar::<i64>()
}

/// The top class of each row of `[n, classes]` values, on the host: the last
/// index among equal maxima ([`Iterator::max_by`]).
///
/// # Panics
/// When `classes` is 0.
pub fn top1(
    values: &[f32],
    classes: usize,
) -> Vec<usize> {
    values
        .chunks_exact(classes)
        .map(|row| {
            row.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use bunsen::support::testing::cpu_device;
    use burn::tensor::TensorData;

    use super::*;

    #[test]
    fn test_argmax() {
        let logits = Tensor::<2>::from_data(
            TensorData::new(vec![0.5f32, 2.0, -1.0, 3.0], [1, 4]),
            &cpu_device(),
        );
        assert_eq!(argmax(&logits), 3);
    }

    #[test]
    fn test_top1() {
        let values = [0.5, 2.0, -1.0, 3.0, 3.0, 1.0];
        assert_eq!(top1(&values, 3), vec![1, 1]);
        assert_eq!(top1(&values, 2), vec![1, 1, 0]);
        assert_eq!(top1(&[], 3), Vec::<usize>::new());
    }
}
