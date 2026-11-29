use burn::{
    Tensor,
    tensor::Distribution,
};

/// Applies the random dropout op on the input tensor.
///
/// ```ignore
/// p_keep = 1.0 - p;
/// input * input.random_like(Bernoulli(p_keep)) / p_keep
/// ```
///
/// At `prob == 1.0` every element is dropped, and the result is `input * 0`
/// (zeros, for finite input), as in `PyTorch`'s `dropout`; there is no
/// `1 / p_keep` to apply.
///
/// # Arguments
/// * `prob` - the drop probability.
/// * `input` - the input tensor.
///
/// # Panics
///
/// If `prob` is not in `[0, 1]`.
pub fn dropout<const D: usize>(
    prob: f64,
    input: Tensor<D>,
) -> Tensor<D> {
    if prob == 0.0 {
        return input;
    }
    if !(0.0..=1.0).contains(&prob) {
        panic!("Dropout probability should be between 0 and 1, but got {prob}");
    }
    if prob == 1.0 {
        return input.mul_scalar(0.0);
    }

    let prob_keep = 1.0 - prob;
    let random = input.random_like(Distribution::Bernoulli(prob_keep));
    let x = input * random;

    x * (1.0 / prob_keep)
}

#[cfg(test)]
mod tests {
    use burn::tensor::Distribution;
    use serial_test::serial;

    use super::*;
    use crate::{
        ops::drop::dropout,
        support::testing::{
            assert_rate_close,
            guarded_performance_device,
            seeded_tensor,
        },
    };

    /// `dropout` at probability 0 returns the input.
    #[test]
    #[serial]
    fn test_dropout_prob_0_returns_input() {
        let (device, _memory) = guarded_performance_device();
        let input = seeded_tensor::<2>(101, [10, 3], Distribution::Default, &device);

        let output = dropout(0., input.clone());

        output.to_data().assert_eq(&input.to_data(), true);
    }

    /// `dropout` at probability 1 returns zeros.
    #[test]
    #[serial]
    fn test_dropout_prob_1_returns_zeros() {
        let (device, _memory) = guarded_performance_device();
        let input = seeded_tensor::<2>(102, [10, 3], Distribution::Default, &device);

        let output = dropout(1., input.clone());

        output
            .to_data()
            .assert_eq(&input.zeros_like().to_data(), true);
    }

    /// `dropout` zeroes elements at rate `prob` and scales the rest by
    /// `1 / (1 - prob)`.
    #[test]
    #[serial]
    fn test_dropout_rate() {
        let (device, _memory) = guarded_performance_device();
        device.seed(0);

        let input = Tensor::<2>::ones([100, 100], &device);
        let num_elem = input.shape().num_elements();

        let prob = 0.25;
        let output = dropout(prob, input.clone());

        let prob_keep = 1.0 - prob;
        let keep_value = 1.0 / prob_keep;

        let drop_count: f32 = output.clone().equal_elem(0.0).float().sum().into_scalar();
        let keep_count: f32 = output
            .clone()
            .equal_elem(keep_value)
            .float()
            .sum()
            .into_scalar();

        assert_eq!(keep_count, num_elem as f32 - drop_count);

        let drop_rate = drop_count / num_elem as f32;
        assert_rate_close(drop_rate as f64, prob, num_elem, 6.0);
    }

    /// `dropout` panics on a probability outside `[0, 1]`.
    #[test]
    #[serial]
    #[should_panic(expected = "Dropout probability should be between 0 and 1,")]
    fn test_dropout_prob_invalid() {
        let (device, _memory) = guarded_performance_device();

        let input = Tensor::<1>::ones([10], &device);
        let _ = dropout(-10., input);
    }
}
