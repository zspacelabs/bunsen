use burn::{
    module::Param,
    nn::{
        Linear,
        LinearConfig,
    },
    prelude::Tensor,
};

/// A [`Linear`] of a torch `nn.Linear`'s weight, `[out, in]` (transposed to
/// burn's `[in, out]`), and its bias, if it has one: a module test's layer,
/// loaded from a fixture's state dict by hand.
///
/// ```
/// use bunsen::support::testing::{
///     cpu_device,
///     torch_linear,
/// };
/// use burn::prelude::Tensor;
///
/// let device = cpu_device();
/// let weight =
///     Tensor::<2>::from_data([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], &device);
/// let fc = torch_linear(weight, None);
/// assert_eq!(fc.weight.dims(), [3, 2]);
/// assert!(fc.bias.is_none());
/// ```
pub fn torch_linear(
    weight: Tensor<2>,
    bias: Option<Tensor<1>>,
) -> Linear {
    let [out, input] = weight.dims();
    let mut fc = LinearConfig::new(input, out)
        .with_bias(bias.is_some())
        .init(&weight.device());
    fc.weight = Param::from_tensor(weight.transpose());
    fc.bias = bias.map(Param::from_tensor);
    fc
}
