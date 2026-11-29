//! # Fixture embeddings, for tests
//!
//! [`iota_embedding`] and [`identity_embedding`] build burn [`Embedding`]s
//! whose lookups can be read by hand: to check a gather, a slice, or an
//! embedding-weight mapping. Behind the `testing` feature, and not
//! re-exported: name them by this module's path.

use burn::{
    module::Param,
    nn::Embedding,
    tensor::{
        Device,
        Int,
        Tensor,
    },
};

/// Builds an iota embedding: a fixture whose lookups can be read by hand.
///
/// `weight[i, j] = i * d + j`, so every row is distinct and the value at any
/// position names the token and column it came from. This is for tests and
/// debugging (checking a gather, a slice, or an embedding-weight mapping), not
/// for training: the weights are a plain counting pattern.
///
/// # Arguments
///
/// - `n`: the number of embeddings (the vocabulary size).
/// - `d`: the embedding width.
/// - `device`: the target device.
///
/// # Returns
///
/// An [`Embedding`] with a `[n, d]` weight.
pub fn iota_embedding(
    n: usize,
    d: usize,
    device: &Device,
) -> Embedding {
    let weight = Tensor::<1, Int>::arange(0..(n * d) as i64, device)
        .float()
        .reshape([n, d]);
    Embedding {
        weight: Param::from_tensor(weight),
    }
}

/// Builds a one-hot passthrough embedding: a fixture for round trips.
///
/// The weight is the `[n, n]` identity, so token `i` embeds as the one-hot
/// vector `e_i`, and [`unembed`] through the same weight gives logits whose
/// `argmax` is the original token. Like [`iota_embedding`], this is for tests
/// and debugging, not training.
///
/// # Arguments
///
/// - `n`: the number of embeddings, which is also the embedding width.
/// - `device`: the target device.
///
/// # Returns
///
/// An [`Embedding`] with a `[n, n]` identity weight.
///
/// [`unembed`]: crate::ops::embedding::unembed
pub fn identity_embedding(
    n: usize,
    device: &Device,
) -> Embedding {
    Embedding {
        weight: Param::from_tensor(Tensor::<2>::eye(n, device)),
    }
}

#[cfg(test)]
mod tests {
    use serial_test::serial;

    use super::*;
    use crate::support::testing::guarded_performance_device;

    /// `iota_embedding` is `n` rows of `d`, counting up: `weight[i, j] = i * d
    /// + j`.
    #[test]
    #[serial]
    fn test_iota_embedding() {
        let (device, _memory) = guarded_performance_device();
        let n = 3;
        let d = 4;
        let emb = iota_embedding(n, d, &device);

        let weight = emb.weight.val();
        let data = weight.to_data();

        // Verify shape
        assert_eq!(data.shape(), &[n, d].into());

        // Verify values: weight[i, j] = i * d + j
        for i in 0..n {
            for j in 0..d {
                let expected = (i * d + j) as f32;
                let actual = data.iter::<f32>().nth(i * d + j).unwrap();
                assert_eq!(actual, expected);
            }
        }
    }

    /// `identity_embedding` is the `n`-by-`n` identity.
    #[test]
    #[serial]
    fn test_identity_embedding() {
        let (device, _memory) = guarded_performance_device();
        let n = 5;
        let emb = identity_embedding(n, &device);

        let weight = emb.weight.val();
        let data = weight.to_data();

        // Verify shape
        assert_eq!(data.shape(), &[n, n].into());

        // Verify identity matrix: 1.0 on diagonal, 0.0 elsewhere
        for i in 0..n {
            for j in 0..n {
                let expected = if i == j { 1.0 } else { 0.0 };
                let actual = data.iter::<f32>().nth(i * n + j).unwrap();
                assert_eq!(actual, expected);
            }
        }
    }
}
