use alloc::vec::Vec;

use burn::{
    Tensor,
    config::Config,
    tensor::TensorCreationOptions,
};

use super::{
    CosineWindowConfig,
    DualCosineWindow,
    SamplingWindowBuilder,
};

/// Analysis window function for the STFT family.
#[derive(Config, Copy, Debug, PartialEq)]
pub enum StftWindowConfig {
    /// All Ones (rectangular) window.
    /// The reference analyzer default when no coefficient table is provided.
    Ones,

    /// Cosine Window:
    /// `[ for i in range(n) | alpha - beta * cos(i * 2π / win_len) ]`
    CosineWindow(CosineWindowConfig),

    /// Hann window:
    /// `CosineWindow { alpha: 0.5, beta: 0.5, periodic }`
    Hann {
        /// Is this a periodic or symmetric window?
        periodic: bool,
    },

    /// Hamming window:
    /// `CosineWindow { alpha: 0.54, beta: 0.46, periodic }`
    Hamming {
        /// Is this a periodic or symmetric window?
        periodic: bool,
    },

    /// Dual Cosine Window:
    /// `[ for i in range(n)
    ///    | alpha - beta*cos(i * 2π/win_len) + gamma*cos(i * 4π/win_len) ]`
    DualCosineWindow(DualCosineWindow),

    /// Blackman Window:
    /// `DualCosineWindow { alpha: 0.42, beta: 0.5, gamma: 0.08, periodic } `
    Blackman {
        /// Is this a periodic or symmetric window?
        periodic: bool,
    },
}

impl SamplingWindowBuilder for StftWindowConfig {
    fn to_vec_window(
        &self,
        size: usize,
    ) -> Vec<f64> {
        match self {
            Self::Ones => vec![1.0; size],
            Self::CosineWindow(cfg) => cfg.to_vec_window(size),
            Self::Hann { periodic } => CosineWindowConfig::hann(*periodic).to_vec_window(size),
            Self::Hamming { periodic } => {
                CosineWindowConfig::hamming(*periodic).to_vec_window(size)
            }
            Self::DualCosineWindow(cfg) => cfg.to_vec_window(size),
            Self::Blackman { periodic } => {
                DualCosineWindow::blackman(*periodic).to_vec_window(size)
            }
        }
    }

    fn to_tensor_window(
        &self,
        size: usize,
        options: impl Into<TensorCreationOptions>,
    ) -> Tensor<1> {
        match self {
            Self::Ones => Tensor::ones([size], options),
            Self::CosineWindow(cfg) => cfg.to_tensor_window(size, options),
            Self::Hann { periodic } => {
                CosineWindowConfig::hann(*periodic).to_tensor_window(size, options)
            }
            Self::Hamming { periodic } => {
                CosineWindowConfig::hamming(*periodic).to_tensor_window(size, options)
            }
            Self::DualCosineWindow(cfg) => cfg.to_tensor_window(size, options),
            Self::Blackman { periodic } => {
                DualCosineWindow::blackman(*periodic).to_tensor_window(size, options)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use burn::{
        Tensor,
        prelude::TensorData,
        tensor::Tolerance,
    };

    use super::*;
    use crate::support::testing::{
        assert_scalar_close,
        cpu_device,
    };

    type F = f32;

    /// The periodic Hamming window runs from `0.08` to a peak of 1 at the
    /// midpoint, is symmetric about it, and matches the standard table value at
    /// size 8.
    #[test]
    fn test_hamming_coefficients() {
        let periodic = true;

        let cfg = StftWindowConfig::Hamming { periodic };
        let hamming = cfg.to_vec_window(768);

        // Periodic Hamming anchors: `0.54 - 0.46` at n = 0, and the peak
        // `0.54 + 0.46` at the (even) midpoint.
        assert_scalar_close(hamming[0], 0.08, 1e-7);
        assert_scalar_close(hamming[384], 1.0, 1e-7);

        // The periodic window satisfies w[n] == w[win_len - n].
        for n in 1..768 {
            assert_scalar_close(hamming[n], hamming[768 - n], 1e-7);
        }

        // Anchor against the standard table value at win_len = 8, n = 1:
        // 0.54 - 0.46 * cos(π / 4).
        let hamming8 = cfg.to_vec_window(8);
        assert_scalar_close(hamming8[1], 0.21473088, 1e-7);
    }

    /// `to_tensor_window` matches `to_vec_window` for the ones, Hann and
    /// Hamming windows, periodic and symmetric.
    #[test]
    fn test_coefficients_tensor_matches_host() {
        let device = cpu_device();
        for periodic in [true, false] {
            for window in [
                StftWindowConfig::Ones,
                StftWindowConfig::Hann { periodic },
                StftWindowConfig::Hamming { periodic },
            ] {
                let host = window.to_vec_window(48);
                let tensor: Tensor<1> = window.to_tensor_window(48, &device);
                tensor
                    .to_data()
                    .assert_approx_eq::<F>(&TensorData::new(host, [48]), Tolerance::permissive());
            }
        }
    }
}
