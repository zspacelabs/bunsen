//! The FFTs on burn's cube backends.

use burn::backend::tensor::FloatTensor;
use burn_cubecl::CubeBackend;

use super::{
    extension::FftOps,
    fallback,
};

impl FftOps for CubeBackend {
    fn fft_rfft(
        signal: FloatTensor<Self>,
        n_fft: usize,
    ) -> FloatTensor<Self> {
        fallback::rfft::<Self>(signal, n_fft)
    }

    fn fft_irfft(
        real: FloatTensor<Self>,
        imag: FloatTensor<Self>,
        n_fft: usize,
    ) -> FloatTensor<Self> {
        fallback::irfft::<Self>(real, imag, n_fft)
    }
}
