//! The FFTs on burn's cube backends.

use burn::{
    backend::{
        Shape,
        TensorMetadata,
        cubecl::dtype_to_storage_type,
        tensor::FloatTensor,
    },
    prelude::Device,
};
use burn_cubecl::{
    CubeBackend,
    CubeDevice,
    kernel::into_contiguous,
    tensor::CubeTensor,
};
use burn_dispatch::DispatchDevice;
use cubecl::{
    CubeDim,
    RuntimeId,
    calculate_cube_count_elemwise,
    client::Client,
};

use super::{
    extension::FftOps,
    fallback,
    fft_kernels_suit,
    irfft_args,
    kernel::{
        irfft_kernel,
        kernel_shared_bytes,
        rfft_kernel,
    },
    rfft_args,
    rfft_bins,
};

/// The most units a kernel's cube uses.
const MAX_THREADS: usize = 256;

/// Whether the kernel runs an `n_fft`-point transform on `device`, whose
/// client is `client`: a length it suits ([`fft_kernels_suit`]), on a runtime
/// but CUDA, with its four shared buffers fitting the device. Any other runs
/// as a DFT by matmul.
///
/// The kernel loses to the matmul on CUDA at every length it suits: about 3×
/// slower there than through Vulkan on the same card, so the cause is in
/// CUDA's build of the kernel, not a faster matmul.
fn kernel_runs(
    device: &CubeDevice,
    client: &Client,
    n_fft: usize,
) -> bool {
    device.runtime() != RuntimeId::Cuda
        && fft_kernels_suit(n_fft)
        && kernel_shared_bytes(n_fft) <= client.properties().hardware.max_shared_memory_size
}

/// [`kernel_runs`] on `like`'s device.
fn runs_kernel(
    like: &CubeTensor,
    n_fft: usize,
) -> bool {
    kernel_runs(&like.device, &like.client, n_fft)
}

/// [`kernel_runs`] on `device`; false for a device not of a cube backend.
pub(super) fn runs_kernel_on(
    device: &Device,
    n_fft: usize,
) -> bool {
    match device.as_dispatch().clone().inner() {
        DispatchDevice::Cube(cube) => kernel_runs(&cube, &cube.client(), n_fft),
        _ => false,
    }
}

/// The units per cube for an `n_fft`-point transform: one per butterfly of a
/// radix-2 stage, up to the device's and [`MAX_THREADS`]'s limits.
fn threads(
    like: &CubeTensor,
    n_fft: usize,
) -> usize {
    let device_max = like.client.properties().hardware.max_units_per_cube as usize;
    (n_fft / 2).clamp(1, MAX_THREADS.min(device_max))
}

fn empty(
    like: &CubeTensor,
    shape: Shape,
) -> CubeTensor {
    let bytes = shape.num_elements() * like.dtype.size();
    CubeTensor::new_contiguous(
        like.client.clone(),
        like.device.clone(),
        shape,
        like.client.empty(bytes),
        like.dtype,
    )
}

impl FftOps for CubeBackend {
    fn fft_rfft(
        signal: FloatTensor<Self>,
        n_fft: usize,
    ) -> FloatTensor<Self> {
        // The kernel reads the row by the length it is given: a wrong one
        // would read out of bounds or drop samples, so the shapes are checked
        // before the launch, as the fallback checks its own.
        let [rows, len] = rfft_args(&signal.shape(), n_fft);
        if rows == 0 || len == 0 || !runs_kernel(&signal, n_fft) {
            return fallback::rfft::<Self>(signal, n_fft);
        }
        let signal = into_contiguous(signal);
        let spectrum = empty(&signal, Shape::new([2, rows, rfft_bins(n_fft)]));
        let threads = threads(&signal, n_fft);
        let dtype = dtype_to_storage_type(signal.dtype);
        rfft_kernel::launch(
            &signal.client.clone(),
            calculate_cube_count_elemwise(&signal.client, rows, CubeDim::new_single()),
            CubeDim::new_1d(threads as u32),
            signal.into_tensor_arg(),
            spectrum.clone().into_tensor_arg(),
            rows as u32,
            len as u32,
            n_fft,
            threads,
            dtype,
        );
        spectrum
    }

    fn fft_irfft(
        real: FloatTensor<Self>,
        imag: FloatTensor<Self>,
        n_fft: usize,
    ) -> FloatTensor<Self> {
        let rows = irfft_args(&real.shape(), &imag.shape(), n_fft);
        if rows == 0 || !runs_kernel(&real, n_fft) {
            return fallback::irfft::<Self>(real, imag, n_fft);
        }
        let real = into_contiguous(real);
        let imag = into_contiguous(imag);
        let signal = empty(&real, Shape::new([rows, n_fft]));
        let threads = threads(&real, n_fft);
        let dtype = dtype_to_storage_type(real.dtype);
        irfft_kernel::launch(
            &real.client.clone(),
            calculate_cube_count_elemwise(&real.client, rows, CubeDim::new_single()),
            CubeDim::new_1d(threads as u32),
            real.into_tensor_arg(),
            imag.into_tensor_arg(),
            signal.clone().into_tensor_arg(),
            rows as u32,
            n_fft,
            threads,
            dtype,
        );
        signal
    }
}
