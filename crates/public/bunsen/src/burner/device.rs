//! # Devices: their lifetime and their limits
//!
//! [`max_buffer_bytes`] is the largest buffer a device holds: one tensor's
//! storage, which a backend may cap below the device's memory. A tensor over
//! it (a large vocabulary's float32 token table) is stored in pieces.
//!
//! A [`DeviceSession`] is a [`Device`] that is idle when it goes away: on
//! drop, or [`close`](DeviceSession::close), it waits for the device to
//! finish the work queued on it.
//!
//! A program should hold one for as long as it uses a device, and make it
//! before anything that puts work on the device, so that it is the last to
//! go. Freeing a model's tensors queues work too, and on the wgpu backends
//! (Vulkan, wgpu) that work runs on the runtime's own device thread. If the
//! process exits with that thread still busy, the driver's exit handlers can
//! tear the driver down beneath it: NVIDIA's Vulkan driver then crashes the
//! process (`SIGSEGV`) after its output is written. Waiting first keeps the
//! exit clean on every backend.
//!
//! ```rust,no_run
//! use bunsen::{
//!     burner::device::DeviceSession,
//!     errors::BunsenResult,
//! };
//! use burn::tensor::Device;
//!
//! fn run() -> BunsenResult<()> {
//!     // First, so the last to drop.
//!     let device = DeviceSession::new(Device::default());
//!     // ... build models on `&device`, run them ...
//!     device.close()
//! }
//! ```

use core::ops::Deref;

use burn::tensor::Device;

use crate::errors::{
    BunsenError,
    BunsenResult,
};

/// A [`Device`] that waits for its queued work to finish when dropped.
///
/// Dereferences to the device, so `&session` passes where a `&Device` is
/// taken. A tensor constructor, generic over what converts to its options,
/// takes `&*session` or [`session.device()`](Self::device): a second
/// conversion beside `&Device`'s would make `&Default::default()` ambiguous
/// for every caller. Dropping it waits for the device
/// ([`Device::sync`]) and logs a failure as a warning; [`close`](Self::close)
/// waits and returns the failure instead. See the [module docs](self) for why.
#[derive(Debug)]
pub struct DeviceSession {
    /// `None` once closed.
    device: Option<Device>,
}

impl DeviceSession {
    /// A session over `device`.
    pub fn new(device: Device) -> Self {
        Self {
            device: Some(device),
        }
    }

    /// The device.
    pub fn device(&self) -> &Device {
        self.device
            .as_ref()
            .expect("an open session has its device")
    }

    /// Waits for the device to finish its queued work, and ends the session.
    ///
    /// # Errors
    /// [`Sys`](crate::errors::BunsenErrorKind::Sys), with the backend's
    /// `ExecutionError` as its cause, when queued work failed.
    pub fn close(mut self) -> BunsenResult<()> {
        let device = self.device.take().expect("an open session has its device");
        sync(&device)
    }
}

impl Deref for DeviceSession {
    type Target = Device;

    fn deref(&self) -> &Device {
        self.device()
    }
}

impl From<Device> for DeviceSession {
    fn from(device: Device) -> Self {
        Self::new(device)
    }
}

impl Drop for DeviceSession {
    fn drop(&mut self) {
        if let Some(device) = self.device.take()
            && let Err(error) = sync(&device)
        {
            log::warn!("{error}");
        }
    }
}

/// The largest buffer `device`'s backend allocates, in bytes, or `None` for
/// a backend with no cap of its own below the device's memory.
///
/// cubecl's wgpu runtime (WebGPU, Vulkan, Metal) allocates no buffer over
/// [`WGPU_MAX_BUFFER_BYTES`]: past it, the allocation itself fails, not only
/// the binding. CUDA and the CPU backends have no such cap.
pub fn max_buffer_bytes(device: &Device) -> Option<u64> {
    use burn_backend::Backend;
    max_buffer_bytes_of(&burn_dispatch::Dispatch::name(device.as_dispatch()))
}

/// wgpu's `max_storage_buffer_binding_size` on the adapters bunsen runs on,
/// `2^31 - 4`: the largest buffer its runtime allocates.
pub const WGPU_MAX_BUFFER_BYTES: u64 = 2_147_483_644;

/// [`max_buffer_bytes`] of a backend by its dispatch name
/// (`dispatch<fusion<cubecl<wgpu<..>>>>`).
fn max_buffer_bytes_of(name: &str) -> Option<u64> {
    name.contains("cubecl<wgpu")
        .then_some(WGPU_MAX_BUFFER_BYTES)
}

/// Waits for `device` to finish its queued work.
fn sync(device: &Device) -> BunsenResult<()> {
    device
        .sync()
        .map_err(|e| BunsenError::sys("the device failed to finish its queued work").with_cause(e))
}

#[cfg(test)]
mod tests {
    use burn::tensor::Tensor;

    use super::*;
    use crate::support::testing::cpu_device;

    /// `DeviceSession::close` succeeds with work still queued on the device.
    #[test]
    fn test_close_waits_for_queued_work() {
        let device = DeviceSession::new(cpu_device());
        let x = Tensor::<2>::ones([4, 4], &*device);
        let y = x.clone().matmul(x);
        drop(y);
        device.close().unwrap();
    }

    /// Dropping a `DeviceSession` with a live tensor on its device waits
    /// without panicking.
    #[test]
    fn test_drop_waits_without_panicking() {
        let device: DeviceSession = cpu_device().into();
        let _x = Tensor::<1>::zeros([8], device.device());
    }

    /// A wgpu runtime caps a buffer at `2^31 - 4` bytes; CUDA and the CPU
    /// do not.
    #[test]
    fn test_max_buffer_bytes() {
        assert_eq!(max_buffer_bytes(&cpu_device()), None);
        assert_eq!(
            max_buffer_bytes_of("dispatch<fusion<cubecl<wgpu<vulkan>>>>"),
            Some(WGPU_MAX_BUFFER_BYTES)
        );
        assert_eq!(
            max_buffer_bytes_of("dispatch<fusion<cubecl<cuda<f32>>>>"),
            None
        );
        assert_eq!(WGPU_MAX_BUFFER_BYTES, (1 << 31) - 4);
    }

    /// The performance device on wgpu is capped.
    #[cfg(all(feature = "wgpu", not(feature = "cuda")))]
    #[test]
    fn test_wgpu_device_is_capped() {
        if std::env::var_os("BURN_DEVICE").is_none() {
            let device = crate::support::testing::performance_device();
            assert_eq!(max_buffer_bytes(&device), Some(WGPU_MAX_BUFFER_BYTES));
        }
    }

    /// A `DeviceSession` derefs to, and `device` returns, the device it was
    /// opened on.
    #[test]
    fn test_derefs_to_its_device() {
        let device = DeviceSession::new(cpu_device());
        assert_eq!(&*device, &cpu_device());
        assert_eq!(device.device(), &cpu_device());
    }
}
