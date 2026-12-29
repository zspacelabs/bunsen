//! # Devices: their lifetime and their limits
//!
//! [`max_buffer_bytes`] is the largest buffer a device holds: one tensor's
//! storage, which a backend may cap below the device's memory. A tensor over
//! it (a large vocabulary's float32 token table) is stored in pieces.
//! [`is_cubecl_device`] says whether a device runs cubecl's kernels, for a
//! workaround that only they need.
//!
//! Both read the device's [`BackendStack`]: its [`DeviceRuntime`] and whether
//! burn's fusion wraps it. Fusion and the runtime come from the one account
//! burn gives of either, its backend's dispatch name
//! (`dispatch<fusion<cubecl<wgpu<spirv>>>>`). On wgpu, the graphics API
//! (Vulkan, Metal, ...) comes from the device, as the name spells only the
//! shader compiler. Code that chooses by backend (a cache's storage, a
//! test's tolerances) reads the same.
//!
//! A [`DeviceRuntime`] is one backend (`Flex`, CUDA, wgpu on Metal, ...), as
//! each has its own kernels and limits. A choice over several of them names
//! a [`BackendSet`] (the CPU backends, the wgpu ones, the GPUs), and a value
//! per backend is a [`BackendMap`]: a default, and values stated over sets,
//! where a backend takes the value of the smallest set that names it. The
//! buffer cap is one, and so are the test tolerances of `support::testing`.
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
use burn_backend::Backend;
use burn_dispatch::Dispatch;

use crate::errors::{
    BunsenErrorCategory,
    BunsenResult,
    ForeignResultExt,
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
    /// [`Sys`](crate::errors::BunsenErrorCategory::Sys), with the backend's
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

/// The backend a device runs on, under burn's wrappers (`dispatch`,
/// `fusion`, `autodiff`, `router`), as far as bunsen's choices depend on it:
/// a buffer cap, a cache's storage, a test's tolerances.
///
/// Each variant is one backend with its own kernels and limits, so its own
/// bugs. Choices made over several of them name a [`BackendSet`]
/// ([`BackendSet::CPU`], [`BackendSet::WGPU`], ...), and a value chosen per
/// backend is a [`BackendMap`].
///
/// wgpu's are by graphics API, whichever shader compiler the build uses on
/// it: Vulkan's limits are Vulkan's under SPIR-V or WGSL.
///
/// Read from a device ([`of`](Self::of)), through [`BackendStack`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DeviceRuntime {
    /// burn's `Flex` CPU backend.
    Flex,
    /// burn's `NdArray` CPU backend.
    NdArray,
    /// cubecl's CPU runtime (`cubecl<cpu>`).
    CubeCpu,
    /// cubecl's HIP runtime, `ROCm`'s GPUs (`cubecl<hip>`).
    Hip,
    /// cubecl's CUDA runtime (`cubecl<cuda>`), whose kernels run with fast
    /// math and whose matmuls may round through TF32.
    Cuda,
    /// cubecl's wgpu runtime on Vulkan: SPIR-V under burn's `vulkan`
    /// feature, WGSL under `wgpu` alone.
    WgpuVulkan,
    /// cubecl's wgpu runtime on Metal: MSL under burn's `metal` feature, WGSL
    /// under `wgpu` alone.
    WgpuMetal,
    /// cubecl's wgpu runtime on DirectX 12, compiling WGSL.
    WgpuDx12,
    /// cubecl's wgpu runtime on OpenGL, compiling WGSL.
    WgpuGl,
    /// cubecl's wgpu runtime on the browser's WebGPU, compiling WGSL.
    WgpuWebGpu,
    /// burn's `LibTorch` backend (`libtorch<..>`), on any of its devices.
    LibTorch,
    /// Anything else: a remote backend, a cubecl runtime the name does not
    /// spell as one of the above.
    Other,
}

impl DeviceRuntime {
    /// Every backend, in [`index`](Self::index) order.
    pub const ALL: [Self; 12] = [
        Self::Flex,
        Self::NdArray,
        Self::CubeCpu,
        Self::Hip,
        Self::Cuda,
        Self::WgpuVulkan,
        Self::WgpuMetal,
        Self::WgpuDx12,
        Self::WgpuGl,
        Self::WgpuWebGpu,
        Self::LibTorch,
        Self::Other,
    ];
    /// The wgpu backend a `wgsl` name [`parse`](Self::parse)s to: the graphics
    /// API cubecl's automatic choice tries first on this platform. Metal on
    /// macOS, WebGPU on the web, Vulkan elsewhere.
    pub const WGSL_PLATFORM_API: Self = if cfg!(target_family = "wasm") {
        Self::WgpuWebGpu
    } else if cfg!(target_os = "macos") {
        Self::WgpuMetal
    } else {
        Self::WgpuVulkan
    };

    /// The backend's position in [`ALL`](Self::ALL).
    pub const fn index(self) -> usize {
        self as usize
    }

    /// The set of this backend alone ([`BackendSet::single`]).
    pub const fn set(self) -> BackendSet {
        BackendSet::single(self)
    }

    /// The backend of `device` ([`BackendStack::of`]).
    pub fn of(device: &Device) -> Self {
        BackendStack::of(device).runtime
    }

    /// The backend a dispatch name spells, under its wrappers (`dispatch<`,
    /// `fusion<`, `autodiff<`, `router<`):
    ///
    /// | name | backend |
    /// |------|---------|
    /// | `flex` | [`Flex`](Self::Flex) |
    /// | `ndarray` | [`NdArray`](Self::NdArray) |
    /// | `cubecl<cpu>` | [`CubeCpu`](Self::CubeCpu) |
    /// | `cubecl<hip>` | [`Hip`](Self::Hip) |
    /// | `cubecl<cuda>` | [`Cuda`](Self::Cuda) |
    /// | `cubecl<wgpu<spirv>>` | [`WgpuVulkan`](Self::WgpuVulkan) |
    /// | `cubecl<wgpu<msl>>` | [`WgpuMetal`](Self::WgpuMetal) |
    /// | `cubecl<wgpu<wgsl>>` | [`WGSL_PLATFORM_API`](Self::WGSL_PLATFORM_API) |
    /// | `libtorch<..>` | [`LibTorch`](Self::LibTorch) |
    ///
    /// and anything else [`Other`](Self::Other).
    ///
    /// WGSL runs on every graphics API, so a `wgsl` name does not say which:
    /// it reads as the platform's first choice. [`of`](Self::of) reads the
    /// API from the device instead.
    pub fn parse(name: &str) -> Self {
        let mut parts = name
            .split('<')
            .map(|part| part.trim_end_matches('>'))
            .skip_while(|part| matches!(*part, "dispatch" | "fusion" | "autodiff" | "router"));
        match (parts.next(), parts.next(), parts.next()) {
            (Some("flex"), None, _) => Self::Flex,
            (Some("ndarray"), None, _) => Self::NdArray,
            (Some("cubecl"), Some("cpu"), _) => Self::CubeCpu,
            (Some("cubecl"), Some("hip"), _) => Self::Hip,
            (Some("cubecl"), Some("cuda"), _) => Self::Cuda,
            (Some("cubecl"), Some("wgpu"), Some("spirv")) => Self::WgpuVulkan,
            (Some("cubecl"), Some("wgpu"), Some("msl")) => Self::WgpuMetal,
            (Some("cubecl"), Some("wgpu"), Some("wgsl")) => Self::WGSL_PLATFORM_API,
            (Some("libtorch"), _, _) => Self::LibTorch,
            _ => Self::Other,
        }
    }

    /// Whether the backend runs cubecl's kernels: it is in
    /// [`BackendSet::CUBECL`].
    pub const fn is_cubecl(self) -> bool {
        BackendSet::CUBECL.contains(self)
    }

    /// The largest buffer the backend allocates, in bytes, or `None` for a
    /// backend with no cap of its own below the device's memory: wgpu's
    /// [`WGPU_MAX_BUFFER_BYTES`] on [`BackendSet::WGPU`].
    pub const fn max_buffer_bytes(self) -> Option<u64> {
        MAX_BUFFER_BYTES.get(self)
    }

    /// Whether a device of this backend can report its memory in this build
    /// ([`device_memory_bytes`]); `false` where the answer is `None` whatever
    /// the device.
    ///
    /// | backend | reports | figure |
    /// |---------|---------|--------|
    /// | [`Cuda`](Self::Cuda), [`Hip`](Self::Hip) | always | the device's total memory |
    /// | [`CubeCpu`](Self::CubeCpu) | always | the system's memory |
    /// | [`Flex`](Self::Flex), [`NdArray`](Self::NdArray) | with `std` | Linux's `MemTotal` |
    /// | [`WgpuVulkan`](Self::WgpuVulkan) | with bunsen's `vulkan` | the largest device-local heap |
    /// | [`WgpuMetal`](Self::WgpuMetal) | with bunsen's `metal`, on macOS | the recommended working set |
    /// | [`WgpuDx12`](Self::WgpuDx12), [`WgpuGl`](Self::WgpuGl), [`WgpuWebGpu`](Self::WgpuWebGpu) | never | |
    /// | [`LibTorch`](Self::LibTorch), [`Other`](Self::Other) | never | |
    ///
    /// cubecl's wgpu runtime reads a capacity only where it compiles to the
    /// graphics API's own shader language: SPIR-V on Vulkan, which burn's
    /// `vulkan` feature builds, and MSL on Metal, which its `metal` feature
    /// builds (macOS only). WGSL, the one compiler of bunsen's `wgpu` feature
    /// alone and the one of every other API, states none. The runtime's
    /// compilers are burn's features, unified across the build, so a build
    /// that turns on burn's `vulkan` or `metal` only through another crate,
    /// without bunsen's, reads as one without them.
    pub const fn reports_memory(self) -> bool {
        match self {
            Self::Cuda | Self::Hip | Self::CubeCpu => true,
            Self::Flex | Self::NdArray => cfg!(feature = "std"),
            Self::WgpuVulkan => cfg!(feature = "vulkan"),
            Self::WgpuMetal => cfg!(all(feature = "metal", target_os = "macos")),
            Self::WgpuDx12 | Self::WgpuGl | Self::WgpuWebGpu | Self::LibTorch | Self::Other => {
                false
            }
        }
    }
}

/// The buffer cap of each backend ([`DeviceRuntime::max_buffer_bytes`]).
const MAX_BUFFER_BYTES: BackendMap<Option<u64>> =
    BackendMap::new(None).with(BackendSet::WGPU, Some(WGPU_MAX_BUFFER_BYTES));

/// A set of [`DeviceRuntime`]s: the backends a limit or a tolerance is
/// stated over.
///
/// The named sets are the groups bunsen states choices over; a
/// [`DeviceRuntime`] converts into the set of itself. Every operation is a
/// `const fn`, so a set (and a [`BackendMap`] written with one) can be a
/// `const`.
///
/// ```rust
/// use bunsen::burner::device::{
///     BackendSet,
///     DeviceRuntime,
/// };
///
/// assert!(BackendSet::GPU.contains(DeviceRuntime::Cuda));
/// assert!(!BackendSet::GPU.contains(DeviceRuntime::CubeCpu));
/// assert_eq!(BackendSet::CPU.union(BackendSet::GPU).len(), 10);
/// assert_eq!(
///     BackendSet::from(DeviceRuntime::Hip),
///     BackendSet::single(DeviceRuntime::Hip)
/// );
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct BackendSet {
    /// Bit `i` holds `DeviceRuntime::ALL[i]`.
    bits: u16,
}

impl BackendSet {
    /// Every backend.
    pub const ALL: Self = Self::of(&DeviceRuntime::ALL);
    /// The CPU backends: [`Flex`](DeviceRuntime::Flex),
    /// [`NdArray`](DeviceRuntime::NdArray) and
    /// [`CubeCpu`](DeviceRuntime::CubeCpu).
    pub const CPU: Self = Self::of(&[
        DeviceRuntime::Flex,
        DeviceRuntime::NdArray,
        DeviceRuntime::CubeCpu,
    ]);
    /// Every backend that runs cubecl's kernels:
    /// [`CubeCpu`](DeviceRuntime::CubeCpu) and the [`GPU`](Self::GPU)
    /// backends.
    pub const CUBECL: Self = Self::single(DeviceRuntime::CubeCpu).union(Self::GPU);
    /// No backend.
    pub const EMPTY: Self = Self { bits: 0 };
    /// The GPU backends: [`Hip`](DeviceRuntime::Hip),
    /// [`Cuda`](DeviceRuntime::Cuda) and [`WGPU`](Self::WGPU).
    pub const GPU: Self = Self::of(&[DeviceRuntime::Hip, DeviceRuntime::Cuda]).union(Self::WGPU);
    /// cubecl's wgpu runtime, on each graphics API:
    /// [`WgpuVulkan`](DeviceRuntime::WgpuVulkan),
    /// [`WgpuMetal`](DeviceRuntime::WgpuMetal),
    /// [`WgpuDx12`](DeviceRuntime::WgpuDx12),
    /// [`WgpuGl`](DeviceRuntime::WgpuGl) and
    /// [`WgpuWebGpu`](DeviceRuntime::WgpuWebGpu).
    pub const WGPU: Self = Self::of(&[
        DeviceRuntime::WgpuVulkan,
        DeviceRuntime::WgpuMetal,
        DeviceRuntime::WgpuDx12,
        DeviceRuntime::WgpuGl,
        DeviceRuntime::WgpuWebGpu,
    ]);

    /// The set of `backends`.
    pub const fn of(backends: &[DeviceRuntime]) -> Self {
        let mut set = Self::EMPTY;
        let mut i = 0;
        while i < backends.len() {
            set = set.union(Self::single(backends[i]));
            i += 1;
        }
        set
    }

    /// The set of `backend` alone.
    pub const fn single(backend: DeviceRuntime) -> Self {
        Self {
            bits: 1 << backend.index(),
        }
    }

    /// The backends in either set.
    pub const fn union(
        self,
        other: Self,
    ) -> Self {
        Self {
            bits: self.bits | other.bits,
        }
    }

    /// Whether `backend` is in the set.
    pub const fn contains(
        self,
        backend: DeviceRuntime,
    ) -> bool {
        self.bits & Self::single(backend).bits != 0
    }

    /// The number of backends in the set.
    pub const fn len(self) -> usize {
        self.bits.count_ones() as usize
    }

    /// Whether the set has no backend.
    pub const fn is_empty(self) -> bool {
        self.bits == 0
    }

    /// The backends in the set, in [`DeviceRuntime::index`] order.
    pub fn iter(self) -> impl Iterator<Item = DeviceRuntime> {
        DeviceRuntime::ALL
            .into_iter()
            .filter(move |&backend| self.contains(backend))
    }
}

impl From<DeviceRuntime> for BackendSet {
    fn from(backend: DeviceRuntime) -> Self {
        Self::single(backend)
    }
}

impl core::fmt::Debug for BackendSet {
    fn fmt(
        &self,
        f: &mut core::fmt::Formatter<'_>,
    ) -> core::fmt::Result {
        f.debug_set().entries(self.iter()).finish()
    }
}

/// A value per [`DeviceRuntime`]: a default, and values stated over
/// [`BackendSet`]s.
///
/// [`with`](Self::with) states a value over a set. A backend named by more
/// than one set takes the value of the smallest of them, whatever the order
/// they were written in: a value for [`Cuda`](DeviceRuntime::Cuda) alone
/// beats one for [`GPU`](BackendSet::GPU), which beats one for
/// [`ALL`](BackendSet::ALL). Two different sets of the same size that both
/// name a backend are refused, as neither is more specific; writing the same
/// set again replaces its value. A backend no set names takes the default.
///
/// Every operation is a `const fn`, so a map can be a `const`, and a refused
/// write then fails the build.
///
/// ```rust
/// use bunsen::burner::device::{
///     BackendMap,
///     BackendSet,
///     DeviceRuntime,
/// };
///
/// const CAP: BackendMap<u32> = BackendMap::new(1)
///     .with(DeviceRuntime::Cuda.set(), 3)
///     .with(BackendSet::GPU, 2);
///
/// assert_eq!(CAP.get(DeviceRuntime::Flex), 1);
/// assert_eq!(CAP.get(DeviceRuntime::WgpuMetal), 2);
/// assert_eq!(CAP.get(DeviceRuntime::Cuda), 3);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BackendMap<T: Copy> {
    /// The value of a backend no set names.
    default: T,

    /// Each backend's value, with the set that stated it, by
    /// [`DeviceRuntime::index`].
    slots: [Option<(T, BackendSet)>; DeviceRuntime::ALL.len()],
}

impl<T: Copy> BackendMap<T> {
    /// `default` on every backend.
    pub const fn new(default: T) -> Self {
        Self {
            default,
            slots: [None; DeviceRuntime::ALL.len()],
        }
    }

    /// The same, but `value` on each backend of `set` that no smaller set
    /// names.
    ///
    /// # Panics
    ///
    /// When a different set of the same size already names a backend of
    /// `set` (at compile time, in a `const`).
    pub const fn with(
        mut self,
        set: BackendSet,
        value: T,
    ) -> Self {
        let mut i = 0;
        while i < self.slots.len() {
            if set.contains(DeviceRuntime::ALL[i]) {
                let write = match self.slots[i] {
                    None => true,
                    Some((_, held)) => {
                        if held.bits == set.bits || set.len() < held.len() {
                            true
                        } else if set.len() == held.len() {
                            panic!(
                                "BackendMap::with: two different backend sets of the same size \
                                 both name a backend; neither is more specific"
                            )
                        } else {
                            false
                        }
                    }
                };
                if write {
                    self.slots[i] = Some((value, set));
                }
            }
            i += 1;
        }
        self
    }

    /// The value on `backend`: that of the smallest set naming it, or the
    /// default.
    pub const fn get(
        &self,
        backend: DeviceRuntime,
    ) -> T {
        match self.slots[backend.index()] {
            Some((value, _)) => value,
            None => self.default,
        }
    }

    /// The value on a backend no set names.
    pub const fn default_value(&self) -> T {
        self.default
    }
}

/// What a device runs on, read from its dispatch backend's name, which
/// spells out the backend stack: `dispatch<fusion<cubecl<wgpu<msl>>>>`,
/// `dispatch<cubecl<cuda>>`, `dispatch<flex>`.
///
/// burn has no query for whether fusion is on: it is a compile-time feature
/// of burn's, unified across the build, which bunsen's own features can't
/// see. The name is the one runtime account of it.
///
/// The name spells wgpu's shader compiler, not its graphics API: burn's
/// `wgpu` feature compiles WGSL on Vulkan and Metal alike. So
/// [`of`](Self::of) reads a wgpu device's API from the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BackendStack {
    /// burn's fusion wraps the backend.
    pub fused: bool,

    /// The backend under the wrappers.
    pub runtime: DeviceRuntime,
}

impl BackendStack {
    /// The stack of `device`'s backend.
    ///
    /// On wgpu, the graphics API is the one the device names, or for a device
    /// that leaves it to cubecl (`WgpuBackend::Auto`), the one cubecl's
    /// automatic choice settles on: the API its runtime comes up on. A build
    /// without bunsen's `wgpu`, `vulkan` or `metal` feature can't see the
    /// device's, and reads it as [`parse`](Self::parse) does.
    pub fn of(device: &Device) -> Self {
        let mut stack = Self::parse(&Dispatch::name(device.as_dispatch()));
        if BackendSet::WGPU.contains(stack.runtime)
            && let Some(runtime) = wgpu_api_of(device)
        {
            stack.runtime = runtime;
        }
        stack
    }

    /// The stack a backend's dispatch name spells: fused when it holds
    /// `fusion<`; its backend as [`DeviceRuntime::parse`].
    pub fn parse(name: &str) -> Self {
        Self {
            fused: name.contains("fusion<"),
            runtime: DeviceRuntime::parse(name),
        }
    }
}

/// The wgpu backend of `device`'s graphics API, or `None` for a device that is
/// not wgpu's.
#[cfg(all(
    feature = "std",
    any(feature = "metal", feature = "vulkan", feature = "wgpu")
))]
fn wgpu_api_of(device: &Device) -> Option<DeviceRuntime> {
    use std::sync::OnceLock;

    use burn::backend::wgpu::{
        WgpuBackend,
        graphics::{
            AutoGraphicsApi,
            GraphicsApi,
        },
        wgpu::Backend,
    };
    use burn_dispatch::{
        DispatchDevice,
        devices::CubeDevice,
    };

    /// The API cubecl's automatic choice settles on. It asks the drivers for
    /// their adapters, and the answer holds for the process.
    static AUTO: OnceLock<Backend> = OnceLock::new();

    let DispatchDevice::Cube(CubeDevice::Wgpu(wgpu_device)) = device.as_dispatch() else {
        return None;
    };
    let api = match wgpu_device.backend {
        WgpuBackend::Auto => *AUTO.get_or_init(AutoGraphicsApi::backend),
        WgpuBackend::Vulkan => Backend::Vulkan,
        WgpuBackend::Metal => Backend::Metal,
        WgpuBackend::Dx12 => Backend::Dx12,
        WgpuBackend::Gl => Backend::Gl,
        WgpuBackend::WebGpu => Backend::BrowserWebGpu,
    };
    Some(match api {
        Backend::Vulkan => DeviceRuntime::WgpuVulkan,
        Backend::Metal => DeviceRuntime::WgpuMetal,
        Backend::Dx12 => DeviceRuntime::WgpuDx12,
        Backend::Gl => DeviceRuntime::WgpuGl,
        Backend::BrowserWebGpu => DeviceRuntime::WgpuWebGpu,
        Backend::Noop => DeviceRuntime::Other,
    })
}

/// No wgpu device's API is visible to this build.
#[cfg(not(all(
    feature = "std",
    any(feature = "metal", feature = "vulkan", feature = "wgpu")
)))]
fn wgpu_api_of(device: &Device) -> Option<DeviceRuntime> {
    let _ = device;
    None
}

/// The largest buffer `device`'s backend allocates, in bytes, or `None` for
/// a backend with no cap of its own below the device's memory.
///
/// cubecl's wgpu runtime ([`BackendSet::WGPU`]) allocates no buffer over
/// [`WGPU_MAX_BUFFER_BYTES`]: past it, the allocation itself fails, not only
/// the binding. CUDA, HIP and the CPU backends have no such cap
/// ([`DeviceRuntime::max_buffer_bytes`]).
pub fn max_buffer_bytes(device: &Device) -> Option<u64> {
    DeviceRuntime::of(device).max_buffer_bytes()
}

/// wgpu's `max_storage_buffer_binding_size` on the adapters bunsen runs on,
/// `2^31 - 4`: the largest buffer its runtime allocates.
pub const WGPU_MAX_BUFFER_BYTES: u64 = 2_147_483_644;

/// Whether `device` runs cubecl's kernels ([`BackendSet::CUBECL`]: CUDA,
/// HIP, wgpu, cubecl's CPU runtime), by its [`DeviceRuntime`]; burn's own
/// CPU backends' are their own.
pub fn is_cubecl_device(device: &Device) -> bool {
    DeviceRuntime::of(device).is_cubecl()
}

/// The bytes `device` holds for a workload, or `None` where nothing reports
/// a figure: what a tool sizes the models it chooses against.
///
/// A cubecl device's is its runtime's `memory.max_memory()` (Vulkan's
/// largest device-local heap, CUDA's total memory, Metal's recommended
/// working set). A CPU backend's ([`BackendSet::CPU`]) is the system's
/// memory (Linux's `MemTotal`), which it works in.
///
/// Reading a cubecl device's memory opens its client, which a run that uses
/// the device opens anyway (cubecl keeps one per device), but a command that
/// stops before it (`--model list`) would open only to ask. A wgpu device in
/// a build where no graphics API reports memory
/// ([`DeviceRuntime::reports_memory`]: bunsen's `wgpu` without `vulkan` or
/// `metal`) is `None` without opening it.
pub fn device_memory_bytes(device: &Device) -> Option<u64> {
    #[cfg(any(
        feature = "cuda",
        feature = "metal",
        feature = "vulkan",
        feature = "wgpu"
    ))]
    {
        use burn_dispatch::{
            DispatchDevice,
            devices::CubeDevice,
        };

        // A build whose only backend is a cube runtime (`metal` alone) has no
        // other dispatch variant, so the pattern is irrefutable there.
        #[allow(irrefutable_let_patterns)]
        if let DispatchDevice::Cube(cube) = device.as_dispatch() {
            if matches!(cube, CubeDevice::Wgpu(_))
                && !BackendSet::WGPU.iter().any(DeviceRuntime::reports_memory)
            {
                return None;
            }
            return cube.client().properties().memory.max_memory();
        }
    }
    // A CPU backend by its runtime: their dispatch variants exist only in a
    // build with the burn feature that names each.
    #[cfg(feature = "std")]
    if BackendSet::CPU.contains(DeviceRuntime::of(device)) {
        return std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|info| meminfo_total_bytes(&info));
    }
    let _ = device;
    None
}

/// `MemTotal` of a `/proc/meminfo`, in bytes.
#[cfg(feature = "std")]
fn meminfo_total_bytes(info: &str) -> Option<u64> {
    let line = info.lines().find(|l| l.starts_with("MemTotal:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib * 1024)
}

/// Waits for `device` to finish its queued work.
fn sync(device: &Device) -> BunsenResult<()> {
    device.sync().or_category(
        BunsenErrorCategory::Sys,
        "the device failed to finish its queued work",
    )
}

#[cfg(test)]
mod tests {
    use alloc::{
        format,
        vec::Vec,
    };

    use burn::tensor::Tensor;
    use serial_test::serial;

    use super::*;
    use crate::support::testing::{
        cpu_device,
        guarded_performance_device,
    };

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
    fn test_device_memory_bytes() {
        let info = "MemTotal:       263842512 kB\nMemFree:         1234 kB\n";
        assert_eq!(meminfo_total_bytes(info), Some(263_842_512 * 1024));
        assert_eq!(meminfo_total_bytes("MemFree: 1 kB\n"), None);
        // The CPU's is the system's memory: some, on a machine that runs tests.
        if std::path::Path::new("/proc/meminfo").exists() {
            assert!(device_memory_bytes(&cpu_device()).is_some_and(|b| b > 1 << 30));
        }
    }

    /// Backend names as burn 0.22.1's dispatch spells them (the CPU
    /// backends; each cubecl runtime, and wgpu's three compilers, `wgsl` as
    /// the platform's first API; `LibTorch` on
    /// each of its devices), bare, fused and under autodiff, with the stack
    /// each is, whether it runs cubecl's kernels, and its buffer cap. A name
    /// burn does not spell is `Other`.
    const BACKEND_NAMES: &[(&str, bool, DeviceRuntime, bool, Option<u64>)] = {
        use DeviceRuntime::*;
        const CAP: Option<u64> = Some(WGPU_MAX_BUFFER_BYTES);
        &[
            ("flex", false, Flex, false, None),
            ("dispatch<flex>", false, Flex, false, None),
            ("dispatch<autodiff<flex>>", false, Flex, false, None),
            ("dispatch<ndarray>", false, NdArray, false, None),
            ("dispatch<autodiff<ndarray>>", false, NdArray, false, None),
            ("dispatch<cubecl<cpu>>", false, CubeCpu, true, None),
            ("dispatch<fusion<cubecl<cpu>>>", true, CubeCpu, true, None),
            ("dispatch<cubecl<hip>>", false, Hip, true, None),
            ("dispatch<fusion<cubecl<hip>>>", true, Hip, true, None),
            ("dispatch<cubecl<cuda>>", false, Cuda, true, None),
            ("dispatch<fusion<cubecl<cuda>>>", true, Cuda, true, None),
            (
                "dispatch<autodiff<fusion<cubecl<cuda>>>>",
                true,
                Cuda,
                true,
                None,
            ),
            (
                "dispatch<cubecl<wgpu<spirv>>>",
                false,
                WgpuVulkan,
                true,
                CAP,
            ),
            (
                "dispatch<fusion<cubecl<wgpu<spirv>>>>",
                true,
                WgpuVulkan,
                true,
                CAP,
            ),
            (
                "dispatch<autodiff<fusion<cubecl<wgpu<spirv>>>>>",
                true,
                WgpuVulkan,
                true,
                CAP,
            ),
            ("dispatch<cubecl<wgpu<msl>>>", false, WgpuMetal, true, CAP),
            (
                "dispatch<fusion<cubecl<wgpu<msl>>>>",
                true,
                WgpuMetal,
                true,
                CAP,
            ),
            (
                "dispatch<cubecl<wgpu<wgsl>>>",
                false,
                DeviceRuntime::WGSL_PLATFORM_API,
                true,
                CAP,
            ),
            (
                "dispatch<fusion<cubecl<wgpu<wgsl>>>>",
                true,
                DeviceRuntime::WGSL_PLATFORM_API,
                true,
                CAP,
            ),
            ("dispatch<libtorch<cpu>>", false, LibTorch, false, None),
            ("dispatch<libtorch<cuda>>", false, LibTorch, false, None),
            ("dispatch<libtorch<metal>>", false, LibTorch, false, None),
            ("dispatch<libtorch<vulkan>>", false, LibTorch, false, None),
            (
                "dispatch<router<remote-ws://host>>",
                false,
                Other,
                false,
                None,
            ),
            ("dispatch<cubecl<wgpu<glsl>>>", false, Other, false, None),
            ("dispatch<tch>", false, Other, false, None),
        ]
    };

    /// Each backend name parses to its stack, and the backend answers the
    /// device queries for it.
    #[test]
    fn test_backend_names_parse() {
        for &(name, fused, runtime, cubecl, cap) in BACKEND_NAMES {
            assert_eq!(
                BackendStack::parse(name),
                BackendStack { fused, runtime },
                "{name}"
            );
            assert_eq!(DeviceRuntime::parse(name), runtime, "{name}");
            assert_eq!(runtime.is_cubecl(), cubecl, "{name}");
            assert_eq!(runtime.max_buffer_bytes(), cap, "{name}");
        }
    }

    /// `ALL` lists every backend once, at its index.
    #[test]
    fn test_all_backends_by_index() {
        for (i, backend) in DeviceRuntime::ALL.into_iter().enumerate() {
            assert_eq!(backend.index(), i, "{backend:?}");
            assert_eq!(backend.set(), BackendSet::single(backend));
            assert_eq!(BackendSet::from(backend).len(), 1);
        }
        assert_eq!(BackendSet::ALL.len(), DeviceRuntime::ALL.len());
    }

    /// Each named set holds exactly its backends.
    #[test]
    fn test_named_sets() {
        use DeviceRuntime::*;
        let members = |set: BackendSet| set.iter().collect::<Vec<_>>();
        assert_eq!(members(BackendSet::CPU), [Flex, NdArray, CubeCpu]);
        let wgpu = [WgpuVulkan, WgpuMetal, WgpuDx12, WgpuGl, WgpuWebGpu];
        assert_eq!(members(BackendSet::WGPU), wgpu);
        assert_eq!(members(BackendSet::GPU), [&[Hip, Cuda][..], &wgpu].concat());
        assert_eq!(
            members(BackendSet::CUBECL),
            [&[CubeCpu, Hip, Cuda][..], &wgpu].concat()
        );
        assert!(BackendSet::WGPU.contains(DeviceRuntime::WGSL_PLATFORM_API));
        assert_eq!(members(BackendSet::ALL), DeviceRuntime::ALL);
        assert!(BackendSet::EMPTY.is_empty());
        assert_eq!(BackendSet::of(&[Cuda, Cuda]), Cuda.set());
        assert_eq!(
            BackendSet::CPU.union(BackendSet::GPU).len(),
            BackendSet::CPU.len() + BackendSet::GPU.len()
        );
        assert_eq!(format!("{:?}", BackendSet::CPU), "{Flex, NdArray, CubeCpu}");
    }

    /// A backend takes the value of the smallest set naming it, in either
    /// write order; one no set names takes the default.
    #[test]
    fn test_backend_map_smallest_set_wins() {
        use DeviceRuntime::*;
        let narrow_first = BackendMap::new(0)
            .with(Cuda.set(), 1)
            .with(BackendSet::GPU, 2)
            .with(BackendSet::ALL, 3);
        let wide_first = BackendMap::new(0)
            .with(BackendSet::ALL, 3)
            .with(BackendSet::GPU, 2)
            .with(Cuda.set(), 1);
        for map in [narrow_first, wide_first] {
            assert_eq!(map.get(Cuda), 1);
            assert_eq!(map.get(Hip), 2);
            assert_eq!(map.get(WgpuMetal), 2);
            assert_eq!(map.get(Flex), 3);
            assert_eq!(map.get(Other), 3);
            assert_eq!(map.default_value(), 0);
        }
        assert_eq!(narrow_first, wide_first);
        let partial = BackendMap::new(0).with(BackendSet::WGPU, 5);
        assert_eq!(partial.get(WgpuDx12), 5);
        assert_eq!(partial.get(Cuda), 0);
    }

    /// Writing the same set again replaces its value; a disjoint set of the
    /// same size is no conflict.
    #[test]
    fn test_backend_map_rewrite_replaces() {
        use DeviceRuntime::*;
        let map = BackendMap::new(0)
            .with(BackendSet::CPU, 1)
            .with(BackendSet::WGPU, 2)
            .with(BackendSet::CPU, 4);
        assert_eq!(map.get(NdArray), 4);
        assert_eq!(map.get(WgpuVulkan), 2);
        assert_eq!(map.get(Cuda), 0);
    }

    /// Two different sets of the same size naming one backend are refused.
    #[test]
    #[should_panic(expected = "two different backend sets of the same size")]
    fn test_backend_map_refuses_equal_size_overlap() {
        use DeviceRuntime::*;
        let _ = BackendMap::new(0)
            .with(BackendSet::of(&[Flex, Cuda]), 1)
            .with(BackendSet::of(&[Flex, Hip]), 2);
    }

    /// The CPU device is the `Flex` backend, unfused.
    #[test]
    fn test_backend_stack_of_the_cpu() {
        assert_eq!(
            BackendStack::of(&cpu_device()),
            BackendStack {
                fused: false,
                runtime: DeviceRuntime::Flex
            }
        );
        assert_eq!(DeviceRuntime::of(&cpu_device()), DeviceRuntime::Flex);
    }

    /// The device this test runs on reports a backend name the parser
    /// understands: a cubecl device's names its runtime.
    #[test]
    #[serial]
    fn test_backend_stack_reads_the_device() {
        let (device, _memory) = guarded_performance_device();
        let name = Dispatch::name(device.as_dispatch());
        let stack = BackendStack::of(&device);
        println!("backend {name}: {stack:?}");
        assert_eq!(stack.fused, name.contains("fusion<"), "{name}");
        assert_eq!(
            stack.runtime.is_cubecl(),
            name.contains("cubecl<"),
            "{name}"
        );
    }

    #[test]
    fn test_max_buffer_bytes() {
        assert_eq!(max_buffer_bytes(&cpu_device()), None);
        assert_eq!(WGPU_MAX_BUFFER_BYTES, (1 << 31) - 4);
    }

    #[test]
    fn test_is_cubecl_device() {
        assert!(!is_cubecl_device(&cpu_device()));
    }

    /// Which backends report memory: cubecl's CUDA, HIP and CPU runtimes
    /// always, the CPU backends with `std`, wgpu on Vulkan and Metal only
    /// with the compiler that reads it, and nothing else.
    #[test]
    fn test_reports_memory() {
        use DeviceRuntime::*;
        let expected = [
            (Flex, cfg!(feature = "std")),
            (NdArray, cfg!(feature = "std")),
            (CubeCpu, true),
            (Hip, true),
            (Cuda, true),
            (WgpuVulkan, cfg!(feature = "vulkan")),
            (WgpuMetal, cfg!(all(feature = "metal", target_os = "macos"))),
            (WgpuDx12, false),
            (WgpuGl, false),
            (WgpuWebGpu, false),
            (LibTorch, false),
            (Other, false),
        ];
        assert_eq!(expected.len(), DeviceRuntime::ALL.len());
        for (runtime, reports) in expected {
            assert_eq!(runtime.reports_memory(), reports, "{runtime:?}");
        }
    }

    /// The performance device's memory is what its cubecl client reports,
    /// whether or not [`device_memory_bytes`] opened the client to read it;
    /// a backend that does not report memory reports none.
    #[test]
    #[serial]
    fn test_device_memory_bytes_agrees_with_the_client() {
        let (device, _memory) = guarded_performance_device();
        let bytes = device_memory_bytes(&device);
        let runtime = DeviceRuntime::of(&device);
        println!("{runtime:?}: {bytes:?}");
        #[cfg(any(
            feature = "cuda",
            feature = "metal",
            feature = "vulkan",
            feature = "wgpu"
        ))]
        {
            use burn_dispatch::DispatchDevice;

            #[allow(irrefutable_let_patterns)]
            if let DispatchDevice::Cube(cube) = device.as_dispatch() {
                assert_eq!(
                    bytes,
                    cube.client().properties().memory.max_memory(),
                    "{runtime:?}"
                );
            }
        }
        if !runtime.reports_memory() {
            assert_eq!(bytes, None, "{runtime:?}");
        }
    }

    /// The performance device on wgpu (Vulkan, on Linux) reads as its graphics
    /// API, whichever compiler the build uses there.
    #[cfg(all(feature = "wgpu", not(feature = "cuda"), target_os = "linux"))]
    #[test]
    #[serial]
    fn test_wgpu_device_reads_its_api() {
        if std::env::var_os("BURN_DEVICE").is_none() {
            let (device, _memory) = guarded_performance_device();
            assert_eq!(DeviceRuntime::of(&device), DeviceRuntime::WgpuVulkan);
        }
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
