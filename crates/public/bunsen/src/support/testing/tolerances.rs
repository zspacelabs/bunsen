//! Named tolerances, resolved per backend.

use burn::tensor::{
    Device,
    Tolerance,
};

/// The backend family a test device runs on, as far as tolerances care.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TestBackend {
    /// A CPU backend: `Flex`, `NdArray`.
    Cpu,
    /// cubecl's wgpu runtime: WebGPU, Vulkan, Metal.
    Wgpu,
    /// cubecl's CUDA runtime, whose kernels run with fast math and whose
    /// matmuls may round through TF32.
    Cuda,
    /// Anything else.
    Other,
}

impl TestBackend {
    /// Every family.
    pub const ALL: [Self; 4] = [Self::Cpu, Self::Wgpu, Self::Cuda, Self::Other];

    /// The family of `device`'s backend, from burn's name for it.
    pub fn of(device: &Device) -> Self {
        use burn::backend::{
            Backend,
            Dispatch,
        };
        Self::parse(&Dispatch::name(device.as_dispatch()))
    }

    fn parse(name: &str) -> Self {
        if name.contains("cubecl<cuda") {
            Self::Cuda
        } else if name.contains("cubecl<wgpu") {
            Self::Wgpu
        } else if name.contains("flex") || name.contains("ndarray") {
            Self::Cpu
        } else {
            Self::Other
        }
    }

    const fn index(self) -> usize {
        match self {
            Self::Cpu => 0,
            Self::Wgpu => 1,
            Self::Cuda => 2,
            Self::Other => 3,
        }
    }
}

/// A tolerance that may resolve per device: a [`Tolerance`] is the same on
/// every device, a [`NamedTolerance`] has per-backend values.
///
/// The tensor assertions ([`assert_tensors_close`](super::assert_tensors_close)
/// and its siblings) take either, and resolve it on the tensor's device.
pub trait DeviceTolerance {
    /// The tolerance for a comparison on `device`.
    fn on(
        &self,
        device: &Device,
    ) -> Tolerance<f32>;
}

impl DeviceTolerance for Tolerance<f32> {
    fn on(
        &self,
        _device: &Device,
    ) -> Tolerance<f32> {
        *self
    }
}

impl<T: DeviceTolerance + ?Sized> DeviceTolerance for &T {
    fn on(
        &self,
        device: &Device,
    ) -> Tolerance<f32> {
        (**self).on(device)
    }
}

/// A tolerance with a name, a reason in its doc, and a value per backend:
/// one value everywhere unless an override names a backend.
///
/// The overrides are how a test says "this tight on the backends that hold
/// it, looser where the backend's arithmetic differs" (CUDA's TF32
/// matmuls), instead of keeping a list of expected failures.
#[derive(Clone, Copy, Debug)]
pub struct NamedTolerance {
    /// What the tolerance is for, in a failure message or a doc.
    pub name: &'static str,
    /// `(relative, absolute)`, on every backend without an override.
    pub rel_abs: (f64, f64),
    overrides: [Option<(f64, f64)>; 4],
}

impl NamedTolerance {
    /// `relative` and `absolute` on every backend (burn's
    /// [`Tolerance::rel_abs`]).
    pub const fn new(
        name: &'static str,
        relative: f64,
        absolute: f64,
    ) -> Self {
        Self {
            name,
            rel_abs: (relative, absolute),
            overrides: [None; 4],
        }
    }

    /// The same, but `relative` and `absolute` on `backend`.
    pub const fn on_backend(
        mut self,
        backend: TestBackend,
        relative: f64,
        absolute: f64,
    ) -> Self {
        self.overrides[backend.index()] = Some((relative, absolute));
        self
    }

    /// The `(relative, absolute)` pair on `backend`.
    pub const fn rel_abs_on(
        &self,
        backend: TestBackend,
    ) -> (f64, f64) {
        match self.overrides[backend.index()] {
            Some(pair) => pair,
            None => self.rel_abs,
        }
    }

    /// The tolerance on `backend`.
    pub fn for_backend(
        &self,
        backend: TestBackend,
    ) -> Tolerance<f32> {
        let (relative, absolute) = self.rel_abs_on(backend);
        Tolerance::rel_abs(relative, absolute)
    }
}

impl DeviceTolerance for NamedTolerance {
    fn on(
        &self,
        device: &Device,
    ) -> Tolerance<f32> {
        self.for_backend(TestBackend::of(device))
    }
}

/// A largest allowed measurement (an error, a gap, a margin) with a name, a
/// reason in its doc, and a value per backend: one value everywhere unless
/// an override names a backend.
///
/// The scalar counterpart of [`NamedTolerance`], for a check that reduces
/// its comparison to one number first (a maximum gap, a relative RMS, a
/// near-tie margin), and for the same reason: a bound tight where the
/// backend holds it and looser where its arithmetic differs, instead of a
/// list of expected failures.
#[derive(Clone, Copy, Debug)]
pub struct NamedBound {
    /// What the bound is for, in a failure message or a doc.
    pub name: &'static str,
    /// The value on every backend without an override.
    pub value: f64,
    overrides: [Option<f64>; 4],
}

impl NamedBound {
    /// `value` on every backend.
    pub const fn new(
        name: &'static str,
        value: f64,
    ) -> Self {
        Self {
            name,
            value,
            overrides: [None; 4],
        }
    }

    /// The same, but `value` on `backend`.
    pub const fn on_backend(
        mut self,
        backend: TestBackend,
        value: f64,
    ) -> Self {
        self.overrides[backend.index()] = Some(value);
        self
    }

    /// The value on `backend`.
    pub const fn value_on(
        &self,
        backend: TestBackend,
    ) -> f64 {
        match self.overrides[backend.index()] {
            Some(value) => value,
            None => self.value,
        }
    }

    /// The value on `device`'s backend.
    pub fn on(
        &self,
        device: &Device,
    ) -> f64 {
        self.value_on(TestBackend::of(device))
    }

    /// Asserts `measured` is at most the bound on `device`'s backend.
    ///
    /// With [`TOLERANCE_REPORT_ENV`](super::TOLERANCE_REPORT_ENV) set, the
    /// check goes into the tolerance report, at the caller's location.
    ///
    /// # Panics
    ///
    /// When it is over (or NaN); the message names `what`, the measurement,
    /// the bound and the backend.
    #[track_caller]
    pub fn assert_holds(
        &self,
        what: &str,
        measured: f64,
        device: &Device,
    ) {
        let backend = TestBackend::of(device);
        let bound = self.value_on(backend);
        #[cfg(feature = "std")]
        super::tolerance_report::record_bound(device, self.name, bound, measured);
        assert!(
            measured <= bound,
            "{what}: {measured:e} is over {} on {backend:?} ({bound:e})",
            self.name,
        );
    }
}

/// burn's `Tolerance::default()` (`balanced`): relative `0.5%`, absolute
/// `1e-5`, the model tests' tolerance and the CUDA fallback of the tight ones.
const BALANCED: (f64, f64) = (0.005, 1e-5);

/// Bit-identical: values only uploaded, copied, sliced or rearranged, never
/// computed. The same on every backend.
pub const IDENTICAL: NamedTolerance = NamedTolerance::new("identical", 0.0, 0.0);

/// The same `f32` arithmetic up to rounding: relative and absolute `1e-6`.
/// CUDA, whose fast math and TF32 matmuls round differently, gets burn's
/// default.
pub const ROUNDING: NamedTolerance = NamedTolerance::new("rounding", 1e-6, 1e-6).on_backend(
    TestBackend::Cuda,
    BALANCED.0,
    BALANCED.1,
);

/// Two orders of one computation on one device (chunked against whole,
/// cached against uncached): relative `1e-4`, absolute `1e-5`. CUDA, whose
/// TF32 matmuls round the two orders apart by up to about `1e-4`, gets
/// relative `5e-3` and absolute `1e-3`.
pub const REORDER: NamedTolerance =
    NamedTolerance::new("reorder", 1e-4, 1e-5).on_backend(TestBackend::Cuda, 5e-3, 1e-3);

/// A toy's run against its float64 reference, stored as float32: relative
/// `1e-3`, absolute `1e-4`, the tolerance of
/// [`assert_io_close`](super::assert_io_close). CUDA, whose TF32 matmuls keep
/// 10 bits of significand, lands a toy's unit-scale outputs up to about
/// `7.4e-3` from the reference (measured over every toy through
/// [`TOLERANCE_REPORT_ENV`](super::TOLERANCE_REPORT_ENV)), and gets relative
/// `1e-2` and absolute `2e-2`.
pub const TOY: NamedTolerance =
    NamedTolerance::new("toy", 1e-3, 1e-4).on_backend(TestBackend::Cuda, 1e-2, 2e-2);

#[cfg(test)]
mod tests {
    use alloc::format;

    use super::*;
    use crate::support::testing::{
        cpu_device,
        performance_device,
    };

    /// The CPU device is `Cpu`; a backend name is `Cuda` or `Wgpu` by the
    /// backend inside it, and `Other` otherwise.
    #[test]
    fn test_backend_of_a_name() {
        assert_eq!(TestBackend::of(&cpu_device()), TestBackend::Cpu);
        assert_eq!(
            TestBackend::parse("dispatch<fusion<cubecl<cuda<f32>>>>"),
            TestBackend::Cuda
        );
        assert_eq!(
            TestBackend::parse("dispatch<cubecl<wgpu<vulkan>>>"),
            TestBackend::Wgpu
        );
        assert_eq!(TestBackend::parse("dispatch<tch>"), TestBackend::Other);
    }

    /// The performance device is the backend its feature selects.
    #[cfg(all(feature = "wgpu", not(feature = "cuda")))]
    #[test]
    fn test_performance_device_backend() {
        if std::env::var_os("BURN_DEVICE").is_none() {
            assert_eq!(TestBackend::of(&performance_device()), TestBackend::Wgpu);
        }
    }

    /// An override applies to its backend alone.
    #[test]
    fn test_overrides() {
        for backend in TestBackend::ALL {
            assert_eq!(IDENTICAL.rel_abs_on(backend), (0.0, 0.0));
        }
        assert_eq!(ROUNDING.rel_abs_on(TestBackend::Wgpu), (1e-6, 1e-6));
        assert_eq!(ROUNDING.rel_abs_on(TestBackend::Cpu), (1e-6, 1e-6));
        assert_eq!(ROUNDING.rel_abs_on(TestBackend::Cuda), BALANCED);
        let show = |t: Tolerance<f32>| format!("{t:?}");
        assert_eq!(
            show(TOY.on(&cpu_device())),
            show(Tolerance::rel_abs(1e-3, 1e-4))
        );
        let plain = Tolerance::<f32>::absolute(1e-3);
        assert_eq!(show(plain.on(&cpu_device())), show(plain));
    }

    /// A bound's override applies to its backend alone, and a measurement
    /// over the bound (or NaN) fails.
    #[test]
    fn test_bounds() {
        let bound = NamedBound::new("gap", 1e-4).on_backend(TestBackend::Cuda, 1e-3);
        assert_eq!(bound.value_on(TestBackend::Cpu), 1e-4);
        assert_eq!(bound.value_on(TestBackend::Cuda), 1e-3);
        let device = cpu_device();
        assert_eq!(bound.on(&device), 1e-4);
        bound.assert_holds("t", 1e-4, &device);
        for over in [2e-4, f64::NAN] {
            let held = std::panic::catch_unwind(|| bound.assert_holds("t", over, &device));
            assert!(held.is_err(), "{over}");
        }
    }
}
