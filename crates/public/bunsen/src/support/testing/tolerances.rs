//! Named tolerances, resolved per backend.

use burn::tensor::{
    Device,
    Tolerance,
};

use crate::burner::device::{
    BackendMap,
    BackendSet,
    DeviceRuntime,
};

/// The backend a test device runs on, the key of its tolerances: a
/// [`DeviceRuntime`], one variant per backend (`TestBackend::Cuda`,
/// `TestBackend::WgpuMetal`, ...), read from a device with
/// [`TestBackend::of`](DeviceRuntime::of).
///
/// A tolerance is stated per backend
/// ([`NamedTolerance::on_backend`]) or over a [`BackendSet`]
/// ([`NamedTolerance::on_set`]), and resolves as a [`BackendMap`].
pub type TestBackend = DeviceRuntime;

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

    /// The named tolerance this is, if it is one: what the tolerance report
    /// ([`TOLERANCE_REPORT_ENV`](super::TOLERANCE_REPORT_ENV)) names a
    /// comparison by.
    fn named(&self) -> Option<&NamedTolerance> {
        None
    }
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

    fn named(&self) -> Option<&NamedTolerance> {
        (**self).named()
    }
}

/// A tolerance with a name, a reason in its doc, and a value per backend:
/// one value everywhere unless an override names a backend, or a set of
/// them.
///
/// The overrides are how a test says "this tight on the backends that hold
/// it, looser where the backend's arithmetic differs" (CUDA's TF32
/// matmuls), instead of keeping a list of expected failures. A backend
/// named by more than one override takes that of the smallest set
/// ([`BackendMap`]).
///
/// ```rust
/// use bunsen::{
///     burner::device::BackendSet,
///     support::testing::{
///         NamedTolerance,
///         TestBackend,
///     },
/// };
///
/// const LOOSE_ON_GPUS: NamedTolerance = NamedTolerance::new("t", 1e-6, 1e-6)
///     .on_set(BackendSet::GPU, 1e-4, 1e-5)
///     .on_backend(TestBackend::Cuda, 1e-3, 1e-4);
///
/// assert_eq!(LOOSE_ON_GPUS.rel_abs_on(TestBackend::Flex), (1e-6, 1e-6));
/// assert_eq!(
///     LOOSE_ON_GPUS.rel_abs_on(TestBackend::WgpuVulkan),
///     (1e-4, 1e-5)
/// );
/// assert_eq!(LOOSE_ON_GPUS.rel_abs_on(TestBackend::Cuda), (1e-3, 1e-4));
/// ```
#[derive(Clone, Copy, Debug)]
pub struct NamedTolerance {
    /// What the tolerance is for, in a failure message or a doc.
    pub name: &'static str,
    /// `(relative, absolute)` per backend; its default is the pair on every
    /// backend without an override.
    pub rel_abs: BackendMap<(f64, f64)>,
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
            rel_abs: BackendMap::new((relative, absolute)),
        }
    }

    /// The same, but `relative` and `absolute` on `backend`.
    pub const fn on_backend(
        self,
        backend: TestBackend,
        relative: f64,
        absolute: f64,
    ) -> Self {
        self.on_set(backend.set(), relative, absolute)
    }

    /// The same, but `relative` and `absolute` on each backend of `set`
    /// that no smaller override names.
    ///
    /// # Panics
    ///
    /// When an override of a different set of the same size names a
    /// backend of `set` ([`BackendMap::with`]).
    pub const fn on_set(
        mut self,
        set: BackendSet,
        relative: f64,
        absolute: f64,
    ) -> Self {
        self.rel_abs = self.rel_abs.with(set, (relative, absolute));
        self
    }

    /// The `(relative, absolute)` pair on `backend`.
    pub const fn rel_abs_on(
        &self,
        backend: TestBackend,
    ) -> (f64, f64) {
        self.rel_abs.get(backend)
    }

    /// The tolerance on `backend`.
    pub fn for_backend(
        &self,
        backend: TestBackend,
    ) -> Tolerance<f32> {
        let (relative, absolute) = self.rel_abs_on(backend);
        Tolerance::rel_abs(relative, absolute)
    }

    /// With [`TOLERANCE_REPORT_ENV`](super::TOLERANCE_REPORT_ENV) set,
    /// appends to the tolerance report a comparison of `actual` against
    /// `expected` that a check of its own holds to this tolerance on
    /// `device`'s backend, each pair by `|a - e| <= absolute + relative *
    /// |e|` (as [`TensorRecord::assert_matches`](super::TensorRecord::assert_matches)
    /// holds its samples), at the caller's location. Unset, it does nothing.
    ///
    /// It checks nothing: the caller holds the values to the tolerance.
    ///
    /// # Panics
    /// When the report asked for cannot be written
    /// ([`ToleranceReportEntry::append`](super::ToleranceReportEntry::append)).
    #[cfg(feature = "std")]
    #[track_caller]
    pub fn report_comparison(
        &self,
        actual: &[f32],
        expected: &[f32],
        device: &Device,
    ) {
        super::tolerance_report::record_values(
            device,
            actual,
            expected,
            Some(self),
            super::tolerance_report::PairForm::Sum,
            0.0,
        );
    }
}

impl DeviceTolerance for NamedTolerance {
    fn on(
        &self,
        device: &Device,
    ) -> Tolerance<f32> {
        self.for_backend(TestBackend::of(device))
    }

    fn named(&self) -> Option<&NamedTolerance> {
        Some(self)
    }
}

/// A largest allowed measurement (an error, a gap, a margin) with a name, a
/// reason in its doc, and a value per backend: one value everywhere unless
/// an override names a backend, or a set of them.
///
/// The scalar counterpart of [`NamedTolerance`], for a check that reduces
/// its comparison to one number first (a maximum gap, a relative RMS, a
/// near-tie margin), and for the same reason: a bound tight where the
/// backend holds it and looser where its arithmetic differs, instead of a
/// list of expected failures. A backend named by more than one override
/// takes that of the smallest set ([`BackendMap`]).
#[derive(Clone, Copy, Debug)]
pub struct NamedBound {
    /// What the bound is for, in a failure message or a doc.
    pub name: &'static str,
    /// The bound per backend; its default is the value on every backend
    /// without an override.
    pub value: BackendMap<f64>,
}

impl NamedBound {
    /// `value` on every backend.
    pub const fn new(
        name: &'static str,
        value: f64,
    ) -> Self {
        Self {
            name,
            value: BackendMap::new(value),
        }
    }

    /// The same, but `value` on `backend`.
    pub const fn on_backend(
        self,
        backend: TestBackend,
        value: f64,
    ) -> Self {
        self.on_set(backend.set(), value)
    }

    /// The same, but `value` on each backend of `set` that no smaller
    /// override names.
    ///
    /// # Panics
    ///
    /// When an override of a different set of the same size names a
    /// backend of `set` ([`BackendMap::with`]).
    pub const fn on_set(
        mut self,
        set: BackendSet,
        value: f64,
    ) -> Self {
        self.value = self.value.with(set, value);
        self
    }

    /// The value on `backend`.
    pub const fn value_on(
        &self,
        backend: TestBackend,
    ) -> f64 {
        self.value.get(backend)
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
    use alloc::{
        format,
        vec,
        vec::Vec,
    };

    use super::*;
    use crate::support::testing::{
        cpu_device,
        performance_device,
    };

    /// A test device's backend is its [`DeviceRuntime`]: the CPU device is
    /// `Flex`.
    #[test]
    fn test_backend_of_a_device() {
        assert_eq!(TestBackend::of(&cpu_device()), TestBackend::Flex);
        assert_eq!(TestBackend::ALL, DeviceRuntime::ALL);
    }

    /// The performance device is the backend its feature selects.
    #[cfg(all(feature = "wgpu", not(feature = "cuda")))]
    #[test]
    fn test_performance_device_backend() {
        if std::env::var_os("BURN_DEVICE").is_none() {
            assert!(BackendSet::WGPU.contains(TestBackend::of(&performance_device())));
        }
    }

    /// An override applies to its backend alone.
    #[test]
    fn test_overrides() {
        for backend in TestBackend::ALL {
            assert_eq!(IDENTICAL.rel_abs_on(backend), (0.0, 0.0));
        }
        assert_eq!(ROUNDING.rel_abs_on(TestBackend::WgpuDx12), (1e-6, 1e-6));
        assert_eq!(ROUNDING.rel_abs_on(TestBackend::Flex), (1e-6, 1e-6));
        assert_eq!(ROUNDING.rel_abs_on(TestBackend::Cuda), BALANCED);
        let show = |t: Tolerance<f32>| format!("{t:?}");
        assert_eq!(
            show(TOY.on(&cpu_device())),
            show(Tolerance::rel_abs(1e-3, 1e-4))
        );
        let plain = Tolerance::<f32>::absolute(1e-3);
        assert_eq!(show(plain.on(&cpu_device())), show(plain));
    }

    /// A coarse family of each backend, by index: `0` burn's CPU backends
    /// (`Flex`, `NdArray`), `1` wgpu, `2` CUDA, `3` anything else.
    fn family(backend: TestBackend) -> usize {
        match backend {
            TestBackend::Flex | TestBackend::NdArray => 0,
            TestBackend::WgpuVulkan
            | TestBackend::WgpuMetal
            | TestBackend::WgpuDx12
            | TestBackend::WgpuGl
            | TestBackend::WgpuWebGpu => 1,
            TestBackend::Cuda => 2,
            _ => 3,
        }
    }

    /// The backends the suite and validation run on.
    const RUN_BACKENDS: [TestBackend; 5] = [
        TestBackend::Flex,
        TestBackend::NdArray,
        TestBackend::WgpuVulkan,
        TestBackend::WgpuMetal,
        TestBackend::Cuda,
    ];

    /// A tolerance stated per family resolves, through the sets that stand
    /// for the families (the CPU as [`BackendSet::CPU`], wgpu as
    /// [`BackendSet::WGPU`], CUDA as its backend), on every backend the
    /// suite runs on, to the family's value: each family alone, and all of
    /// them together.
    #[test]
    fn test_family_overrides_as_sets() {
        let base = (1e-6, 1e-6);
        let family_values = [(1e-5, 1e-5), (1e-4, 1e-4), (1e-3, 1e-3), (1e-2, 1e-2)];
        let other = BackendSet::of(&[
            TestBackend::CubeCpu,
            TestBackend::Hip,
            TestBackend::LibTorch,
            TestBackend::Other,
        ]);
        let sets = [
            BackendSet::CPU,
            BackendSet::WGPU,
            TestBackend::Cuda.set(),
            other,
        ];
        // Each family alone, then every family.
        let mut cases: Vec<Vec<usize>> = (0..4).map(|f| vec![f]).collect();
        cases.push(vec![0, 1, 2, 3]);
        for families in cases {
            let mut named = NamedTolerance::new("t", base.0, base.1);
            let mut bound = NamedBound::new("b", base.0);
            for &f in &families {
                named = named.on_set(sets[f], family_values[f].0, family_values[f].1);
                bound = bound.on_set(sets[f], family_values[f].0);
            }
            for backend in RUN_BACKENDS {
                let f = family(backend);
                let want = if families.contains(&f) {
                    family_values[f]
                } else {
                    base
                };
                assert_eq!(named.rel_abs_on(backend), want, "{families:?} {backend:?}");
                assert_eq!(bound.value_on(backend), want.0, "{families:?} {backend:?}");
            }
        }
    }

    /// The shared tolerances keep their values: the base on the CPU and
    /// wgpu backends, the CUDA override on CUDA.
    #[test]
    fn test_shared_tolerances_by_backend() {
        for (named, base, cuda) in [
            (ROUNDING, (1e-6, 1e-6), BALANCED),
            (REORDER, (1e-4, 1e-5), (5e-3, 1e-3)),
            (TOY, (1e-3, 1e-4), (1e-2, 2e-2)),
        ] {
            for backend in RUN_BACKENDS {
                let want = if backend == TestBackend::Cuda {
                    cuda
                } else {
                    base
                };
                assert_eq!(
                    named.rel_abs_on(backend),
                    want,
                    "{} {backend:?}",
                    named.name
                );
            }
        }
    }

    /// A bound's override applies to its backend alone, and a measurement
    /// over the bound (or NaN) fails.
    #[test]
    fn test_bounds() {
        let bound = NamedBound::new("gap", 1e-4).on_backend(TestBackend::Cuda, 1e-3);
        assert_eq!(bound.value_on(TestBackend::Flex), 1e-4);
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
