//! # `unfold` truncates its outer stride to the vectorization line width.
//!
//! Affects `CubeCL` backends; `burn::backend::Flex` is correct.
//!
//! ## Expected semantics
//!
//! `Tensor::unfold(dim, size, step)` should follow `PyTorch`'s
//! `Tensor.unfold`: a pure view that replaces `shape[dim]` with
//! `num = (shape[dim] - size) / step + 1`, appends a trailing axis of length
//! `size`, and sets
//!
//! ```rust,ignore
//! strides[dim]  = step * old_strides[dim]
//! strides.push(          old_strides[dim])
//! // every other stride is left ALONE
//! ```
//!
//! so element `[.., i, .., j]` reads `input[.., i * step + j, ..]`. The
//! load-bearing part is that the *other* dimensions' strides are never
//! recomputed — that is what keeps the view correct when the unfolded axis is
//! longer than the windows happen to cover.
//!
//! `burn-cubecl`'s `unfold` (`ops/base.rs`) computes exactly this, correctly.
//! The fault is downstream, in how the resulting view is read.
//!
//! ## The defect
//!
//! When `size` and `step` share a factor of two the access vectorizes, and the
//! **outer stride is truncated to a multiple of the line width `v`** —
//! `(len / v) * v` rather than `len`. Every row after the first is then read
//! `len % v` elements early. `v` is the largest power of two dividing both
//! `size` and `step`, at most 16 bytes of elements
//! ([`inferred_line_width`]).
//!
//! Row 0 is always correct, which is what makes it easy to miss: a batch-1
//! test passes, and the corruption appears only once a second row exists.
//!
//! ## Scope
//!
//! [`sweep`] runs 315 configurations (`size` 2..=8, `step` 1..=5, `num`
//! 2..=4, tails 0..=6) of one tensor kind ([`UnfoldKind`]: float, int or
//! bool), one dtype and one [`InputLayout`]; [`sweep_kinds`] runs every dtype
//! the device stores, in both layouts. burn routes each kind through its own
//! backend op, so each is its own case. On an RTX 3090 (burn 0.22.1, cubecl
//! 0.11.3), with packed rows, **every kind and stored dtype reads wrong**, on
//! wgpu and on CUDA, and exactly where predicted:
//!
//! * Wrong exactly when `tail % v != 0`. The tail is the uncovered remainder,
//!   `len - ((num - 1) * step + size)`.
//! * So never when `size` or `step` is odd: that is `v == 1`, the scalar path.
//! * 42 wrong for 1-, 2- and 4-byte dtypes; 36 for 8-byte dtypes, whose 16-byte
//!   line holds 2 elements. The sweep's largest common factor is 4, so the cap
//!   shows only on 8-byte dtypes.
//!
//! | kind | wgpu (Vulkan) | CUDA |
//! |---|---|---|
//! | float | f64, f32, f16 | f64, f32, f16, bf16 |
//! | int | i64, i32, u64, u32 | every int dtype |
//! | bool | `Bool(U32)` | `Bool(U8)` |
//!
//! (Each device's stored dtypes; every one reads wrong.)
//!
//! On CUDA the layout decides it. A tensor created at rank 2 or more is
//! allocated pitched, each row starting on an aligned boundary, so rounding
//! the row down to a whole line changes nothing: every allocated case reads
//! right. Packed rows, as a reshape of a flat tensor leaves them ([`minimal`]'s
//! `arange`), read wrong. wgpu does not pitch, so both layouts read wrong
//! there.
//!
//! ## Why the two rules needed separating
//!
//! "Uses the covered span `(num - 1) * step + size`" and "rounds the row down
//! to a whole line" predict the same offset in almost every configuration,
//! because `v` divides both `size` and `step` and therefore divides the
//! covered span. They differ at `size = 2, step = 4, len = 9`, which predicts
//! row 1 starting at flat `6` or `8` respectively. It starts at `8`, so the
//! truncation rule is the operative one — see
//! [`discriminate_truncation_rule`].
//!
//! That distinction matters for anyone fixing it: the outer stride is being
//! rounded, not substituted.

use bunsen::burner::dtypes::{
    DTypeUsage,
    FLOAT_DTYPES,
    dtype_usage,
};
use burn::{
    prelude::*,
    tensor::{
        Bool,
        DType,
        Float,
        FloatDType,
        Int,
        IntDType,
        TensorData,
        kind::Basic,
    },
};

/// The widest line inferred, in bytes.
pub const INFERRED_LINE_BYTES: usize = 16;

/// The line width inferred for a `(size, step)` pair of `dtype` elements.
///
/// The largest power of two dividing both, at most [`INFERRED_LINE_BYTES`] of
/// elements. Inferred from observed failures rather than read out of the
/// runtime, so treat it as a description of the symptom rather than of the
/// implementation.
pub fn inferred_line_width(
    size: usize,
    step: usize,
    dtype: DType,
) -> usize {
    let common = 1usize << size.trailing_zeros().min(step.trailing_zeros());
    common.min((INFERRED_LINE_BYTES / dtype.size()).max(1))
}

/// The minimal failing case.
///
/// ```text
/// input            unfold(dim=1, size=2, step=2)
/// [[0,1,2,3,4],    [[[0,1],[2,3]],
///  [5,6,7,8,9]]     [[5,6],[7,8]]]
/// ```
///
/// `len = 5`, `v = 2`, so `5 % 2 = 1` and row 1 is read one element early,
/// coming back as `[[4,5],[6,7]]`.
///
/// `arange` is deliberate: every element is its own flat index, so a displaced
/// row reads as an off-by-one run rather than as arbitrary values.
///
/// # Panics
/// On an affected backend. That is the point.
pub fn minimal(device: &Device) {
    let input = Tensor::<1, Int>::arange(0..10, device).reshape([2, 5]);
    let unfolded = input.unfold::<3, _>(1, 2, 2);

    assert_eq!(unfolded.dims(), [2, 2, 2]);

    let got: Vec<i32> = unfolded.to_data().try_into_vec_as().unwrap();
    let want = vec![0, 1, 2, 3, /* row 1 */ 5, 6, 7, 8];

    assert_eq!(
        got, want,
        "\n  want {want:?}\n  got  {got:?}\n  \
         row 1 should start at flat index 5; it starts at 4, which is \
         (len / v) * v = (5 / 2) * 2.",
    );
}

/// Control: an odd `step` disables vectorization, same tail, correct result.
///
/// `size = 2`, `step = 3`, `len = 5` gives the same `num = 2` and the same
/// leftover tail of 1, but `v == 1`. Passing here is what rules out both
/// `unfold`'s stride computation and the mere presence of a tail.
///
/// # Panics
/// If this fails, the defect is *not* the one described here and the diagnosis
/// needs revisiting.
pub fn control_odd_step(device: &Device) {
    let input = Tensor::<1, Int>::arange(0..10, device).reshape([2, 5]);
    let unfolded = input.unfold::<3, _>(1, 2, 3);

    assert_eq!(unfolded.dims(), [2, 2, 2]);

    let got: Vec<i32> = unfolded.to_data().try_into_vec_as().unwrap();
    // Row 0: [0,1] [3,4]   Row 1: [5,6] [8,9]
    assert_eq!(got, vec![0, 1, 3, 4, 5, 6, 8, 9]);
}

/// Control: no leftover tail, same vectorization, correct result.
///
/// `size = 2`, `step = 2`, `len = 4` gives `tail = 0`. Passing here rules out
/// vectorization *per se*, and shows why trimming an input to the span its
/// windows cover is a sufficient workaround rather than merely a different
/// shape: `v` divides the covered span, so the truncation becomes a no-op.
///
/// # Panics
/// If this fails, the diagnosis needs revisiting.
pub fn control_no_tail(device: &Device) {
    let input = Tensor::<1, Int>::arange(0..8, device).reshape([2, 4]);
    let unfolded = input.unfold::<3, _>(1, 2, 2);

    assert_eq!(unfolded.dims(), [2, 2, 2]);

    let got: Vec<i32> = unfolded.to_data().try_into_vec_as().unwrap();
    // Row 0: [0,1] [2,3]   Row 1: [4,5] [6,7]
    assert_eq!(got, vec![0, 1, 2, 3, 4, 5, 6, 7]);
}

/// Separates the two candidate rules; see the module docs.
///
/// `size = 2, step = 4, len = 9`. Returns the flat index row 1 actually starts
/// at: `6` would mean the covered span is substituted, `8` that the row is
/// rounded down to a whole line, and `9` that the backend is correct.
pub fn discriminate_truncation_rule(device: &Device) -> i32 {
    let input = Tensor::<1, Int>::arange(0..18, device).reshape([2, 9]);
    let got: Vec<i32> = input
        .unfold::<3, _>(1, 2, 4)
        .to_data()
        .try_into_vec_as()
        .unwrap();

    // Row 1's first window begins after row 0's `num * size` elements.
    let num = 2usize;
    got[num * 2]
}

/// One configuration of the [`sweep`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnfoldCase {
    /// The window length.
    pub size: usize,
    /// The window step.
    pub step: usize,
    /// The length of the unfolded axis.
    pub len: usize,
    /// How many windows fit.
    pub num: usize,
    /// Elements of the axis no window reaches.
    pub tail: usize,
    /// The line width inferred for this pair and dtype; see
    /// [`inferred_line_width`].
    pub line_width: usize,
}

impl UnfoldCase {
    /// The configurations the [`sweep`] covers, for `dtype`: 315 of them, at
    /// `size` 2..=8, `step` 1..=5, `num` 2..=4 and tails 0..=6.
    pub fn all(dtype: DType) -> impl Iterator<Item = Self> {
        (2..=8usize).flat_map(move |size| {
            (1..=5usize).flat_map(move |step| {
                (2..=4usize).flat_map(move |num| {
                    (0..=6usize).filter_map(move |extra| {
                        let len = (num - 1) * step + size + extra;
                        ((len - size) / step + 1 == num).then(|| Self {
                            size,
                            step,
                            len,
                            num,
                            tail: len - ((num - 1) * step + size),
                            line_width: inferred_line_width(size, step, dtype),
                        })
                    })
                })
            })
        })
    }

    /// Whether this case matches the predicted failure condition.
    pub fn predicted_wrong(&self) -> bool {
        !self.tail.is_multiple_of(self.line_width)
    }
}

/// Every [`IntDType`], widest first.
pub const INT_DTYPES: [IntDType; 8] = [
    IntDType::I64,
    IntDType::I32,
    IntDType::I16,
    IntDType::I8,
    IntDType::U64,
    IntDType::U32,
    IntDType::U16,
    IntDType::U8,
];

/// A tensor kind [`sweep`] reads `unfold` through, and how its elements carry
/// the flat index each was read from.
///
/// burn routes each kind through its own backend op (`float_unfold`,
/// `int_unfold`, `bool_unfold`), and a backend may implement them separately
/// (Flex has one per kind, and per float width). The read that follows is
/// vectorized by the element's size, so each dtype is its own case too.
pub trait UnfoldKind: Basic {
    /// The kind's name, for reports.
    const NAME: &'static str;

    /// The dtypes of this kind that `device` stores.
    fn dtypes(device: &Device) -> Vec<DType>;

    /// How many inputs it takes to carry a flat index below `count`.
    fn planes(count: usize) -> usize;

    /// The input for `plane`, of `shape`: element `i` (flat) is `i`, or for a
    /// kind too narrow to hold it, the `plane`th bit of `i`.
    fn encode(
        shape: &[usize],
        plane: usize,
    ) -> TensorData;
}

/// The dtypes of `dtypes` that `device` stores.
fn stored(
    device: &Device,
    dtypes: impl IntoIterator<Item = DType>,
) -> Vec<DType> {
    dtypes
        .into_iter()
        .filter(|&dtype| dtype_usage(device, dtype).contains(DTypeUsage::Storage))
        .collect()
}

impl UnfoldKind for Float {
    const NAME: &'static str = "float";

    /// Less `Flex32`, which is stored as `F32`.
    fn dtypes(device: &Device) -> Vec<DType> {
        stored(
            device,
            FLOAT_DTYPES
                .into_iter()
                .filter(|&dtype| dtype != FloatDType::Flex32)
                .map(DType::from),
        )
    }

    fn planes(_count: usize) -> usize {
        1
    }

    /// Exact in every float dtype while the count is at most 256 (bf16's 8-bit
    /// significand).
    fn encode(
        shape: &[usize],
        _plane: usize,
    ) -> TensorData {
        let count = shape.iter().product::<usize>();
        TensorData::new((0..count).map(|i| i as f32).collect(), shape.to_vec())
    }
}

impl UnfoldKind for Int {
    const NAME: &'static str = "int";

    fn dtypes(device: &Device) -> Vec<DType> {
        stored(device, INT_DTYPES.map(DType::from))
    }

    fn planes(_count: usize) -> usize {
        1
    }

    /// Exact in every int dtype while the count is at most 128 (i8).
    fn encode(
        shape: &[usize],
        _plane: usize,
    ) -> TensorData {
        let count = shape.iter().product::<usize>() as i64;
        TensorData::new((0..count).collect(), shape.to_vec())
    }
}

impl UnfoldKind for Bool {
    const NAME: &'static str = "bool";

    /// The device's bool dtype: burn creates every bool tensor in it, whatever
    /// dtype is asked for.
    fn dtypes(device: &Device) -> Vec<DType> {
        vec![Tensor::<1, Bool>::from_data(TensorData::from([true]), device).dtype()]
    }

    fn planes(count: usize) -> usize {
        (usize::BITS - count.saturating_sub(1).leading_zeros()).max(1) as usize
    }

    fn encode(
        shape: &[usize],
        plane: usize,
    ) -> TensorData {
        let count = shape.iter().product::<usize>();
        TensorData::new(
            (0..count).map(|i| (i >> plane) & 1 == 1).collect(),
            shape.to_vec(),
        )
    }
}

/// How the `[rows, len]` input to `unfold` is laid out in memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputLayout {
    /// Created at `[rows * len]` and reshaped: its rows packed end to end, as
    /// a reshape of a flat tensor leaves them.
    Packed,
    /// Created at `[rows, len]`, as the allocator lays it out. CUDA pitches a
    /// tensor of rank 2 or more, starting each row on an aligned boundary.
    Allocated,
}

impl InputLayout {
    /// Every layout.
    pub const ALL: [Self; 2] = [Self::Packed, Self::Allocated];

    /// The input for `plane` of kind `K` in `dtype` on `device`, in this
    /// layout.
    fn input<K: UnfoldKind>(
        self,
        device: &Device,
        dtype: DType,
        [rows, len]: [usize; 2],
        plane: usize,
    ) -> Tensor<2, K> {
        match self {
            Self::Packed => {
                Tensor::<1, K>::from_data(K::encode(&[rows * len], plane), (device, dtype))
                    .reshape([rows, len])
            }
            Self::Allocated => {
                Tensor::<2, K>::from_data(K::encode(&[rows, len], plane), (device, dtype))
            }
        }
    }
}

/// The elements of `data`, each as its bytes.
fn elements(data: &TensorData) -> Vec<&[u8]> {
    data.as_bytes().chunks_exact(data.dtype().size()).collect()
}

/// Whether `[rows, len].unfold(1, size, step)` of kind `K` in `dtype` and
/// `layout` on `device` reads every window from where it should: compared,
/// element by element, with the input as read back.
fn reads_right<K: UnfoldKind>(
    device: &Device,
    dtype: DType,
    layout: InputLayout,
    [rows, len]: [usize; 2],
    size: usize,
    step: usize,
) -> bool {
    let num = (len - size) / step + 1;
    (0..K::planes(rows * len)).all(|plane| {
        let input = layout.input::<K>(device, dtype, [rows, len], plane);
        let source = input.to_data();
        let got = input.unfold::<3, _>(1, size, step).into_data();
        assert_eq!(
            source.dtype(),
            dtype,
            "the input was not created in its dtype"
        );
        assert_eq!(got.dtype(), dtype, "unfold changed the dtype");
        let (source, got) = (elements(&source), elements(&got));
        let want = (0..rows).flat_map(|b| {
            (0..num).flat_map(move |i| (0..size).map(move |j| b * len + i * step + j))
        });
        got.len() == rows * num * size && want.zip(got).all(|(i, got)| source[i] == got)
    })
}

/// Sweeps a neighbourhood of geometries, unfolding tensors of kind `K` in
/// `dtype` and `layout`, and returns those that read wrong.
///
/// Reports rather than asserts, so it can be run against a candidate fix to
/// watch the failing set shrink to empty. Compare it with the cases
/// [`predicted_wrong`](UnfoldCase::predicted_wrong): on an affected backend,
/// with packed rows, the two are the same set.
pub fn sweep<K: UnfoldKind>(
    device: &Device,
    dtype: DType,
    layout: InputLayout,
) -> Vec<UnfoldCase> {
    UnfoldCase::all(dtype)
        .filter(|case| {
            !reads_right::<K>(device, dtype, layout, [2, case.len], case.size, case.step)
        })
        .collect()
}

/// One kind, dtype and layout's [`sweep`].
#[derive(Debug, Clone, PartialEq)]
pub struct DTypeSweep {
    /// The kind's [`UnfoldKind::NAME`].
    pub kind: &'static str,
    /// The dtype swept.
    pub dtype: DType,
    /// The input's layout.
    pub layout: InputLayout,
    /// The configurations that read wrong.
    pub wrong: Vec<UnfoldCase>,
}

impl DTypeSweep {
    /// The cases [`predicted_wrong`](UnfoldCase::predicted_wrong) for this
    /// dtype.
    pub fn predicted(&self) -> Vec<UnfoldCase> {
        UnfoldCase::all(self.dtype)
            .filter(UnfoldCase::predicted_wrong)
            .collect()
    }
}

/// [`sweep`] over every dtype of `K` that `device` stores, in every
/// [`InputLayout`].
pub fn sweep_dtypes<K: UnfoldKind>(device: &Device) -> Vec<DTypeSweep> {
    K::dtypes(device)
        .into_iter()
        .flat_map(|dtype| InputLayout::ALL.map(|layout| (dtype, layout)))
        .map(|(dtype, layout)| DTypeSweep {
            kind: K::NAME,
            dtype,
            layout,
            wrong: sweep::<K>(device, dtype, layout),
        })
        .collect()
}

/// [`sweep_dtypes`] over the float, int and bool kinds.
pub fn sweep_kinds(device: &Device) -> Vec<DTypeSweep> {
    let mut sweeps = sweep_dtypes::<Float>(device);
    sweeps.extend(sweep_dtypes::<Int>(device));
    sweeps.extend(sweep_dtypes::<Bool>(device));
    sweeps
}

#[cfg(test)]
mod tests {

    use bunsen::support::testing::{
        cpu_device,
        performance_device,
    };

    use super::*;

    /// The reproduction, against the performance backend.
    ///
    /// Ignored: it asserts the *correct* semantics, so on an affected backend
    /// it fails by design. Run it to check a candidate fix.
    #[test]
    #[ignore = "asserts correct semantics; fails on affected backends by design"]
    fn test_repro_on_performance_backend() {
        let device = performance_device();
        control_odd_step(&device);
        control_no_tail(&device);
        minimal(&device);
        for sweep in sweep_kinds(&device) {
            assert!(sweep.wrong.is_empty(), "{sweep:?}");
        }
    }

    /// The same reproduction against `Flex`, which is unaffected.
    ///
    /// Not ignored: it documents that the defect is backend-specific, and
    /// would catch a regression that made the CPU path match the broken one.
    #[test]
    fn test_cpu_backend_is_correct() {
        let device = cpu_device();
        control_odd_step(&device);
        control_no_tail(&device);
        minimal(&device);
        assert_eq!(discriminate_truncation_rule(&device), 9);
        let sweeps = sweep_kinds(&device);
        for kind in [Float::NAME, Int::NAME, Bool::NAME] {
            assert!(
                sweeps.iter().any(|s| s.kind == kind),
                "no {kind} dtype swept"
            );
        }
        for sweep in sweeps {
            assert!(sweep.wrong.is_empty(), "{sweep:?}");
        }
    }

    /// Pins the **current** behaviour, so a `CubeCL` fix announces itself here
    /// rather than leaving the covered-span trims as unexplained code.
    ///
    /// Gated on an accelerator feature: `performance_device()` falls back to
    /// `Flex` when none is selected, and `Flex` is correct — so without the
    /// gate this would fail on a CPU-only run and report a fix that has not
    /// happened.
    ///
    /// Asserts only that *something* still reads wrong, in each kind and
    /// dtype, with packed rows: a fix in one kind's path announces itself.
    /// Pinning the exact count would break on a driver or hardware change
    /// that alters vectorization without meaning the defect is gone.
    #[test]
    #[cfg(any(feature = "wgpu", feature = "cuda", feature = "metal"))]
    fn test_performance_backend_is_currently_wrong() {
        let device = performance_device();

        let packed = sweep_kinds(&device)
            .into_iter()
            .filter(|s| s.layout == InputLayout::Packed);
        let fixed: Vec<_> = packed
            .filter(|s| s.wrong.is_empty())
            .map(|s| format!("{} {:?}", s.kind, s.dtype))
            .collect();
        assert!(
            fixed.is_empty(),
            "`unfold` now reads every swept configuration correctly in \
             {fixed:?} — CubeCL appears to honour the outer stride there. If \
             every kind is fixed, un-ignore \
             `test_repro_on_performance_backend`, and re-check the \
             covered-span trims in `MelConverter::frame` and \
             `SlidingStft::analyze`. They are semantically free, so they may \
             be kept on their own merits — unlike a stride repair, leaving \
             them after a fix introduces nothing.",
        );
    }

    /// Prints, per kind, dtype and layout, how many configurations read
    /// wrong and whether they are the predicted set; and the failing set
    /// wherever it is not.
    ///
    /// Ignored because it is a report, not an assertion.
    #[test]
    #[ignore = "diagnostic report, not an assertion"]
    fn test_report_sweep() {
        let device = performance_device();
        let sweeps = sweep_kinds(&device);

        eprintln!("kind  dtype          layout     wrong  predicted  the predicted set");
        for s in &sweeps {
            eprintln!(
                "{:5} {:14} {:10} {:5}  {:9}  {}",
                s.kind,
                format!("{:?}", s.dtype),
                format!("{:?}", s.layout),
                s.wrong.len(),
                s.predicted().len(),
                s.wrong == s.predicted(),
            );
        }
        for s in sweeps
            .iter()
            .filter(|s| !s.wrong.is_empty() && s.wrong != s.predicted())
        {
            eprintln!(
                "\n{} {:?} {:?}: {} configurations read wrong",
                s.kind,
                s.dtype,
                s.layout,
                s.wrong.len()
            );
            eprintln!("size step  len num tail    v  predicted");
            for c in &s.wrong {
                eprintln!(
                    "{:4} {:4} {:4} {:3} {:4} {:4}  {}",
                    c.size,
                    c.step,
                    c.len,
                    c.num,
                    c.tail,
                    c.line_width,
                    c.predicted_wrong(),
                );
            }
        }
        eprintln!(
            "\nrow 1 starts at flat {} (6 = covered-span rule, 8 = truncation rule, 9 = correct)",
            discriminate_truncation_rule(&device),
        );
    }
}
