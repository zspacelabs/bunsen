//! Zeros, poles and gain, designed and paired into sections as scipy does.

use alloc::{
    vec,
    vec::Vec,
};
use core::{
    f64::consts::PI,
    iter::repeat_n,
    ops::{
        Add,
        Div,
        Mul,
        Neg,
        Sub,
    },
};

// `std` has these float methods inherently; `core` has them through `Float`.
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float;

/// A complex `f64`, with numpy's division (a scaled reciprocal, Smith's
/// method) and the principal square root.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct ComplexF64 {
    /// The real part.
    pub re: f64,

    /// The imaginary part.
    pub im: f64,
}

impl ComplexF64 {
    /// `re + i·im`.
    pub const fn new(
        re: f64,
        im: f64,
    ) -> Self {
        Self { re, im }
    }

    /// A real number.
    pub const fn real(re: f64) -> Self {
        Self { re, im: 0.0 }
    }

    /// The conjugate.
    pub fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }

    /// The modulus, `hypot(re, im)`.
    pub fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }

    /// Whether the imaginary part is exactly zero (numpy's `isreal`).
    pub fn is_real(self) -> bool {
        self.im == 0.0
    }

    /// The principal square root (C99's `csqrt`).
    pub fn sqrt(self) -> Self {
        let (a, b) = (self.re, self.im);
        if a == 0.0 && b == 0.0 {
            return Self::new(0.0, b);
        }
        if a >= 0.0 {
            let t = ((a + a.hypot(b)) * 0.5).sqrt();
            Self::new(t, b / (2.0 * t))
        } else {
            let t = ((-a + a.hypot(b)) * 0.5).sqrt();
            Self::new(b.abs() / (2.0 * t), t.copysign(b))
        }
    }

    /// `e^{iθ}`.
    pub fn cis(theta: f64) -> Self {
        Self::new(theta.cos(), theta.sin())
    }

    /// The product of `values`, left to right; 1 when empty.
    pub fn product(values: &[Self]) -> Self {
        values.iter().fold(Self::real(1.0), |acc, &v| acc * v)
    }
}

impl Add for ComplexF64 {
    type Output = Self;

    fn add(
        self,
        rhs: Self,
    ) -> Self {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }
}

impl Sub for ComplexF64 {
    type Output = Self;

    fn sub(
        self,
        rhs: Self,
    ) -> Self {
        Self::new(self.re - rhs.re, self.im - rhs.im)
    }
}

impl Mul for ComplexF64 {
    type Output = Self;

    fn mul(
        self,
        rhs: Self,
    ) -> Self {
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }
}

impl Div for ComplexF64 {
    type Output = Self;

    /// numpy's complex division: the divisor's larger part scales a
    /// reciprocal.
    fn div(
        self,
        rhs: Self,
    ) -> Self {
        let (ar, ai, br, bi) = (self.re, self.im, rhs.re, rhs.im);
        if br.abs() >= bi.abs() {
            let rat = bi / br;
            let scl = 1.0 / (br + bi * rat);
            Self::new((ar + ai * rat) * scl, (ai - ar * rat) * scl)
        } else {
            let rat = br / bi;
            let scl = 1.0 / (bi + br * rat);
            Self::new((ar * rat + ai) * scl, (ai * rat - ar) * scl)
        }
    }
}

impl Neg for ComplexF64 {
    type Output = Self;

    fn neg(self) -> Self {
        Self::new(-self.re, -self.im)
    }
}

/// A filter as zeros, poles and gain: the analog Butterworth prototype, its
/// frequency transforms, the bilinear transform, and the pairing into
/// second-order sections, in scipy's arithmetic and order.
///
/// Each step follows the scipy function named on it (scipy 1.15's
/// `scipy.signal._filter_design`): the same formulas, the same order of
/// roots, the same pairing rules, so the sections come out in scipy's order
/// with scipy's values. numpy's complex division (a scaled reciprocal) is
/// reproduced, since the prototype's angles round through it.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct ZerosPolesGain {
    /// The zeros.
    pub zeros: Vec<ComplexF64>,

    /// The poles.
    pub poles: Vec<ComplexF64>,

    /// The gain.
    pub gain: f64,
}

impl ZerosPolesGain {
    /// The analog Butterworth low-pass prototype of `order` (scipy's
    /// `buttap`): no zeros, poles `-e^{iπm / 2N}` for `m = -N+1, -N+3, ...,
    /// N-1`, gain 1. The angle is `(π·m) · (1 / 2N)`, as numpy's complex
    /// division by `2N` rounds it.
    pub fn butterworth_prototype(order: usize) -> Self {
        let n = order as i64;
        let scale = 1.0 / (2 * n) as f64;
        let poles = (0..n)
            .map(|i| {
                let m = (2 * i - n + 1) as f64;
                -ComplexF64::cis((PI * m) * scale)
            })
            .collect();
        Self {
            zeros: Vec::new(),
            poles,
            gain: 1.0,
        }
    }

    /// The poles in excess of the zeros.
    fn relative_degree(&self) -> usize {
        self.poles.len() - self.zeros.len()
    }

    /// A low-pass prototype moved to the cut-off `wo` (scipy's `lp2lp_zpk`).
    pub fn low_pass_to_low_pass(
        self,
        wo: f64,
    ) -> Self {
        let degree = self.relative_degree();
        let w = ComplexF64::real(wo);
        Self {
            zeros: self.zeros.iter().map(|&z| w * z).collect(),
            poles: self.poles.iter().map(|&p| w * p).collect(),
            gain: self.gain * wo.powf(degree as f64),
        }
    }

    /// A low-pass prototype turned into a high-pass at `wo` (scipy's
    /// `lp2hp_zpk`): roots inverted about `wo`, the zeros at infinity moved
    /// to the origin.
    pub fn low_pass_to_high_pass(
        self,
        wo: f64,
    ) -> Self {
        let degree = self.relative_degree();
        let w = ComplexF64::real(wo);
        let neg_zeros: Vec<ComplexF64> = self.zeros.iter().map(|&z| -z).collect();
        let neg_poles: Vec<ComplexF64> = self.poles.iter().map(|&p| -p).collect();
        let gain =
            self.gain * (ComplexF64::product(&neg_zeros) / ComplexF64::product(&neg_poles)).re;
        let mut zeros: Vec<ComplexF64> = self.zeros.iter().map(|&z| w / z).collect();
        zeros.extend(repeat_n(ComplexF64::real(0.0), degree));
        Self {
            zeros,
            poles: self.poles.iter().map(|&p| w / p).collect(),
            gain,
        }
    }

    /// A low-pass prototype turned into a band-pass at the center `wo`, of
    /// width `bw` (scipy's `lp2bp_zpk`): each root `r` scaled to `r·bw/2`
    /// and split into `r ± sqrt(r² - wo²)` (all the `+` roots, then all the
    /// `-`), `degree` zeros at the origin.
    pub fn low_pass_to_band_pass(
        self,
        wo: f64,
        bw: f64,
    ) -> Self {
        let degree = self.relative_degree();
        let wo2 = ComplexF64::real(wo.powf(2.0));
        let half = ComplexF64::real(2.0);
        let width = ComplexF64::real(bw);
        let split = |roots: &[ComplexF64]| -> Vec<ComplexF64> {
            let scaled: Vec<ComplexF64> = roots.iter().map(|&r| r * width / half).collect();
            let shift: Vec<ComplexF64> = scaled.iter().map(|&r| (r * r - wo2).sqrt()).collect();
            scaled
                .iter()
                .zip(&shift)
                .map(|(&r, &s)| r + s)
                .chain(scaled.iter().zip(&shift).map(|(&r, &s)| r - s))
                .collect()
        };
        let mut zeros = split(&self.zeros);
        zeros.extend(repeat_n(ComplexF64::real(0.0), degree));
        Self {
            zeros,
            poles: split(&self.poles),
            gain: self.gain * bw.powf(degree as f64),
        }
    }

    /// The bilinear transform at the rate `fs` (scipy's `bilinear_zpk`):
    /// `r -> (2fs + r) / (2fs - r)`, the zeros at infinity moved to -1 (the
    /// Nyquist frequency), the gain compensated.
    pub fn bilinear(
        self,
        fs: f64,
    ) -> Self {
        let degree = self.relative_degree();
        let fs2 = ComplexF64::real(2.0 * fs);
        let map = |r: &ComplexF64| (fs2 + *r) / (fs2 - *r);
        let num: Vec<ComplexF64> = self.zeros.iter().map(|&z| fs2 - z).collect();
        let den: Vec<ComplexF64> = self.poles.iter().map(|&p| fs2 - p).collect();
        let gain = self.gain * (ComplexF64::product(&num) / ComplexF64::product(&den)).re;
        let mut zeros: Vec<ComplexF64> = self.zeros.iter().map(map).collect();
        zeros.extend(repeat_n(ComplexF64::real(-1.0), degree));
        Self {
            zeros,
            poles: self.poles.iter().map(map).collect(),
            gain,
        }
    }

    /// The digital filter as second-order sections, `[b0, b1, b2, a0, a1,
    /// a2]` each with `a0 = 1` (scipy's `zpk2sos`, `pairing="nearest"`).
    ///
    /// The roots are padded with zeros at the origin to an even count; the
    /// conjugate pairs collapse to one root each; then, from the last
    /// section to the first, the remaining pole closest to the unit circle
    /// is taken with its conjugate (or with the next real pole closest to
    /// the circle), and paired with the zero nearest it (and that zero's
    /// conjugate, or the next nearest real zero). The gain multiplies the
    /// first section's numerator.
    pub fn into_sections(self) -> Vec<[f64; 6]> {
        let Self {
            mut zeros,
            mut poles,
            gain,
        } = self;
        if zeros.is_empty() && poles.is_empty() {
            return vec![[gain, 0.0, 0.0, 1.0, 0.0, 0.0]];
        }
        let origin = ComplexF64::real(0.0);
        while poles.len() < zeros.len() {
            poles.push(origin);
        }
        while zeros.len() < poles.len() {
            zeros.push(origin);
        }
        let n_sections = poles.len().div_ceil(2);
        if poles.len() % 2 == 1 {
            poles.push(origin);
            zeros.push(origin);
        }
        let mut z = complex_then_real(zeros);
        let mut p = complex_then_real(poles);
        let real_count = |roots: &[ComplexF64]| roots.iter().filter(|r| r.is_real()).count();

        let mut sos = vec![[0.0; 6]; n_sections];
        for si in (0..n_sections).rev() {
            let p1 = p.remove(index_closest_to_unit_circle(&p, |_| true));
            sos[si] = if p1.is_real() && real_count(&p) == 0 {
                // The last real pole: a first-order section.
                let z1 = z.remove(index_nearest(&z, p1, RootKind::Real));
                single_section(&[z1, origin], &[p1, origin])
            } else if p.len() + 1 == z.len()
                && !p1.is_real()
                && real_count(&p) == 1
                && real_count(&z) == 1
            {
                // One real pole and one real zero are left: keep them
                // together by pairing this pole with a complex zero.
                let z1 = z.remove(index_nearest(&z, p1, RootKind::Complex));
                single_section(&[z1, z1.conj()], &[p1, p1.conj()])
            } else {
                let p2 = if p1.is_real() {
                    p.remove(index_closest_to_unit_circle(&p, |r| r.is_real()))
                } else {
                    p1.conj()
                };
                if z.is_empty() {
                    single_section(&[], &[p1, p2])
                } else {
                    let z1 = z.remove(index_nearest(&z, p1, RootKind::Any));
                    if !z1.is_real() {
                        single_section(&[z1, z1.conj()], &[p1, p2])
                    } else if z.is_empty() {
                        single_section(&[z1], &[p1, p2])
                    } else {
                        let z2 = z.remove(index_nearest(&z, p1, RootKind::Real));
                        single_section(&[z1, z2], &[p1, p2])
                    }
                }
            };
        }
        debug_assert!(p.is_empty() && z.is_empty());
        for b in &mut sos[0][..3] {
            *b *= gain;
        }
        sos
    }
}

/// Which roots [`index_nearest`] may pick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RootKind {
    Real,
    Complex,
    Any,
}

/// The index of the root of `kind` nearest `to` (scipy's
/// `_nearest_real_complex_idx`); the first of equals.
///
/// # Panics
///
/// If `roots` holds no root of `kind`, which the pairing rules never ask
/// for.
fn index_nearest(
    roots: &[ComplexF64],
    to: ComplexF64,
    kind: RootKind,
) -> usize {
    roots
        .iter()
        .enumerate()
        .filter(|(_, r)| match kind {
            RootKind::Real => r.is_real(),
            RootKind::Complex => !r.is_real(),
            RootKind::Any => true,
        })
        .map(|(i, &r)| (i, (r - to).abs()))
        .fold(None, |best: Option<(usize, f64)>, (i, d)| match best {
            Some((_, bd)) if bd <= d => best,
            _ => Some((i, d)),
        })
        .expect("the pairing rules leave a root of the kind they ask for")
        .0
}

/// The index of the root closest to the unit circle among those `keep`
/// accepts (scipy's `idx_worst`, `argmin |1 - |p||`); the first of equals.
fn index_closest_to_unit_circle(
    roots: &[ComplexF64],
    keep: impl Fn(&ComplexF64) -> bool,
) -> usize {
    roots
        .iter()
        .enumerate()
        .filter(|(_, r)| keep(r))
        .map(|(i, r)| (i, (1.0 - r.abs()).abs()))
        .fold(None, |best: Option<(usize, f64)>, (i, d)| match best {
            Some((_, bd)) if bd <= d => best,
            _ => Some((i, d)),
        })
        .expect("a pole is left for every section")
        .0
}

/// The roots with each conjugate pair collapsed to its member of positive
/// imaginary part, then the real roots (scipy's `_cplxreal`, concatenated).
///
/// Sorted by real part, then by the size of the imaginary part; a root is
/// real when its imaginary part is within `100 ε` of its modulus, and each
/// pair is averaged with its conjugate.
///
/// # Panics
///
/// If a complex root has no conjugate.
fn complex_then_real(mut roots: Vec<ComplexF64>) -> Vec<ComplexF64> {
    let tol = 100.0 * f64::EPSILON;
    roots.sort_by(|a, b| {
        a.re.total_cmp(&b.re)
            .then_with(|| a.im.abs().total_cmp(&b.im.abs()))
    });
    let (reals, complex): (Vec<ComplexF64>, Vec<ComplexF64>) =
        roots.into_iter().partition(|r| r.im.abs() <= tol * r.abs());
    let reals = reals.into_iter().map(|r| ComplexF64::real(r.re));
    if complex.is_empty() {
        return reals.collect();
    }
    let mut upper: Vec<ComplexF64> = complex.iter().copied().filter(|r| r.im > 0.0).collect();
    let mut lower: Vec<ComplexF64> = complex.iter().copied().filter(|r| r.im < 0.0).collect();
    assert_eq!(
        upper.len(),
        lower.len(),
        "a complex root without its conjugate"
    );
    // Within each run of (nearly) equal real parts, order by the size of
    // the imaginary part.
    let mut start = 0;
    while start < upper.len() {
        let mut stop = start + 1;
        while stop < upper.len()
            && upper[stop].re - upper[stop - 1].re <= tol * upper[stop - 1].abs()
        {
            stop += 1;
        }
        if stop - start > 1 {
            for half in [&mut upper[start..stop], &mut lower[start..stop]] {
                half.sort_by(|a, b| a.im.abs().total_cmp(&b.im.abs()));
            }
        }
        start = stop;
    }
    upper
        .iter()
        .zip(&lower)
        .map(|(&u, &l)| {
            assert!(
                (u - l.conj()).abs() <= tol * l.abs(),
                "a complex root without its conjugate"
            );
            (u + l.conj()) / ComplexF64::real(2.0)
        })
        .chain(reals)
        .collect()
}

/// The polynomial with `roots`, highest power first (numpy's `poly`): `[1]`
/// convolved with `[1, -r]` for each root in turn; the real parts.
fn polynomial(roots: &[ComplexF64]) -> Vec<f64> {
    let mut coefficients = vec![ComplexF64::real(1.0)];
    for &r in roots {
        let mut next = vec![ComplexF64::real(0.0); coefficients.len() + 1];
        for (i, &c) in coefficients.iter().enumerate() {
            next[i] = next[i] + c;
            next[i + 1] = next[i + 1] + c * -r;
        }
        coefficients = next;
    }
    coefficients.iter().map(|c| c.re).collect()
}

/// One section from up to two zeros and two poles (scipy's
/// `_single_zpksos`): each polynomial right-aligned in its three slots.
fn single_section(
    zeros: &[ComplexF64],
    poles: &[ComplexF64],
) -> [f64; 6] {
    let mut sos = [0.0; 6];
    let b = polynomial(zeros);
    let a = polynomial(poles);
    sos[3 - b.len()..3].copy_from_slice(&b);
    sos[6 - a.len()..6].copy_from_slice(&a);
    sos
}

#[cfg(test)]
mod tests {
    use super::*;

    /// numpy's `poly`: `[1, -(r1 + r2), r1·r2]`, real for a conjugate pair.
    #[test]
    fn test_polynomial() {
        let r = ComplexF64::new(0.5, 0.25);
        let p = polynomial(&[r, r.conj()]);
        assert_eq!(p, vec![1.0, -1.0, 0.3125]);
        assert_eq!(polynomial(&[]), vec![1.0]);
        assert_eq!(
            polynomial(&[ComplexF64::real(2.0), ComplexF64::real(0.0)]),
            vec![1.0, -2.0, 0.0]
        );
    }

    /// scipy's `_cplxreal` docstring example: pairs collapsed and sorted by
    /// real part then imaginary size, the reals after them, sorted.
    #[test]
    fn test_complex_then_real() {
        let c = ComplexF64::new;
        let roots = vec![
            c(4.0, 0.0),
            c(3.0, 0.0),
            c(1.0, 0.0),
            c(2.0, -2.0),
            c(2.0, 2.0),
            c(2.0, -1.0),
            c(2.0, 1.0),
            c(2.0, -1.0),
            c(2.0, 1.0),
            c(1.0, 1.0),
            c(1.0, -1.0),
        ];
        assert_eq!(
            complex_then_real(roots),
            vec![
                c(1.0, 1.0),
                c(2.0, 1.0),
                c(2.0, 1.0),
                c(2.0, 2.0),
                c(1.0, 0.0),
                c(3.0, 0.0),
                c(4.0, 0.0),
            ]
        );
    }

    /// The principal square root, on each axis and in each quadrant.
    #[test]
    fn test_sqrt() {
        let c = ComplexF64::new;
        assert_eq!(c(4.0, 0.0).sqrt(), c(2.0, 0.0));
        assert_eq!(c(-4.0, 0.0).sqrt(), c(0.0, 2.0));
        assert_eq!(c(-4.0, -0.0).sqrt(), c(0.0, -2.0));
        assert_eq!(c(0.0, 0.0).sqrt(), c(0.0, 0.0));
        for z in [c(3.0, 4.0), c(-3.0, 4.0), c(-3.0, -4.0), c(3.0, -4.0)] {
            let s = z.sqrt();
            assert!(s.re >= 0.0);
            assert!((s * s - z).abs() < 1e-15 * z.abs());
        }
    }

    /// numpy's division, checked by multiplying back, either branch.
    #[test]
    fn test_division() {
        let c = ComplexF64::new;
        for (a, b) in [(c(1.0, 2.0), c(3.0, -0.5)), (c(-0.3, 0.7), c(0.2, 5.0))] {
            assert!(((a / b) * b - a).abs() < 1e-15);
        }
    }
}
