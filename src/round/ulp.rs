//! Outward-rounded interval arithmetic without a rounding-mode switch.
//!
//! Every operation computes its round-to-nearest result and then decides on
//! which side the exact result lies, from an error-free transformation:
//! `TwoSum` for sums, Dekker's `TwoProduct` for products, and the exact
//! remainder for quotients. An exact result stays a point, so exact
//! operations on dyadic data add no error generators. An inexact one is
//! widened by one ulp towards the exact result. Where the transformation is
//! not exact (overflow, or a product near the subnormal range), the result is
//! widened by one ulp on both sides, which round-to-nearest always covers.
//!
//! The method needs IEEE 754 binary64 arithmetic that rounds every operation
//! to nearest, which Rust guarantees without fast-math flags. A
//! flush-to-zero or denormals-are-zero mode, switched on by foreign code,
//! breaks it.

use core::ops::{Add, Div, Mul, MulAssign, Sub};

/// Closed interval `[lo, hi]` with outward-rounded arithmetic: the subset of
/// `inari::Interval` that the `sound` backend uses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Interval {
    /// Lower bound.
    lo: f64,
    /// Upper bound.
    hi: f64,
}

/// The bounds given to [`Interval::try_from`] are NaN, reversed, or an
/// infinite end on the wrong side.
#[derive(Debug)]
pub(super) struct InvalidBounds;

impl TryFrom<(f64, f64)> for Interval {
    type Error = InvalidBounds;

    /// The interval `[lo, hi]`, as in inari: `lo <= hi`, and only `lo` may
    /// be `−∞` and only `hi` may be `+∞`.
    fn try_from((lo, hi): (f64, f64)) -> Result<Self, InvalidBounds> {
        if lo <= hi && lo < f64::INFINITY && hi > f64::NEG_INFINITY {
            Ok(Self { lo, hi })
        } else {
            Err(InvalidBounds)
        }
    }
}

impl Interval {
    /// Lower bound.
    pub(super) fn inf(self) -> f64 {
        self.lo
    }

    /// Upper bound.
    pub(super) fn sup(self) -> f64 {
        self.hi
    }

    /// A point of the interval near its middle; 0 for the whole line, and
    /// the finite extreme of `f64` for a half-unbounded interval.
    pub(super) fn mid(self) -> f64 {
        match (self.lo.is_finite(), self.hi.is_finite()) {
            (true, true) => f64::midpoint(self.lo, self.hi),
            (false, false) => 0.0,
            (false, true) => f64::MIN,
            (true, false) => f64::MAX,
        }
    }

    /// An upper bound of the distance from [`mid`](Self::mid) to either end.
    pub(super) fn rad(self) -> f64 {
        let m = self.mid();
        add_up(m, -self.lo).max(add_up(self.hi, -m))
    }

    /// Largest absolute value in the interval; exact.
    pub(super) fn mag(self) -> f64 {
        self.lo.abs().max(self.hi.abs())
    }

    /// `self · a + b`, rounded outward (two roundings, not a fused one).
    pub(super) fn mul_add(self, a: Self, b: Self) -> Self {
        self * a + b
    }
}

impl Add for Interval {
    type Output = Self;

    /// `[lo + o.lo, hi + o.hi]`, rounded outward.
    fn add(self, o: Self) -> Self {
        Self {
            lo: add_down(self.lo, o.lo),
            hi: add_up(self.hi, o.hi),
        }
    }
}

impl Sub for Interval {
    type Output = Self;

    /// `[lo − o.hi, hi − o.lo]`, rounded outward.
    fn sub(self, o: Self) -> Self {
        Self {
            lo: add_down(self.lo, -o.hi),
            hi: add_up(self.hi, -o.lo),
        }
    }
}

impl Mul for Interval {
    type Output = Self;

    /// The hull of the four corner products, each rounded outward.
    fn mul(self, o: Self) -> Self {
        let corners = [
            mul_bounds(self.lo, o.lo),
            mul_bounds(self.lo, o.hi),
            mul_bounds(self.hi, o.lo),
            mul_bounds(self.hi, o.hi),
        ];

        hull(corners)
    }
}

impl MulAssign for Interval {
    /// `self = self · o`, rounded outward.
    fn mul_assign(&mut self, o: Self) {
        *self = *self * o;
    }
}

impl Div for Interval {
    type Output = Self;

    /// The hull of the four corner quotients, each rounded outward; the
    /// whole line if the divisor contains zero.
    fn div(self, o: Self) -> Self {
        if o.lo <= 0.0 && o.hi >= 0.0 {
            return Self {
                lo: f64::NEG_INFINITY,
                hi: f64::INFINITY,
            };
        }

        let corners = [
            div_bounds(self.lo, o.lo),
            div_bounds(self.lo, o.hi),
            div_bounds(self.hi, o.lo),
            div_bounds(self.hi, o.hi),
        ];

        hull(corners)
    }
}

/// Smallest interval holding every pair of bounds in `corners`.
fn hull(corners: [(f64, f64); 4]) -> Interval {
    Interval {
        lo: corners.iter().map(|c| c.0).fold(f64::INFINITY, f64::min),
        hi: corners
            .iter()
            .map(|c| c.1)
            .fold(f64::NEG_INFINITY, f64::max),
    }
}

/// On which side of a rounded result the exact result lies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Side {
    /// The rounded result is exact.
    Exact,
    /// The exact result is above the rounded one.
    Above,
    /// The exact result is below the rounded one.
    Below,
    /// Unknown: within one ulp on either side.
    Either,
}

impl Side {
    /// The side of an exact error term `e = exact − rounded`; `Either` if
    /// `e` is not finite, i.e. the transformation overflowed.
    fn of(e: f64) -> Self {
        if !e.is_finite() {
            Self::Either
        } else if e > 0.0 {
            Self::Above
        } else if e < 0.0 {
            Self::Below
        } else {
            Self::Exact
        }
    }
}

/// Bounds of the exact result of an operation whose round-to-nearest result
/// is `r`, with the exact result on `side` of it.
///
/// An infinite `r` from finite operands means the exact result lies beyond
/// the largest finite value, so the finite extreme bounds it on the inner side.
fn bounds(r: f64, side: Side) -> (f64, f64) {
    if r == f64::INFINITY {
        return (f64::MAX, f64::INFINITY);
    }
    if r == f64::NEG_INFINITY {
        return (f64::NEG_INFINITY, f64::MIN);
    }

    match side {
        Side::Exact => (r, r),
        Side::Above => (r, r.next_up()),
        Side::Below => (r.next_down(), r),
        Side::Either => (r.next_down(), r.next_up()),
    }
}

/// `a + b = s + e` exactly, with `s` the rounded sum (Knuth's `TwoSum`), as
/// long as `s` is finite.
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

/// Bounds of the exact sum `a + b`.
fn add_bounds(a: f64, b: f64) -> (f64, f64) {
    let (s, e) = two_sum(a, b);
    if s.is_finite() {
        bounds(s, Side::of(e))
    } else {
        bounds(s, Side::Either)
    }
}

/// A lower bound of `a + b`.
pub(super) fn add_down(a: f64, b: f64) -> f64 {
    add_bounds(a, b).0
}

/// An upper bound of `a + b`.
pub(super) fn add_up(a: f64, b: f64) -> f64 {
    add_bounds(a, b).1
}

/// The significand of a finite nonzero `x` with its sign: `x` scaled by a
/// power of two into `[1, 2)` in magnitude.
fn significand(x: f64) -> f64 {
    const EXPONENT: u64 = 0x7ff << 52;
    // Subnormals are scaled into the normal range first; 2^54 is exact.
    let x = if x.abs() < f64::MIN_POSITIVE {
        x * f64::from_bits((1023 + 54) << 52)
    } else {
        x
    };

    f64::from_bits((x.to_bits() & !EXPONENT) | (1023 << 52))
}

/// Veltkamp's splitting of `x` into a high and a low half of 26 bits each,
/// `x = hi + lo` exactly; `x` must be at most `2^996` in magnitude.
fn split(x: f64) -> (f64, f64) {
    const FACTOR: f64 = 134_217_729.0; // 2^27 + 1
    let t = FACTOR * x;
    let hi = t - (t - x);
    (hi, x - hi)
}

/// `a · b − RN(a · b)` exactly (Dekker's `TwoProduct`), for operands whose
/// product neither overflows nor falls below the normal range, nor do its
/// partial products; significands in `[1, 2)` always qualify.
fn product_error(a: f64, b: f64, p: f64) -> f64 {
    let (ah, al) = split(a);
    let (bh, bl) = split(b);
    al * bl - (((p - ah * bh) - al * bh) - ah * bl)
}

/// Whether `r`, a finite rounded result, lies safely in the normal range,
/// where rounding commutes with scaling by powers of two.
fn is_normal_result(r: f64) -> bool {
    r.is_finite() && r.abs() >= 2.0 * f64::MIN_POSITIVE
}

/// Bounds of the exact product `a · b`.
///
/// Rounding to nearest commutes with scaling by powers of two as long as the
/// result is normal, so the side of the exact product is that of the product
/// of the significands, where `TwoProduct` is always exact.
fn mul_bounds(a: f64, b: f64) -> (f64, f64) {
    if a == 0.0 || b == 0.0 {
        return (0.0, 0.0);
    }

    let p = a * b;
    // An infinite operand makes the product exact: it is that infinity.
    if a.is_infinite() || b.is_infinite() {
        return (p, p);
    }
    if !(a.is_finite() && b.is_finite() && is_normal_result(p)) {
        return bounds(p, Side::Either);
    }

    let (ma, mb) = (significand(a), significand(b));
    let pm = ma * mb;

    bounds(p, Side::of(product_error(ma, mb, pm)))
}

/// Bounds of the exact quotient `a / b` for `b != 0`.
///
/// As for products, the side is decided on the significands: for the
/// rounded quotient `q` of `ma / mb`, the remainder `ma − q·mb` is a float
/// and equals `(ma − p) − e` exactly for `TwoProduct(q, mb) = p + e`; the
/// exact quotient is `q + remainder / mb`.
fn div_bounds(a: f64, b: f64) -> (f64, f64) {
    let q = a / b;
    // A zero dividend, an infinite divisor (giving ±0) and an infinite
    // dividend over a finite divisor (giving ±∞) are all exact.
    if (a == 0.0 && b != 0.0)
        || (a.is_finite() && b.is_infinite())
        || (a.is_infinite() && b.is_finite() && b != 0.0)
    {
        return (q, q);
    }
    if !(a.is_finite() && b.is_finite() && b != 0.0 && is_normal_result(q)) {
        return bounds(q, Side::Either);
    }

    let (ma, mb) = (significand(a), significand(b));
    let qm = ma / mb;
    let pm = qm * mb;
    let remainder = (ma - pm) - product_error(qm, mb, pm);
    let side = match Side::of(remainder) {
        Side::Exact => Side::Exact,
        Side::Either => Side::Either,
        s if (s == Side::Above) == (mb > 0.0) => Side::Above,
        _ => Side::Below,
    };

    bounds(q, side)
}

#[cfg(test)]
#[expect(
    clippy::float_cmp,
    reason = "outward rounding is checked bit for bit, without tolerance"
)]
mod tests {
    use super::*;

    /// The interval `[lo, hi]`.
    fn iv(lo: f64, hi: f64) -> Interval {
        Interval::try_from((lo, hi)).expect("valid bounds")
    }

    /// Exact sums and products of dyadic numbers stay points.
    #[test]
    fn exact_results_stay_points() {
        assert_eq!(iv(0.5, 0.5) + iv(0.25, 0.25), iv(0.75, 0.75));
        assert_eq!(iv(3.0, 3.0) * iv(-0.125, -0.125), iv(-0.375, -0.375));
        assert_eq!(iv(1.0, 1.0) / iv(4.0, 4.0), iv(0.25, 0.25));
        assert_eq!(iv(0.75, 0.75).rad(), 0.0);
    }

    /// `0.1 + 0.2` is inexact: the bounds are adjacent floats around the
    /// rounded sum, and the exact sum lies between them.
    #[test]
    fn inexact_sum_is_one_ulp_wide() {
        let s = iv(0.1, 0.1) + iv(0.2, 0.2);
        let (r, e) = two_sum(0.1, 0.2);
        assert!(s.inf() <= r && r <= s.sup());
        assert_eq!(s.sup(), s.inf().next_up());
        assert_eq!(e > 0.0, s.sup() > r);
    }

    /// An overflowing sum is bounded below by the largest float.
    #[test]
    fn overflow_keeps_a_finite_inner_bound() {
        let s = iv(f64::MAX, f64::MAX) + iv(f64::MAX, f64::MAX);
        assert_eq!((s.inf(), s.sup()), (f64::MAX, f64::INFINITY));
    }

    /// A product in the subnormal range is widened on both sides.
    #[test]
    fn subnormal_product_is_widened() {
        let x = 1.0e-160;
        let p = iv(x, x) * iv(x, x);
        assert!(p.inf() < x * x && x * x < p.sup());
    }

    /// `1 / 3` and `1 / −3` are inexact; the bounds bracket the rounded
    /// quotient and are one ulp apart.
    #[test]
    fn inexact_quotients_by_either_sign() {
        for b in [3.0, -3.0] {
            let q = iv(1.0, 1.0) / iv(b, b);
            assert!(q.inf() <= 1.0 / b && 1.0 / b <= q.sup());
            assert_eq!(q.sup(), q.inf().next_up());
        }
    }

    /// The bounds of `1 / 3` lie on the correct side of `1/3`: three times
    /// the lower bound is at most 1, three times the upper bound at least 1,
    /// both decided exactly with `TwoProduct`.
    #[test]
    fn quotient_bounds_bracket_the_exact_value() {
        let q = iv(1.0, 1.0) / iv(3.0, 3.0);
        for (x, below) in [(q.inf(), true), (q.sup(), false)] {
            let p = x * 3.0;
            let e = product_error(x, 3.0, p);
            if below {
                assert!(p < 1.0 || (p == 1.0 && e <= 0.0));
            } else {
                assert!(p > 1.0 || (p == 1.0 && e >= 0.0));
            }
        }
    }

    /// Dekker's product is exact on a case where rounding loses bits.
    #[test]
    fn product_error_is_exact() {
        let a = 1.0 + f64::EPSILON;
        let p = a * a;
        assert_eq!(p, 1.0 + 2.0 * f64::EPSILON);
        assert_eq!(product_error(a, a, p), f64::EPSILON * f64::EPSILON);
    }

    /// Large and tiny operands keep exact products exact and decide the side
    /// of inexact ones, through their significands.
    #[test]
    fn extreme_magnitudes() {
        assert_eq!(iv(1e300, 1e300) * iv(1.0, 1.0), iv(1e300, 1e300));
        assert_eq!(iv(1e300, 1e300) * iv(0.5, 0.5), iv(5e299, 5e299));
        let tiny = iv(1e-300, 1e-300) * iv(3.0, 3.0);
        assert!(tiny.inf() <= 3e-300 && 3e-300 <= tiny.sup());
        assert!(tiny.sup() <= tiny.inf().next_up());
    }

    /// Unbounded ends are accepted on their own side and survive arithmetic.
    #[test]
    fn unbounded_intervals() {
        let half = Interval::try_from((f64::NEG_INFINITY, 1.0)).expect("valid");
        assert!(Interval::try_from((f64::INFINITY, f64::INFINITY)).is_err());
        let p = half * iv(2.0, 2.0);
        assert_eq!((p.inf(), p.sup()), (f64::NEG_INFINITY, 2.0));
        assert_eq!((half * iv(0.0, 0.0)).sup(), 0.0);
    }

    /// An operation with one infinite operand is exact, as in IEEE 754, so
    /// its result is not widened by a subnormal.
    #[test]
    fn infinite_operands_are_exact() {
        let inf = f64::INFINITY;
        assert_eq!(div_bounds(1.0, inf), (0.0, 0.0));
        assert_eq!(div_bounds(-1.0, inf), (-0.0, -0.0));
        assert_eq!(div_bounds(inf, -2.0), (-inf, -inf));
        assert_eq!(mul_bounds(3.0, inf), (inf, inf));
        assert_eq!(mul_bounds(-inf, 3.0), (-inf, -inf));

        let q = Interval::try_from((1.0, 1.0)).expect("valid")
            / Interval::try_from((1.0, inf)).expect("valid");
        assert_eq!((q.inf(), q.sup()), (0.0, 1.0));
    }

    /// Products and quotients of unbounded intervals keep their finite
    /// bounds: an infinite corner only decides the unbounded side.
    #[test]
    fn unbounded_intervals_keep_their_finite_bounds() {
        let inf = f64::INFINITY;
        let bounds = |x: Interval| (x.inf(), x.sup());

        assert_eq!(bounds(iv(-inf, 1.0) / iv(3.0, 3.0)).0, -inf);
        assert!(bounds(iv(-inf, 1.0) / iv(3.0, 3.0)).1 >= 1.0 / 3.0);
        assert_eq!(bounds(iv(1.0, inf) / iv(1.0, 1.0)), (1.0, inf));
        assert_eq!(bounds(iv(2.0, 3.0) * iv(1.0, inf)), (2.0, inf));
        let q = bounds(iv(1.0, inf) / iv(2.0, 3.0));
        assert!(q.0 <= 1.0 / 3.0 && q.0 > 0.33 && q.1 == inf, "{q:?}");
        assert_eq!(bounds(iv(1.0, inf) / iv(-2.0, -2.0)), (-inf, -0.5));
    }

    /// A divisor that contains zero gives the whole line.
    #[test]
    fn division_by_zero_containing_interval_is_entire() {
        let q = iv(1.0, 1.0) / iv(-1.0, 1.0);
        assert_eq!((q.inf(), q.sup()), (f64::NEG_INFINITY, f64::INFINITY));
    }
}
