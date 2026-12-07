//! Rigorous checks of containment certificates.
//!
//! The solvers in `lp` and the heuristics in `zonotope/containment` only
//! *propose* certificates. Everything here checks them in the crate's
//! interval arithmetic, which rounds outward with the `sound` feature, so a
//! passing check is a proof about the sets as stored. Without `sound` the
//! same checks run in plain `f64`, like every other bound in the crate.
//!
//! Two kinds of certificate are checked:
//!
//! - **Inside**, after Sadraddini and Tedrake: matrices `Γ` with
//!   `[G₁, c₁ − c₂] = G₂ Γ + R` whose rows of `|Γ|` sum to at most 1. The
//!   residual `R` of the floating-point solve is absorbed exactly by `n`
//!   columns `B` of `G₂` whose approximate inverse `X` is proven to be one,
//!   via `‖I − X B‖∞ <= 1/2`.
//! - **Not inside**, by a separating direction `y`: a lower bound of the
//!   inner set's support in direction `y` that exceeds an upper bound of the
//!   outer set's.

use alloc::vec::Vec;

use nalgebra::DMatrix;

use crate::{Interval, round};

/// Largest magnitude the checks accept in their data: a product of two such
/// values, and a sum of many products, stays far from overflow, which would
/// turn an interval into one the arithmetic cannot represent.
pub(crate) const MAX_MAGNITUDE: f64 = 1e150;

/// Whether `x` is finite and at most [`MAX_MAGNITUDE`] in magnitude.
pub(crate) fn tame(x: f64) -> bool {
    x.abs() <= MAX_MAGNITUDE
}

/// The degenerate interval `[x, x]` around an exact `f64`.
pub(crate) fn exact(x: f64) -> Interval {
    Interval { lo: x, hi: x }
}

/// Smallest absolute value in `x`; 0 if `x` contains 0.
fn mig(x: Interval) -> f64 {
    if x.lo > 0.0 {
        x.lo
    } else if x.hi < 0.0 {
        -x.hi
    } else {
        0.0
    }
}

/// The larger of `a` and `b`, or NaN if either is: unlike `f64::max`, a
/// NaN bound must fail a check, not vanish from it.
fn nan_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

/// Enclosure of `start + Σ_k a_k · b_k`.
fn dot(
    a: impl IntoIterator<Item = f64>,
    b: impl IntoIterator<Item = Interval>,
    start: Interval,
) -> Interval {
    a.into_iter()
        .zip(b)
        .fold(start, |acc, (x, y)| acc + exact(x) * y)
}

/// Enclosure of `M v` for an exact matrix and an enclosed vector.
fn mat_vec(m: &DMatrix<f64>, v: &[Interval]) -> Vec<Interval> {
    (0..m.nrows())
        .map(|i| dot(m.row(i).iter().copied(), v.iter().copied(), exact(0.0)))
        .collect()
}

/// `n` columns of an `n × m` generator matrix with a proven inverse: the
/// basis that absorbs residuals.
#[derive(Clone, Debug)]
pub(crate) struct Basis {
    /// Indices of the chosen generators.
    pub(crate) cols: Vec<usize>,
    /// Approximate inverse of the chosen columns.
    inverse: DMatrix<f64>,
    /// A lower bound of `1 − ‖I − X B‖∞`, at least 1/2.
    slack: f64,
}

impl Basis {
    /// Picks `n` well-conditioned columns of `g` by column-pivoted QR and
    /// proves their approximate inverse; `None` if `g` has fewer than `n`
    /// columns, is numerically rank-deficient, or the proof fails.
    pub(crate) fn new(g: &DMatrix<f64>) -> Option<Self> {
        let (n, m) = g.shape();
        if n == 0 || m < n || g.iter().any(|x| !x.is_finite()) {
            return None;
        }

        let qr = g.clone().col_piv_qr();
        let r = qr.r();
        let top = r[(0, 0)].abs();
        if (0..n).any(|k| r[(k, k)].abs() <= 1e-12 * top) {
            return None;
        }
        let mut order = DMatrix::from_fn(1, m, |_, j| j);
        qr.p().permute_columns(&mut order);

        Self::with_columns(g, order.iter().take(n).copied().collect())
    }

    /// The basis of the given `n` columns of `g`, if their approximate
    /// inverse can be proven.
    pub(crate) fn with_columns(g: &DMatrix<f64>, cols: Vec<usize>) -> Option<Self> {
        let n = g.nrows();
        if cols.len() != n || g.iter().any(|x| !x.is_finite()) {
            return None;
        }

        let b = g.select_columns(&cols);
        let inverse = b.clone().try_inverse()?;
        if !inverse.iter().all(|&x| tame(x)) {
            return None;
        }
        let contraction = (0..n)
            .map(|i| {
                let row = (0..n).map(|j| {
                    let identity = exact(if i == j { 1.0 } else { 0.0 });
                    let xb = dot(
                        inverse.row(i).iter().copied(),
                        b.column(j).iter().map(|&v| exact(v)),
                        exact(0.0),
                    );
                    (identity - xb).mag()
                });
                row.fold(0.0, round::add_up)
            })
            .fold(0.0, nan_max);
        if contraction.is_nan() || contraction > 0.5 {
            return None;
        }

        let slack = (exact(1.0) - exact(contraction)).lo;

        Some(Self {
            cols,
            inverse,
            slack,
        })
    }

    /// An upper bound of `‖B⁻¹ r‖∞` for every `r` in the enclosure.
    ///
    /// With `E = I − X B`, `B⁻¹ = (I − E)⁻¹ X`, so
    /// `‖B⁻¹ r‖∞ <= ‖X r‖∞ / (1 − ‖E‖∞)`.
    pub(crate) fn absorbed(&self, r: &[Interval]) -> f64 {
        let xr = mat_vec(&self.inverse, r);
        let numerator = xr.iter().map(Interval::mag).fold(0.0, nan_max);
        if numerator == 0.0 {
            return 0.0;
        }
        if numerator.is_nan() {
            return f64::INFINITY;
        }

        (exact(numerator) / exact(self.slack)).hi
    }
}

/// Whether `gamma` certifies `V ⊆ G₂ Γ`-containment: every column `v_j` of
/// `columns` equals `G₂ γ_j` up to a residual that `basis` absorbs, and the
/// rows of `|Γ|`, plus the absorbed mass on the basis rows, sum to at most 1.
///
/// For `columns = [G₁, c₁ − c₂]` this proves `c₁ + G₁ ξ ∈ c₂ + G₂ [-1, 1]^m`
/// for every `ξ ∈ [-1, 1]`, the inner zonotope inside the outer one.
pub(crate) fn check_inside(
    outer_g: &DMatrix<f64>,
    basis: &Basis,
    columns: &[Vec<Interval>],
    gamma: &DMatrix<f64>,
) -> bool {
    if gamma.shape() != (outer_g.ncols(), columns.len())
        // An entry beyond 1 already breaks its row sum; rejecting it here also keeps
        // the products below from overflowing.
        || gamma.iter().any(|x| x.is_nan() || x.abs() > 1.0)
        || columns
            .iter()
            .flatten()
            .any(|x| !(x.lo.is_finite() && x.hi.is_finite()))
    {
        return false;
    }

    let mut absorbed = 0.0;
    for (j, v) in columns.iter().enumerate() {
        let residual: Vec<Interval> = (0..outer_g.nrows())
            .map(|i| {
                let image = dot(
                    outer_g.row(i).iter().copied(),
                    gamma.column(j).iter().map(|&x| exact(x)),
                    exact(0.0),
                );
                v[i] - image
            })
            .collect();
        absorbed = round::add_up(absorbed, basis.absorbed(&residual));
    }

    (0..gamma.nrows()).all(|i| {
        let row = round::abs_sum_up(gamma.row(i).iter());
        let extra = if basis.cols.contains(&i) {
            absorbed
        } else {
            0.0
        };
        round::add_up(row, extra) <= 1.0
    })
}

/// An upper bound of the support function `yᵀc + Σ_j |yᵀ g_j|` of the
/// zonotope `(c, G)` in direction `y`, plus `tolerance · ‖y‖₁` for the box
/// it is widened by.
pub(crate) fn support_up(c: &[Interval], g: &DMatrix<f64>, tolerance: f64, y: &[f64]) -> f64 {
    let center = dot(y.iter().copied(), c.iter().copied(), exact(0.0)).hi;
    let spread = g
        .column_iter()
        .map(|gj| dot(y.iter().copied(), gj.iter().map(|&v| exact(v)), exact(0.0)).mag());
    let widening = (exact(tolerance) * exact(round::abs_sum_up(y))).hi;

    spread.fold(round::add_up(center, widening), round::add_up)
}

/// A lower bound of the support function of the zonotope `(c, G)` in
/// direction `y`.
pub(crate) fn support_down(c: &[Interval], g: &DMatrix<f64>, y: &[f64]) -> f64 {
    let center = dot(y.iter().copied(), c.iter().copied(), exact(0.0)).lo;
    let spread = g.column_iter().map(|gj| {
        mig(dot(
            y.iter().copied(),
            gj.iter().map(|&v| exact(v)),
            exact(0.0),
        ))
    });

    spread.fold(center, round::add_down)
}

/// Whether direction `y` separates the inner zonotope `(c₁, G₁)` from the
/// outer one `(c₂, G₂)` widened by `tolerance`: some point of the inner one
/// lies outside the outer one.
///
/// `y` is scaled to a largest entry of 1 first, which changes no answer but
/// keeps its products with the data from overflowing.
pub(crate) fn separates(
    inner: (&[Interval], &DMatrix<f64>),
    outer: (&[Interval], &DMatrix<f64>),
    tolerance: f64,
    y: &[f64],
) -> bool {
    let largest = y.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    if !(largest.is_finite() && largest > 0.0) {
        return false;
    }
    let y: Vec<f64> = y.iter().map(|v| v / largest).collect();

    support_down(inner.0, inner.1, &y) > support_up(outer.0, outer.1, tolerance, &y)
}

#[cfg(test)]
mod tests {
    use proptest::collection::vec;
    use proptest::prelude::*;

    use super::*;

    /// The exact vector `v` as intervals.
    fn exact_vec(v: &[f64]) -> Vec<Interval> {
        v.iter().map(|&x| exact(x)).collect()
    }

    /// The unit square's generators are their own basis with inverse `I`.
    #[test]
    fn identity_basis() {
        let basis = Basis::new(&DMatrix::identity(2, 2)).expect("full rank");
        assert_eq!(basis.cols.len(), 2);
        assert_eq!(basis.absorbed(&exact_vec(&[0.25, -0.5])), 0.5 / basis.slack);
    }

    /// A rank-deficient generator matrix has no basis.
    #[test]
    fn rank_deficient_has_no_basis() {
        let g = DMatrix::from_row_slice(2, 3, &[1.0, 2.0, -1.0, 2.0, 4.0, -2.0]);
        assert!(Basis::new(&g).is_none());
    }

    /// The half-size square lies in the unit square: `Γ = I/2` passes; `Γ = I`
    /// fails for the doubled square.
    #[test]
    fn scaled_square() {
        let g2 = DMatrix::identity(2, 2);
        let basis = Basis::new(&g2).expect("full rank");
        let inner = |s: f64| {
            [
                exact_vec(&[s, 0.0]),
                exact_vec(&[0.0, s]),
                exact_vec(&[0.0, 0.0]),
            ]
        };
        let gamma = |s: f64| DMatrix::from_row_slice(2, 3, &[s, 0.0, 0.0, 0.0, s, 0.0]);

        assert!(check_inside(&g2, &basis, &inner(0.5), &gamma(0.5)));
        assert!(!check_inside(&g2, &basis, &inner(2.0), &gamma(2.0)));
    }

    /// Columns that are not finite fail the check instead of producing a
    /// residual that counts as zero.
    #[test]
    fn non_finite_columns_fail() {
        let g2 = DMatrix::identity(2, 2);
        let basis = Basis::new(&g2).expect("full rank");
        let columns = [alloc::vec![
            Interval {
                lo: f64::INFINITY,
                hi: f64::INFINITY
            },
            Interval {
                lo: f64::NEG_INFINITY,
                hi: f64::NEG_INFINITY
            },
        ]];
        let gamma = DMatrix::from_row_slice(2, 1, &[0.0, 0.0]);

        assert!(!check_inside(&g2, &basis, &columns, &gamma));
    }

    /// A shifted square is separated along the shift.
    #[test]
    fn separation_along_the_shift() {
        let g = DMatrix::identity(2, 2);
        let inner_c = exact_vec(&[1.5, 0.0]);
        let outer_c = exact_vec(&[0.0, 0.0]);
        let half = &g * 0.5;

        assert!(separates(
            (&inner_c, &half),
            (&outer_c, &g),
            0.0,
            &[1.0, 0.0]
        ));
        assert!(!separates(
            (&inner_c, &half),
            (&outer_c, &g),
            1.0,
            &[1.0, 0.0]
        ));
        assert!(!separates(
            (&inner_c, &half),
            (&outer_c, &g),
            0.0,
            &[0.0, 1.0]
        ));
    }

    /// Support `yᵀc + Σ_j |yᵀ g_j|` of the zonotope `(c, G)` in plain `f64`.
    fn support(c: &[f64], g: &DMatrix<f64>, y: [f64; 2]) -> f64 {
        let dot = |v: &[f64]| y[0] * v[0] + y[1] * v[1];
        dot(c)
            + g.column_iter()
                .map(|col| dot(&[col[0], col[1]]).abs())
                .sum::<f64>()
    }

    proptest! {
        /// A perturbed certificate is accepted only for a set that really
        /// lies inside: in 2-D, inside means no outer facet normal (each
        /// outer generator turned by 90°) sees the inner set reach further.
        #[test]
        fn perturbed_certificates_are_never_wrong(
            g2 in vec(-1.0..1.0f64, 6),
            gamma in vec(-0.5..0.5f64, 9),
            noise in vec(-0.05..0.05f64, 6),
            gamma_noise in vec(-0.05..0.05f64, 9),
        ) {
            let g2 = DMatrix::from_column_slice(2, 3, &g2);
            let Some(basis) = Basis::new(&g2) else {
                return Ok(());
            };
            let gamma = DMatrix::from_column_slice(3, 3, &gamma);
            // The inner columns `[G₁, c₁ − c₂]`, pushed off `G₂ Γ`.
            let v = &g2 * &gamma + DMatrix::from_column_slice(2, 3, &noise);
            let columns: Vec<Vec<Interval>> = v
                .column_iter()
                .map(|col| col.iter().map(|&x| exact(x)).collect())
                .collect();
            let proposal = gamma + DMatrix::from_column_slice(3, 3, &gamma_noise);

            if check_inside(&g2, &basis, &columns, &proposal) {
                let inner_g = v.columns(0, 2).into_owned();
                let shift = [v[(0, 2)], v[(1, 2)]];
                for g in g2.column_iter() {
                    for y in [[-g[1], g[0]], [g[1], -g[0]]] {
                        let reach = support(&shift, &inner_g, y);
                        let room = support(&[0.0, 0.0], &g2, y);
                        prop_assert!(reach <= room + 1e-12, "accepted, but {reach} > {room}");
                    }
                }
            }
        }
    }
}
