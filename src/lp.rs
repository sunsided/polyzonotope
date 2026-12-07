//! A small dense linear-programming solver that proposes certificates.
//!
//! Nothing here is trusted: every answer only *suggests* a certificate, which
//! the callers in `certify` check with outward rounding before claiming
//! anything. A wrong, inaccurate or missing answer therefore costs a proof,
//! never soundness, so the solver is plain `f64` with tolerances.
//!
//! The method is the bounded-variable primal simplex on a dense tableau,
//! with Bland's rule against cycling and an iteration cap. Every variable has
//! finite bounds, which is true of every program the crate builds (factors
//! lie in `[-1, 1]`), so no program is unbounded.

use alloc::vec;
use alloc::vec::Vec;

use nalgebra::DMatrix;

/// `min cᵀx` subject to `A x = b` and `lower <= x <= upper`.
///
/// Inequalities enter as equalities with slack variables.
#[derive(Clone, Debug)]
pub(crate) struct Lp {
    /// Cost per variable.
    pub(crate) c: Vec<f64>,
    /// Constraint matrix, one row per equality and one column per variable.
    pub(crate) a: DMatrix<f64>,
    /// Right-hand side, one entry per row of `a`.
    pub(crate) b: Vec<f64>,
    /// Finite lower bound per variable.
    pub(crate) lower: Vec<f64>,
    /// Finite upper bound per variable, at least `lower`.
    pub(crate) upper: Vec<f64>,
}

/// What the solver found; none of it is verified.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum LpResult {
    /// An optimal point `x` and the duals `y` of the equality rows, so that
    /// the reduced costs are `c − Aᵀy`.
    Optimal {
        /// Primal solution.
        x: Vec<f64>,
        /// Duals of the equality rows.
        y: Vec<f64>,
    },
    /// No point satisfies the constraints. `y` is a Farkas direction:
    /// `yᵀb > max { yᵀA x | lower <= x <= upper }`.
    Infeasible {
        /// Farkas direction over the equality rows.
        y: Vec<f64>,
    },
    /// The program is too large, badly scaled, or the iteration cap ran out.
    Failed,
}

/// Largest number of tableau entries the dense solver accepts.
const MAX_ENTRIES: usize = 4_000_000;

/// Solves `lp` with the backend the features select.
///
/// With `microlp`, programs too large for the dense tableau go to microlp;
/// it reports no Farkas direction, so an infeasible large program gives
/// [`LpResult::Failed`].
pub(crate) fn solve(lp: &Lp) -> LpResult {
    #[cfg(feature = "microlp")]
    if !fits_dense(lp) {
        return large::solve(lp);
    }

    if !fits_dense(lp) {
        return LpResult::Failed;
    }
    let result = Simplex::new(lp).run(&lp.c);
    if let LpResult::Optimal { x, .. } = &result
        && !satisfies(lp, x)
    {
        return LpResult::Failed;
    }

    result
}

/// Whether `x` meets the rows and bounds of `lp` to a tolerance relative to
/// the data: a loose check that turns numerical breakdown into
/// [`LpResult::Failed`].
fn satisfies(lp: &Lp, x: &[f64]) -> bool {
    let scale =
        lp.a.iter()
            .chain(&lp.b)
            .fold(1.0_f64, |acc, v| acc.max(v.abs()));
    let rows = lp.a.row_iter().zip(&lp.b).all(|(row, &b)| {
        let ax: f64 = row.iter().zip(x).map(|(a, x)| a * x).sum();
        (ax - b).abs() <= 1e-7 * scale
    });
    let bounds = x
        .iter()
        .zip(lp.lower.iter().zip(&lp.upper))
        .all(|(v, (l, u))| *v >= l - 1e-7 * scale && *v <= u + 1e-7 * scale);

    rows && bounds
}

/// Whether the dense tableau of `lp` stays within [`MAX_ENTRIES`].
fn fits_dense(lp: &Lp) -> bool {
    let (m, n) = lp.a.shape();
    m.saturating_mul(n.saturating_add(m)) <= MAX_ENTRIES
}

/// Where a nonbasic variable sits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum At {
    /// At its lower bound.
    Lower,
    /// At its upper bound.
    Upper,
    /// In the basis.
    Basic,
}

/// Dense bounded-variable simplex state for one program.
///
/// The tableau holds `B⁻¹ [S A | I]`, where `S` flips the sign of each row
/// whose initial residual is negative and the trailing identity belongs to
/// one artificial variable per row. The artificial columns therefore always
/// hold `B⁻¹`, which gives the duals.
struct Simplex {
    /// Rows of the tableau, `m × (n + m)`.
    tableau: DMatrix<f64>,
    /// The initial tableau `[S A | I]`, kept to recompute basic values.
    original: DMatrix<f64>,
    /// The signed right-hand side `S b`.
    rhs: Vec<f64>,
    /// Current value of every variable, artificials included.
    x: Vec<f64>,
    /// Lower bound per variable, artificials included.
    lower: Vec<f64>,
    /// Upper bound per variable, artificials included.
    upper: Vec<f64>,
    /// Position of every variable.
    at: Vec<At>,
    /// Basic variable of each row.
    basis: Vec<usize>,
    /// Sign applied to each row.
    sign: Vec<f64>,
    /// Number of structural variables.
    n: usize,
    /// Tolerance for reduced costs and pivots, relative to the data.
    tol: f64,
}

impl Simplex {
    /// Phase-1 start: structural variables at their lower bounds, one
    /// artificial per row holding the absolute residual.
    fn new(lp: &Lp) -> Self {
        let (m, n) = lp.a.shape();
        let scale =
            lp.a.iter()
                .chain(&lp.b)
                .fold(1.0_f64, |acc, v| acc.max(v.abs()));
        let residual: Vec<f64> = (0..m)
            .map(|i| lp.b[i] - (0..n).map(|j| lp.a[(i, j)] * lp.lower[j]).sum::<f64>())
            .collect();
        let sign: Vec<f64> = residual
            .iter()
            .map(|&r| if r < 0.0 { -1.0 } else { 1.0 })
            .collect();
        let tableau = DMatrix::from_fn(m, n + m, |i, j| {
            if j < n {
                sign[i] * lp.a[(i, j)]
            } else if j - n == i {
                1.0
            } else {
                0.0
            }
        });

        let mut x = lp.lower.clone();
        x.extend(residual.iter().map(|r| r.abs()));
        let mut lower = lp.lower.clone();
        lower.extend(core::iter::repeat_n(0.0, m));
        let mut upper = lp.upper.clone();
        upper.extend(residual.iter().map(|r| r.abs()));
        let mut at = vec![At::Lower; n];
        at.extend(core::iter::repeat_n(At::Basic, m));

        let rhs = (0..m).map(|i| sign[i] * lp.b[i]).collect();

        Self {
            original: tableau.clone(),
            rhs,
            tableau,
            x,
            lower,
            upper,
            at,
            basis: (n..n + m).collect(),
            sign,
            n,
            tol: 1e-9 * scale,
        }
    }

    /// Phase 1 to a feasible point, then phase 2 to an optimum.
    fn run(mut self, c: &[f64]) -> LpResult {
        let m = self.basis.len();
        let mut phase1 = vec![0.0; self.n];
        phase1.extend(core::iter::repeat_n(1.0, m));
        if !self.optimise(&phase1) || !self.refresh() {
            return LpResult::Failed;
        }

        let infeasibility: f64 = self.x[self.n..].iter().sum();
        if infeasibility > self.tol {
            return LpResult::Infeasible {
                y: self.duals(&phase1),
            };
        }

        // Artificials may stay basic at zero, but never move again.
        for j in self.n..self.n + m {
            self.upper[j] = self.lower[j];
        }
        let mut phase2 = c.to_vec();
        phase2.extend(core::iter::repeat_n(0.0, m));
        if !self.optimise(&phase2) || !self.refresh() {
            return LpResult::Failed;
        }

        LpResult::Optimal {
            x: self.x[..self.n].to_vec(),
            y: self.duals(&phase2),
        }
    }

    /// Runs simplex iterations on the cost `c` until optimal; `false` if the
    /// iteration cap runs out or the tableau breaks down.
    ///
    /// The entering variable has the steepest reduced cost (Dantzig), which
    /// takes far fewer iterations than Bland's rule. After a run of
    /// degenerate steps, Bland's rule takes over until the cost moves again,
    /// which rules out cycling. The tableau is rebuilt from the original data
    /// every [`REINVERT`] pivots, before rounding errors pile up.
    fn optimise(&mut self, c: &[f64]) -> bool {
        /// Degenerate steps in a row before Bland's rule takes over.
        const STALL: usize = 50;
        /// Pivots between two rebuilds of the tableau.
        const REINVERT: usize = 100;
        let (m, cols) = self.tableau.shape();
        let cap = 50 * (m + cols) + 1000;
        let mut stalled = 0;
        for iteration in 1..=cap {
            let Some((entering, up)) = self.entering(c, stalled >= STALL) else {
                return true;
            };
            stalled = if self.step(entering, up) {
                0
            } else {
                stalled + 1
            };
            if iteration % REINVERT == 0 && !self.refresh() {
                return false;
            }
        }

        false
    }

    /// Rebuilds the tableau `B⁻¹ [S A | I]` and the basic values
    /// `B x_B = S b − N x_N` from the original data, which removes the error
    /// the updates accumulated; `false` if the basis is singular or a basic
    /// value ends up outside its bounds.
    fn refresh(&mut self) -> bool {
        let m = self.basis.len();
        let mut rhs = nalgebra::DVector::from_column_slice(&self.rhs);
        for (j, &at) in self.at.iter().enumerate() {
            if at != At::Basic && self.x[j] != 0.0 {
                rhs.axpy(-self.x[j], &self.original.column(j), 1.0);
            }
        }
        let lu = self.original.select_columns(&self.basis).lu();
        let (Some(values), Some(tableau)) = (lu.solve(&rhs), lu.solve(&self.original)) else {
            return false;
        };
        self.tableau = tableau;
        for i in 0..m {
            self.x[self.basis[i]] = values[i];
        }

        let slack = 1e3 * self.tol;
        self.basis.iter().all(|&b| {
            self.x[b].is_finite()
                && self.x[b] >= self.lower[b] - slack
                && self.x[b] <= self.upper[b] + slack
        }) && self.tableau.iter().all(|v| v.is_finite())
    }

    /// `c_Bᵀ B⁻¹` for the signed rows: the artificial columns hold `B⁻¹`.
    fn signed_duals(&self, c: &[f64]) -> Vec<f64> {
        let m = self.basis.len();
        (0..m)
            .map(|k| {
                (0..m)
                    .map(|i| c[self.basis[i]] * self.tableau[(i, self.n + k)])
                    .sum()
            })
            .collect()
    }

    /// Duals of the original, unsigned rows.
    fn duals(&self, c: &[f64]) -> Vec<f64> {
        self.signed_duals(c)
            .iter()
            .zip(&self.sign)
            .map(|(y, s)| y * s)
            .collect()
    }

    /// Reduced cost `c_j − c_Bᵀ T_j` of variable `j`.
    fn reduced(&self, c: &[f64], j: usize) -> f64 {
        let along: f64 = (0..self.basis.len())
            .map(|i| c[self.basis[i]] * self.tableau[(i, j)])
            .sum();
        c[j] - along
    }

    /// A variable whose move improves the cost, and whether it moves up: the
    /// one with the steepest reduced cost, or with `bland` the lowest-indexed
    /// one (Bland's rule).
    fn entering(&self, c: &[f64], bland: bool) -> Option<(usize, bool)> {
        let mut candidates = (0..self.x.len()).filter_map(|j| {
            if self.at[j] == At::Basic || self.upper[j] <= self.lower[j] {
                return None;
            }
            let reduced = self.reduced(c, j);
            match self.at[j] {
                At::Lower if reduced < -self.tol => Some((j, true, -reduced)),
                At::Upper if reduced > self.tol => Some((j, false, reduced)),
                _ => None,
            }
        });
        let chosen = if bland {
            candidates.next()
        } else {
            candidates.max_by(|a, b| a.2.total_cmp(&b.2))
        };

        chosen.map(|(j, up, _)| (j, up))
    }

    /// Moves `entering` up or down as far as the bounds allow, then either
    /// flips it to its other bound or pivots it into the basis in place of a
    /// basic variable that reaches a bound.
    ///
    /// The ratio test has two passes (Harris): the first finds the longest
    /// step that keeps every basic variable within its bounds widened by the
    /// tolerance, the second picks, among the rows that block within that
    /// step, the one with the largest pivot. Small pivots are what makes a
    /// dense tableau lose its accuracy. Returns whether the step moved.
    fn step(&mut self, entering: usize, up: bool) -> bool {
        /// Smallest pivot accepted.
        const PIVOT: f64 = 1e-9;
        let dir = if up { 1.0 } else { -1.0 };
        let m = self.basis.len();
        let range = self.upper[entering] - self.lower[entering];

        let room = |i: usize, slack: f64| -> Option<(f64, At)> {
            let rate = self.tableau[(i, entering)] * dir;
            let b = self.basis[i];
            if rate > PIVOT {
                Some(((self.x[b] - self.lower[b] + slack) / rate, At::Lower))
            } else if rate < -PIVOT {
                Some(((self.upper[b] - self.x[b] + slack) / -rate, At::Upper))
            } else {
                None
            }
        };
        let widened = (0..m)
            .filter_map(|i| room(i, self.tol).map(|(r, _)| r))
            .fold(range, f64::min);
        let leaving = (0..m)
            .filter_map(|i| room(i, 0.0).map(|(r, bound)| (i, r, bound)))
            .filter(|&(_, r, _)| r <= widened)
            .max_by(|a, b| {
                let size = |i: usize| self.tableau[(i, entering)].abs();
                size(a.0).total_cmp(&size(b.0))
            });
        let theta = leaving.map_or(range, |(_, r, _)| r.clamp(0.0, range));

        self.x[entering] += dir * theta;
        for i in 0..m {
            let b = self.basis[i];
            self.x[b] -= dir * theta * self.tableau[(i, entering)];
        }

        let Some((row, _, bound)) = leaving else {
            self.at[entering] = if up { At::Upper } else { At::Lower };
            return theta > 0.0;
        };

        let out = self.basis[row];
        self.x[out] = if bound == At::Lower {
            self.lower[out]
        } else {
            self.upper[out]
        };
        self.at[out] = bound;
        self.pivot(row, entering);
        self.basis[row] = entering;
        self.at[entering] = At::Basic;

        theta > 0.0
    }

    /// Gauss–Jordan pivot of the tableau on `(row, col)`.
    fn pivot(&mut self, row: usize, col: usize) {
        let p = self.tableau[(row, col)];
        let cols = self.tableau.ncols();
        for j in 0..cols {
            self.tableau[(row, j)] /= p;
        }
        for i in 0..self.tableau.nrows() {
            if i == row {
                continue;
            }
            let f = self.tableau[(i, col)];
            if f != 0.0 {
                for j in 0..cols {
                    let v = self.tableau[(row, j)];
                    self.tableau[(i, j)] -= f * v;
                }
            }
        }
    }
}

/// microlp for programs too large for the dense tableau.
#[cfg(feature = "microlp")]
mod large {
    use alloc::vec::Vec;

    use microlp::{ComparisonOp, Error, OptimizationDirection, Problem, SolveOutcome};

    use super::{Lp, LpResult};

    /// Solves `lp` with microlp. Its duals of the equality rows are the
    /// derivatives of the optimum by the right-hand side, the same
    /// convention as the dense solver's. It gives no Farkas direction, so an
    /// infeasible program reports [`LpResult::Failed`].
    pub(super) fn solve(lp: &Lp) -> LpResult {
        let mut problem = Problem::new(OptimizationDirection::Minimize);
        let vars: Vec<_> = (0..lp.c.len())
            .map(|j| problem.add_var(lp.c[j], (lp.lower[j], lp.upper[j])))
            .collect();
        for (i, row) in lp.a.row_iter().enumerate() {
            let terms: Vec<_> = row
                .iter()
                .zip(&vars)
                .filter(|(a, _)| **a != 0.0)
                .map(|(&a, &v)| (v, a))
                .collect();
            problem.add_constraint(terms.as_slice(), ComparisonOp::Eq, lp.b[i]);
        }

        match problem.solve() {
            Ok(SolveOutcome::Solution(solution)) => {
                let x = vars.iter().map(|&v| solution.var_value(v)).collect();
                let y = solution.duals().map_or_else(Vec::new, <[f64]>::to_vec);
                LpResult::Optimal { x, y }
            }
            Ok(SolveOutcome::Interrupted(_)) | Err(Error::Infeasible | _) => LpResult::Failed,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `min −x − y` with `x + y + s = 1.5`, `x, y ∈ [0, 1]`, `s ∈ [0, 2]`:
    /// optimum −1.5 with `s = 0`, and the row's dual is −1.
    #[test]
    fn small_optimum() {
        let lp = Lp {
            c: vec![-1.0, -1.0, 0.0],
            a: DMatrix::from_row_slice(1, 3, &[1.0, 1.0, 1.0]),
            b: vec![1.5],
            lower: vec![0.0; 3],
            upper: vec![1.0, 1.0, 2.0],
        };
        let LpResult::Optimal { x, y } = solve(&lp) else {
            panic!("feasible program");
        };
        assert!((x[0] + x[1] - 1.5).abs() < 1e-9 && x[2].abs() < 1e-9);
        assert!((y[0] + 1.0).abs() < 1e-9);
    }

    /// `x + y = 3` with both in `[-1, 1]` is infeasible; the Farkas
    /// direction proves it: `yᵀb > |yᵀa₁| + |yᵀa₂|`.
    #[test]
    fn infeasible_with_farkas_direction() {
        let a = DMatrix::from_row_slice(1, 2, &[1.0, 1.0]);
        let lp = Lp {
            c: vec![0.0, 0.0],
            a: a.clone(),
            b: vec![3.0],
            lower: vec![-1.0; 2],
            upper: vec![1.0; 2],
        };
        let LpResult::Infeasible { y } = solve(&lp) else {
            panic!("infeasible program");
        };
        let support: f64 = (0..2).map(|j| (y[0] * a[(0, j)]).abs()).sum();
        assert!(y[0] * 3.0 > support);
    }

    /// microlp agrees with the dense solver on a small program, and reports
    /// an infeasible one as failed.
    #[cfg(feature = "microlp")]
    #[test]
    fn microlp_backend() {
        let a = DMatrix::from_row_slice(2, 3, &[1.0, 0.0, 1.0, 0.0, 1.0, 1.0]);
        let mut lp = Lp {
            c: vec![1.0, 0.0, 0.0],
            a,
            b: vec![0.5, -0.25],
            lower: vec![-1.0; 3],
            upper: vec![1.0; 3],
        };
        let LpResult::Optimal { x, y } = large::solve(&lp) else {
            panic!("feasible program");
        };
        assert!((x[0] + 0.25).abs() < 1e-9, "{x:?}");
        assert_eq!(y.len(), 2);

        lp.b = vec![3.0, 3.0];
        assert_eq!(large::solve(&lp), LpResult::Failed);
    }

    /// `G ξ = d` with `ξ ∈ [-1, 1]³`, minimising `ξ₁`: the optimum is
    /// limited by the bound on `ξ₂`, not on `ξ₃`.
    #[test]
    fn equality_system_with_three_columns() {
        let a = DMatrix::from_row_slice(2, 3, &[1.0, 0.0, 1.0, 0.0, 1.0, 1.0]);
        let lp = Lp {
            c: vec![1.0, 0.0, 0.0],
            a: a.clone(),
            b: vec![0.5, -0.25],
            lower: vec![-1.0; 3],
            upper: vec![1.0; 3],
        };
        let LpResult::Optimal { x, .. } = solve(&lp) else {
            panic!("feasible program");
        };
        let r = &a * nalgebra::DVector::from_column_slice(&x);
        assert!((r[0] - 0.5).abs() < 1e-9 && (r[1] + 0.25).abs() < 1e-9);
        // ξ₂ = −0.25 − ξ₃ >= −1 caps ξ₃ at 0.75, so ξ₁ = 0.5 − ξ₃ >= −0.25.
        assert!((x[0] + 0.25).abs() < 1e-9, "{x:?}");
    }
}
