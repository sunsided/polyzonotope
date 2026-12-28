//! Proven point and zonotope containment in a zonotope.
//!
//! Containment of one zonotope in another is co-NP-complete in general
//! (Kulmburg & Althoff 2021), so the checks here are three-valued. `Inside`
//! comes from a Sadraddini–Tedrake certificate `Γ`, which is sufficient but
//! not necessary; `NotInside` comes from a separating direction, which always
//! exists when containment fails. Candidates come from cheap linear algebra
//! first, then from linear programs, then, if asked for, from a depth-first
//! search over the inner zonotope's vertices (Kulmburg, Brkan & Althoff,
//! ECC 2024). Every candidate is checked by `certify` before it counts.

use alloc::vec;
use alloc::vec::Vec;

use nalgebra::{DMatrix, DVector};

use crate::certify::{self, Basis, exact};
use crate::lp::{self, Lp, LpResult};
use crate::{Containment, Interval, Zonotope, hcat};

/// Most facet normals tried as separating directions; above it they are sampled.
const MAX_FACETS: usize = 20_000;

/// Facet normals sampled when there are more than [`MAX_FACETS`].
const SAMPLED_FACETS: usize = 2_000;

impl Zonotope {
    /// Whether the point `p` lies in the zonotope.
    ///
    /// [`Containment::Inside`] and [`Containment::NotInside`] are proofs about
    /// the zonotope as stored, rigorous with the `sound` feature;
    /// [`Containment::Unknown`] means neither could be shown, which happens
    /// for points on or very near the boundary, for zonotopes whose
    /// generators do not span the space, and for values that are not finite
    /// or exceed `1e150` in magnitude.
    ///
    /// # Panics
    ///
    /// Panics if `p` does not have the zonotope's dimension.
    #[must_use]
    pub fn contains_point(&self, p: &DVector<f64>) -> Containment {
        assert_eq!(p.len(), self.dim(), "point must match the dimension");
        let inner = Inner {
            center: p.iter().map(|&x| exact(x)).collect(),
            generators: DMatrix::zeros(self.dim(), 0),
        };

        Outer::new(self, 0.0).decide(&inner, 0)
    }

    /// Whether the zonotope lies inside `outer` widened by `tolerance`, i.e.
    /// in `outer ⊕ [-tolerance, tolerance]ⁿ`.
    ///
    /// `Inside` comes from a Sadraddini–Tedrake certificate, a sufficient
    /// condition that is exact when `outer` is a parallelotope and otherwise
    /// within a factor `√(m + 1)` of the true scale for `m` generators of
    /// this zonotope. `NotInside` comes from a direction in which this
    /// zonotope reaches further than `outer`. Both are proofs about the sets
    /// as stored, rigorous with the `sound` feature. Sets that touch, or fit
    /// with almost no room to spare, mostly give [`Containment::Unknown`];
    /// a small `tolerance` helps. Values that are not finite, or exceed
    /// `1e150` in magnitude, give `Unknown` as well.
    ///
    /// `max_nodes` bounds an exact depth-first search over this zonotope's
    /// vertices, tried when the certificate is not found; it costs one small
    /// linear program per node and needs up to `2^m` nodes. 0 switches it off.
    ///
    /// # Panics
    ///
    /// Panics if the dimensions differ, or if `tolerance` is negative or not finite.
    #[must_use]
    pub fn zonotope_containment(
        &self,
        outer: &Zonotope,
        tolerance: f64,
        max_nodes: usize,
    ) -> Containment {
        assert_eq!(self.dim(), outer.dim(), "dimensions must match");
        assert!(
            tolerance.is_finite() && tolerance >= 0.0,
            "tolerance must be finite and non-negative, got {tolerance}"
        );
        let inner = Inner {
            center: self.center().iter().map(|&x| exact(x)).collect(),
            generators: self.generators().clone(),
        };

        Outer::new(outer, tolerance).decide(&inner, max_nodes)
    }
}

/// The set to be placed inside: a center enclosure and exact generators.
pub(crate) struct Inner {
    /// Enclosure of the center.
    pub(crate) center: Vec<Interval>,
    /// Generators, one per column.
    pub(crate) generators: DMatrix<f64>,
}

/// The containing zonotope, widened by the tolerance, with its basis.
pub(crate) struct Outer {
    /// Center enclosure.
    center: Vec<Interval>,
    /// Generators, followed by `tolerance · eᵢ` for a positive tolerance.
    generators: DMatrix<f64>,
    /// Columns of `generators` that absorb residuals, if they span the space.
    basis: Option<Basis>,
    /// A second basis from the zonotope's own generators when there is a
    /// tolerance: a tiny tolerance makes its own basis absorb poorly.
    fallback: Option<Basis>,
}

impl Outer {
    /// `z ⊕ [-tolerance, tolerance]ⁿ`.
    pub(crate) fn new(z: &Zonotope, tolerance: f64) -> Self {
        let (n, m) = z.generators().shape();
        // With a tolerance, its generators `δ eᵢ` form the basis: their rows
        // have slack where the zonotope's own rows may be full.
        let (generators, basis, fallback) = if tolerance > 0.0 {
            let g = hcat(z.generators(), &(DMatrix::identity(n, n) * tolerance));
            let basis = Basis::with_columns(&g, (m..m + n).collect());
            let fallback = Basis::new(z.generators());
            (g, basis, fallback)
        } else {
            let g = z.generators().clone();
            let basis = Basis::new(&g);
            (g, basis, None)
        };

        Self {
            center: z.center().iter().map(|&x| exact(x)).collect(),
            generators,
            basis,
            fallback,
        }
    }

    /// Whether `gamma` passes the check with either basis.
    fn certifies(&self, columns: &[Vec<Interval>], gamma: &DMatrix<f64>) -> bool {
        [&self.basis, &self.fallback]
            .into_iter()
            .flatten()
            .any(|b| certify::check_inside(&self.generators, b, columns, gamma))
    }

    /// Dimension.
    fn dim(&self) -> usize {
        self.center.len()
    }

    /// Decides `inner ⊆ self`: certificates first, then separations, then
    /// the vertex search within `max_nodes` nodes.
    pub(crate) fn decide(&self, inner: &Inner, max_nodes: usize) -> Containment {
        let tame = |x: &Interval| certify::tame(x.lo) && certify::tame(x.hi);
        if !(self.center.iter().all(tame)
            && inner.center.iter().all(tame)
            && self.generators.iter().all(|&x| certify::tame(x))
            && inner.generators.iter().all(|&x| certify::tame(x)))
        {
            return Containment::Unknown;
        }
        let columns = self.columns(inner);
        let mut directions = axes(self.dim());

        if let Some(basis) = &self.basis {
            for gamma in [
                self.by_matching(basis, &columns),
                self.by_basis(basis, &columns),
                self.by_pseudo_inverse(&columns),
            ]
            .into_iter()
            .flatten()
            {
                if self.certifies(&columns, &gamma) {
                    return Containment::Inside;
                }
            }
        }
        if self.separated(inner, &directions) {
            return Containment::NotInside;
        }

        directions.clear();
        if let Some(gamma) = self.by_column_programs(&columns, &mut directions)
            && self.certifies(&columns, &gamma)
        {
            return Containment::Inside;
        }
        if let Some(gamma) = self.by_joint_program(&columns, &mut directions)
            && self.certifies(&columns, &gamma)
        {
            return Containment::Inside;
        }
        directions.extend(self.left_null_directions());
        directions.extend(self.facet_normals());
        if self.separated(inner, &directions) {
            return Containment::NotInside;
        }

        if max_nodes > 0 {
            return self.vertex_search(inner, max_nodes);
        }

        Containment::Unknown
    }

    /// The columns `[G₁, c₁ − c₂]` the certificate must reproduce.
    fn columns(&self, inner: &Inner) -> Vec<Vec<Interval>> {
        let mut columns: Vec<Vec<Interval>> = inner
            .generators
            .column_iter()
            .map(|g| g.iter().map(|&x| exact(x)).collect())
            .collect();
        columns.push(
            inner
                .center
                .iter()
                .zip(&self.center)
                .map(|(&a, &b)| a - b)
                .collect(),
        );

        columns
    }

    /// Whether any of `directions`, or its negation, separates `inner`.
    fn separated(&self, inner: &Inner, directions: &[Vec<f64>]) -> bool {
        directions.iter().any(|y| {
            let negated: Vec<f64> = y.iter().map(|v| -v).collect();
            [y.as_slice(), &negated].into_iter().any(|d| {
                certify::separates(
                    (&inner.center, &inner.generators),
                    (&self.center, &self.generators),
                    0.0,
                    d,
                )
            })
        })
    }

    /// Candidate (a₀): each column of `[G₁, c₁ − c₂]` that is a multiple
    /// `λ g_i` of an outer generator maps to `λ` in row `i`; the rest are
    /// solved on the basis. Exact, with no residual, when the inner set is
    /// built from the outer set's own generators, e.g. a copy of it.
    fn by_matching(&self, basis: &Basis, columns: &[Vec<Interval>]) -> Option<DMatrix<f64>> {
        let mut gamma = self.by_basis(basis, columns)?;
        let mut load = vec![0.0_f64; gamma.nrows()];
        for (j, v) in columns.iter().enumerate() {
            let v: Vec<f64> = v.iter().map(|&x| mid(x)).collect();
            if v.iter().all(|&x| x == 0.0) {
                gamma.set_column(j, &DVector::zeros(gamma.nrows()));
                continue;
            }
            // Among parallel generators, the one whose row is least loaded.
            let best = self
                .generators
                .column_iter()
                .enumerate()
                .filter_map(|(i, g)| {
                    let g: Vec<f64> = g.iter().copied().collect();

                    Some((i, multiple(&g, &v)?))
                })
                // Rounded up, as the check sums the rows.
                .filter(|&(i, lambda)| crate::round::add_up(load[i], lambda.abs()) <= 1.0)
                .min_by(|a, b| (load[a.0] + a.1.abs()).total_cmp(&(load[b.0] + b.1.abs())));
            let Some((i, lambda)) = best else {
                continue;
            };
            load[i] = crate::round::add_up(load[i], lambda.abs());
            let mut column = DVector::zeros(gamma.nrows());
            column[i] = lambda;
            gamma.set_column(j, &column);
        }

        Some(gamma)
    }

    /// Candidate (a): `Γ = B⁻¹ [G₁, c₁ − c₂]` on the basis rows, zero
    /// elsewhere; exact when the outer zonotope is a parallelotope.
    fn by_basis(&self, basis: &Basis, columns: &[Vec<Interval>]) -> Option<DMatrix<f64>> {
        let b = self.generators.select_columns(&basis.cols);
        let solved = b.lu().solve(&midpoints(columns))?;
        let mut gamma = DMatrix::zeros(self.generators.ncols(), columns.len());
        for (k, &row) in basis.cols.iter().enumerate() {
            gamma.set_row(row, &solved.row(k));
        }

        Some(gamma)
    }

    /// Candidate (b): `Γ = G₂⁺ [G₁, c₁ − c₂]`, the least-norm solution.
    fn by_pseudo_inverse(&self, columns: &[Vec<Interval>]) -> Option<DMatrix<f64>> {
        let pinv = self.generators.clone().pseudo_inverse(1e-12).ok()?;

        Some(pinv * midpoints(columns))
    }

    /// Candidate (b′): one feasibility program `G₂ ξ = v, ξ ∈ [-1, 1]` per
    /// column. Infeasible columns contribute their Farkas directions.
    fn by_column_programs(
        &self,
        columns: &[Vec<Interval>],
        directions: &mut Vec<Vec<f64>>,
    ) -> Option<DMatrix<f64>> {
        let m = self.generators.ncols();
        let mut gamma = DMatrix::zeros(m, columns.len());
        let mut complete = true;
        for (j, v) in columns.iter().enumerate() {
            let lp = Lp {
                c: vec![0.0; m],
                a: self.generators.clone(),
                b: v.iter().map(|x| mid(*x)).collect(),
                lower: vec![-1.0; m],
                upper: vec![1.0; m],
            };
            match lp::solve(&lp) {
                LpResult::Optimal { x, .. } => gamma.set_column(j, &DVector::from_vec(x)),
                LpResult::Infeasible { y } => {
                    directions.push(y);
                    complete = false;
                }
                LpResult::Failed => complete = false,
            }
        }

        complete.then_some(gamma)
    }

    /// Candidate (c): the Sadraddini–Tedrake program, minimising the largest
    /// row sum `t` of `|Γ|` subject to `G₂ Γ = [G₁, c₁ − c₂]`, with
    /// `Γ = P − N` and `P, N ∈ [0, 1]`. Its duals contribute directions.
    ///
    /// Minimising `t` already leaves every row the most slack any `Γ` can,
    /// `1 − t`, for absorbing the residual, so shrinking the row budget and
    /// solving again, as feasibility programs need, gains nothing here.
    #[expect(
        clippy::many_single_char_names,
        reason = "n, m, k, a, b, c, t follow the program's notation"
    )]
    fn by_joint_program(
        &self,
        columns: &[Vec<Interval>],
        directions: &mut Vec<Vec<f64>>,
    ) -> Option<DMatrix<f64>> {
        let (n, m) = self.generators.shape();
        let k = columns.len();
        let cells = m * k;
        // Variables: P (cells), N (cells), w (m), t (1).
        let vars = 2 * cells + m + 1;
        let rows = n * k + m;
        let t = vars - 1;
        let mut a = DMatrix::zeros(rows, vars);
        let mut b = vec![0.0; rows];
        for j in 0..k {
            for r in 0..n {
                let row = j * n + r;
                b[row] = mid(columns[j][r]);
                for i in 0..m {
                    a[(row, j * m + i)] = self.generators[(r, i)];
                    a[(row, cells + j * m + i)] = -self.generators[(r, i)];
                }
            }
        }
        for i in 0..m {
            let row = n * k + i;
            for j in 0..k {
                a[(row, j * m + i)] = 1.0;
                a[(row, cells + j * m + i)] = 1.0;
            }
            a[(row, 2 * cells + i)] = 1.0;
            a[(row, t)] = -1.0;
        }
        let mut c = vec![0.0; vars];
        c[t] = 1.0;
        let mut upper = vec![1.0; vars];
        upper[t] = 1.0;
        let lp = Lp {
            c,
            a,
            b,
            lower: vec![0.0; vars],
            upper,
        };

        let (x, y) = match lp::solve(&lp) {
            LpResult::Optimal { x, y } => (Some(x), y),
            LpResult::Infeasible { y } => (None, y),
            LpResult::Failed => return None,
        };
        let dual = DMatrix::from_fn(n, k, |r, j| y[j * n + r]);
        directions.extend(dual.column_iter().map(|col| col.iter().copied().collect()));
        if let Some(u) = dual.svd(true, false).u {
            directions.push(u.column(0).iter().copied().collect());
        }

        let x = x?;
        Some(DMatrix::from_fn(m, k, |i, j| {
            x[j * m + i] - x[cells + j * m + i]
        }))
    }

    /// Directions orthogonal to every generator, when they do not span the
    /// space: they separate anything that leaves the affine hull.
    fn left_null_directions(&self) -> Vec<Vec<f64>> {
        if self.basis.is_some() {
            return Vec::new();
        }
        let gram = &self.generators * self.generators.transpose();
        let eigen = gram.symmetric_eigen();
        let top = eigen
            .eigenvalues
            .iter()
            .fold(0.0_f64, |a, v| a.max(v.abs()));

        (0..self.dim())
            .filter(|&i| eigen.eigenvalues[i].abs() <= 1e-12 * top.max(1.0))
            .map(|i| eigen.eigenvectors.column(i).iter().copied().collect())
            .collect()
    }

    /// Normals of the outer zonotope's facets, from every `n − 1` of its
    /// generators, or a deterministic sample of them when there are too many.
    fn facet_normals(&self) -> Vec<Vec<f64>> {
        let (n, m) = self.generators.shape();
        if n == 0 || m + 1 < n {
            return Vec::new();
        }
        if n == 1 {
            return vec![vec![1.0]];
        }

        let subsets: Vec<Vec<usize>> = if binomial(m, n - 1) <= MAX_FACETS as u128 {
            combinations(m, n - 1)
        } else {
            sample_subsets(m, n - 1, SAMPLED_FACETS)
        };

        subsets
            .iter()
            .filter_map(|s| cross_product(&self.generators.select_columns(s)))
            .collect()
    }

    /// Depth-first search over the inner zonotope's vertices: a node fixes
    /// the signs of the first `k` generators, and is settled when its point
    /// plus the remaining generators provably fits, or when its point
    /// provably does not.
    fn vertex_search(&self, inner: &Inner, max_nodes: usize) -> Containment {
        let Some(basis) = &self.basis else {
            return Containment::Unknown;
        };
        let m = inner.generators.ncols();
        let mut norms: Vec<(usize, f64)> = Vec::with_capacity(m);
        for (j, g) in inner.generators.column_iter().enumerate() {
            let column: Vec<Interval> = g.iter().map(|&x| exact(x)).collect();
            let Some(norm) = self.norm_up(basis, &column) else {
                return Containment::Unknown;
            };
            norms.push((j, norm));
        }
        norms.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut rest = vec![0.0; m + 1];
        for k in (0..m).rev() {
            rest[k] = crate::round::add_up(rest[k + 1], norms[k].1);
        }

        let mut stack = vec![(0_usize, inner.center.clone())];
        let mut nodes = 0;
        while let Some((k, point)) = stack.pop() {
            nodes += 1;
            if nodes > max_nodes {
                return Containment::Unknown;
            }

            let offset: Vec<Interval> = point
                .iter()
                .zip(&self.center)
                .map(|(&a, &b)| a - b)
                .collect();
            let norm = self.norm_up(basis, &offset);
            if norm.is_some_and(|v| crate::round::add_up(v, rest[k]) <= 1.0) {
                continue;
            }
            if self.point_outside(&point) {
                return Containment::NotInside;
            }
            if k == m {
                return Containment::Unknown;
            }

            let g = inner.generators.column(norms[k].0);
            for sign in [1.0, -1.0] {
                let next = point
                    .iter()
                    .zip(g.iter())
                    .map(|(&p, &v)| p + exact(sign * v))
                    .collect();
                stack.push((k + 1, next));
            }
        }

        Containment::Inside
    }

    /// An upper bound of the outer zonotope's norm of `v`, the smallest `s`
    /// with `v ∈ s · G₂ [-1, 1]^m`: `‖ξ‖∞` plus the absorbed residual of a
    /// solution of `min ‖ξ‖∞` subject to `G₂ ξ = v`.
    #[expect(
        clippy::many_single_char_names,
        reason = "n, m, s, a, b, c, v follow the program's notation"
    )]
    fn norm_up(&self, basis: &Basis, v: &[Interval]) -> Option<f64> {
        let (n, m) = self.generators.shape();
        // Variables: ξ (m) in [-2, 2], s in [0, 2], slacks for ξ <= s and −ξ <= s.
        let vars = 3 * m + 1;
        let s = m;
        let mut a = DMatrix::zeros(n + 2 * m, vars);
        let mut b = vec![0.0; n + 2 * m];
        for r in 0..n {
            b[r] = mid(v[r]);
            for i in 0..m {
                a[(r, i)] = self.generators[(r, i)];
            }
        }
        for i in 0..m {
            a[(n + i, i)] = 1.0;
            a[(n + i, s)] = -1.0;
            a[(n + i, m + 1 + i)] = 1.0;
            a[(n + m + i, i)] = -1.0;
            a[(n + m + i, s)] = -1.0;
            a[(n + m + i, 2 * m + 1 + i)] = 1.0;
        }
        let mut c = vec![0.0; vars];
        c[s] = 1.0;
        let mut lower = vec![-2.0; m];
        lower.extend(core::iter::repeat_n(0.0, 2 * m + 1));
        let mut upper = vec![2.0; m + 1];
        upper.extend(core::iter::repeat_n(4.0, 2 * m));
        let LpResult::Optimal { x, .. } = lp::solve(&Lp {
            c,
            a,
            b,
            lower,
            upper,
        }) else {
            return None;
        };

        let xi = &x[..m];
        if !xi.iter().all(|v| v.abs() <= 2.0) {
            return None;
        }
        let residual: Vec<Interval> = (0..n)
            .map(|r| {
                let image = self
                    .generators
                    .row(r)
                    .iter()
                    .zip(xi)
                    .fold(exact(0.0), |acc, (&g, &x)| acc + exact(g) * exact(x));
                v[r] - image
            })
            .collect();
        let biggest = xi.iter().fold(0.0_f64, |acc, x| acc.max(x.abs()));

        Some(crate::round::add_up(biggest, basis.absorbed(&residual)))
    }

    /// Whether the point enclosed by `point` provably lies outside, by the
    /// Farkas direction of `G₂ ξ = point − c₂` over `ξ ∈ [-1, 1]`.
    pub(crate) fn point_outside(&self, point: &[Interval]) -> bool {
        let m = self.generators.ncols();
        let lp = Lp {
            c: vec![0.0; m],
            a: self.generators.clone(),
            b: point
                .iter()
                .zip(&self.center)
                .map(|(p, c)| mid(*p) - mid(*c))
                .collect(),
            lower: vec![-1.0; m],
            upper: vec![1.0; m],
        };
        let LpResult::Infeasible { y } = lp::solve(&lp) else {
            return false;
        };
        let single = Inner {
            center: point.to_vec(),
            generators: DMatrix::zeros(point.len(), 0),
        };

        self.separated(&single, &[y])
    }
}

/// The `λ` with `v = λ g` exactly in `f64`, if there is one.
fn multiple(g: &[f64], v: &[f64]) -> Option<f64> {
    let k = (0..g.len()).max_by(|&a, &b| g[a].abs().total_cmp(&g[b].abs()))?;
    if g[k] == 0.0 {
        return None;
    }
    let lambda = v[k] / g[k];

    g.iter()
        .zip(v)
        .all(|(&gi, &vi)| {
            #[expect(
                clippy::float_cmp,
                reason = "only an exact multiple is free of residual"
            )]
            let exact = gi * lambda == vi;
            exact
        })
        .then_some(lambda)
}

/// The midpoint of `x`.
fn mid(x: Interval) -> f64 {
    f64::midpoint(x.lo, x.hi)
}

/// The midpoints of `columns` as a matrix, one column each.
fn midpoints(columns: &[Vec<Interval>]) -> DMatrix<f64> {
    let n = columns.first().map_or(0, Vec::len);
    DMatrix::from_fn(n, columns.len(), |i, j| mid(columns[j][i]))
}

/// The coordinate axes of `Rⁿ`.
fn axes(n: usize) -> Vec<Vec<f64>> {
    (0..n)
        .map(|i| (0..n).map(|k| if k == i { 1.0 } else { 0.0 }).collect())
        .collect()
}

/// `C(n, k)`, saturating.
fn binomial(n: usize, k: usize) -> u128 {
    let k = k.min(n - k.min(n));
    (0..k).fold(1_u128, |acc, i| {
        acc.saturating_mul((n - i) as u128) / (i as u128 + 1)
    })
}

/// Every `k`-subset of `0..n`, in lexicographic order.
fn combinations(n: usize, k: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    let mut idx: Vec<usize> = (0..k).collect();
    loop {
        out.push(idx.clone());
        let Some(i) = (0..k).rev().find(|&i| idx[i] < n - k + i) else {
            return out;
        };
        idx[i] += 1;
        for j in i + 1..k {
            idx[j] = idx[j - 1] + 1;
        }
    }
}

/// `count` `k`-subsets of `0..n` from a fixed xorshift sequence, so results
/// are reproducible.
fn sample_subsets(n: usize, k: usize, count: usize) -> Vec<Vec<usize>> {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    (0..count)
        .map(|_| {
            let mut pool: Vec<usize> = (0..n).collect();
            for i in 0..k {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "the remainder is below n, which fits in usize"
                )]
                let j = i + (next() % (n - i) as u64) as usize;
                pool.swap(i, j);
            }
            pool.truncate(k);
            pool
        })
        .collect()
}

/// The generalised cross product of the `n − 1` columns of `m`: the vector
/// orthogonal to all of them, from the signed maximal minors; `None` if the
/// columns are dependent.
fn cross_product(m: &DMatrix<f64>) -> Option<Vec<f64>> {
    let n = m.nrows();
    let normal: Vec<f64> = (0..n)
        .map(|k| {
            let minor = m.clone().remove_row(k);
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            sign * minor.determinant()
        })
        .collect();

    normal.iter().any(|&v| v != 0.0).then_some(normal)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `C(5, 2) = 10`, and the lexicographic enumeration produces them all.
    #[test]
    fn combinations_and_binomial_agree() {
        assert_eq!(binomial(5, 2), 10);
        assert_eq!(combinations(5, 2).len(), 10);
        assert_eq!(combinations(3, 3), vec![vec![0, 1, 2]]);
    }

    /// The joint program alone certifies a dense image `G₂ Γ₀` in six
    /// dimensions with twelve outer generators, a program of 66 rows and
    /// 229 columns.
    #[test]
    fn joint_program_in_six_dimensions() {
        let g2 = DMatrix::from_fn(6, 12, |i, j| {
            if i == j {
                1.0
            } else {
                f64::from(u32::try_from((3 * i + 5 * j) % 7).expect("small")) / 7.0 - 0.4
            }
        });
        let gamma0 = DMatrix::from_fn(12, 8, |i, j| {
            (f64::from(u32::try_from((7 * i + 3 * j) % 11).expect("small")) - 5.2) / 60.0
        });
        let outer = Outer::new(&Zonotope::new(DVector::zeros(6), g2.clone()), 0.0);
        let inner = Inner {
            center: vec![exact(0.0); 6],
            generators: &g2 * gamma0,
        };
        let columns = outer.columns(&inner);
        let basis = outer.basis.as_ref().expect("full rank");

        let gamma = outer
            .by_joint_program(&columns, &mut Vec::new())
            .expect("the program solves");
        assert!(certify::check_inside(
            &outer.generators,
            basis,
            &columns,
            &gamma
        ));
    }

    /// The cross product of `e₁` and `e₂` in 3-D is `e₃`.
    #[test]
    fn cross_product_of_axes() {
        let m = DMatrix::from_row_slice(3, 2, &[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        let normal = cross_product(&m).expect("independent");
        assert_eq!(normal, vec![0.0, 0.0, 1.0]);
    }
}
