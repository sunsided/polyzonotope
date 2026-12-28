//! Zonotopes: affine images of a hypercube, closed under linear maps and Minkowski sums.

pub(crate) mod containment;

use alloc::vec::Vec;

use nalgebra::{DMatrix, DVector};

use crate::interval_matrix::uncertainty_generators;
use crate::reduce::{self, Reduction};
use crate::round::{self, RowErrors};
use crate::{
    Containment, Intersection, Interval, IntervalBox, IntervalMatrix, Polytope, SparsePolyZonotope,
    Witness, hcat,
};

/// `Z = { c + G β | β ∈ [-1, 1]^m }`.
#[derive(Clone, Debug, PartialEq)]
pub struct Zonotope {
    /// Center `c`; its length is the dimension of the set.
    center: DVector<f64>,
    /// `dim × m` generator matrix; one row per entry of [`center`](Self::center).
    generators: DMatrix<f64>,
}

impl Zonotope {
    /// The zonotope with the given center and generators (one per column).
    ///
    /// # Panics
    ///
    /// Panics if `generators` does not have one row per entry of `center`.
    #[must_use]
    pub fn new(center: DVector<f64>, generators: DMatrix<f64>) -> Self {
        assert_eq!(
            center.len(),
            generators.nrows(),
            "generator rows must match dimension"
        );
        Self { center, generators }
    }

    /// Exact conversion of a box: its midpoint as center, half widths on the diagonal.
    ///
    /// With the `sound` feature the half widths are rounded up, so the result
    /// covers the box even when the midpoint is not representable.
    #[must_use]
    pub fn from_box(b: &IntervalBox) -> Self {
        let (c, r): (Vec<f64>, Vec<f64>) = b.0.iter().map(|i| round::mid_rad(i.lo, i.hi)).unzip();

        Self::new(
            DVector::from_vec(c),
            DMatrix::from_diagonal(&DVector::from_vec(r)),
        )
    }

    /// The zonotope with center `center` and generators `generators`, plus one
    /// axis-aligned generator per nonzero rounding-error bound in `errs`.
    fn with_errors(center: DVector<f64>, generators: &DMatrix<f64>, errs: &RowErrors) -> Self {
        Self::new(center, hcat(generators, &errs.generators()))
    }

    /// Center `c`.
    #[must_use]
    pub fn center(&self) -> &DVector<f64> {
        &self.center
    }

    /// Generator matrix `G`, one generator per column and one row per dimension.
    #[must_use]
    pub fn generators(&self) -> &DMatrix<f64> {
        &self.generators
    }

    /// Dimension of the space the set lives in.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.center.len()
    }

    /// Number of generators `m`, the columns of [`generators`](Self::generators).
    #[must_use]
    pub fn num_generators(&self) -> usize {
        self.generators.ncols()
    }

    /// `m / n`, the usual measure of representation size.
    ///
    /// # Panics
    ///
    /// Panics if the set is zero-dimensional, where the order is undefined.
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        reason = "generator counts and dimensions stay far below 2^52"
    )]
    pub fn order(&self) -> f64 {
        assert!(self.dim() > 0, "order of a zero-dimensional zonotope");
        self.num_generators() as f64 / self.dim() as f64
    }

    /// The point `c + G β` for the factor values `beta`, one per generator.
    ///
    /// # Panics
    ///
    /// Panics if `beta` does not have one entry per generator.
    #[must_use]
    pub fn evaluate(&self, beta: &[f64]) -> DVector<f64> {
        &self.center + &self.generators * DVector::from_column_slice(beta)
    }

    /// Exact: `{ M x | x ∈ Z }`.
    ///
    /// # Panics
    ///
    /// Panics if `m` does not have one column per dimension.
    #[must_use]
    pub fn linear_map(&self, m: &DMatrix<f64>) -> Self {
        let mut errs = RowErrors::new(m.nrows());
        let c = round::mat_vec(m, &self.center, &mut errs);
        let g = round::mat_mul(m, &self.generators, &mut errs);

        Self::with_errors(c, &g, &errs)
    }

    /// Exact: `{ x + v | x ∈ Z }`.
    ///
    /// # Panics
    ///
    /// Panics if `v` does not have the set's dimension.
    #[must_use]
    pub fn translate(&self, v: &DVector<f64>) -> Self {
        let mut errs = RowErrors::new(self.dim());
        let c = round::vec_add(&self.center, v, &mut errs);

        Self::with_errors(c, &self.generators, &errs)
    }

    /// Enclosure of `{ M x | M ∈ m, x ∈ Z }` for an interval matrix `m`:
    /// the map by the center matrix, plus a box for the radius, sized by the
    /// interval hull of `Z`.
    ///
    /// # Panics
    ///
    /// Panics if `m` does not have one column per dimension.
    #[must_use]
    pub fn interval_map(&self, m: &IntervalMatrix) -> Self {
        let (center, radius) = m.center_radius();
        let spread = uncertainty_generators(&radius, &self.interval_hull());
        let mapped = self.linear_map(&center);

        Self::new(mapped.center, hcat(&mapped.generators, &spread))
    }

    /// Exact Minkowski sum `{ x + y | x ∈ self, y ∈ o }`: centers add, generators concatenate.
    ///
    /// # Panics
    ///
    /// Panics if the two zonotopes have different dimensions.
    #[must_use]
    pub fn minkowski_sum(&self, o: &Self) -> Self {
        let mut errs = RowErrors::new(self.dim());
        let c = round::vec_add(&self.center, &o.center, &mut errs);

        Self::with_errors(c, &hcat(&self.generators, &o.generators), &errs)
    }

    /// Enclosure with at most `order · dim` generators: the generators with the
    /// smallest `‖g‖₁ − ‖g‖∞` are replaced by a box, as `method` says.
    /// Returns a copy if the zonotope already meets the order.
    ///
    /// With the `sound` feature and [`Reduction::Pca`], up to `dim` generators
    /// for rounding errors come on top.
    ///
    /// # Panics
    ///
    /// Panics if `order < 1`.
    #[must_use]
    pub fn reduce(&self, order: f64, method: Reduction) -> Self {
        self.reduce_with(order, |g, errs| reduce::enclose(g, method, errs))
    }

    /// [`reduce`](Self::reduce) for a set that goes through the linear map `next`
    /// afterwards: turns the box so that it stays small after the map (`WrapMin`,
    /// Xie et al. 2026, arXiv:2612.20655).
    ///
    /// Drops the same generators as [`reduce`](Self::reduce) and tries four boxes:
    /// the axis-aligned one, two turned to suit `next`, and one along the dropped
    /// generators. It keeps the one with the smallest product of widths after
    /// `next`, so after the map the box's product is never larger than with
    /// [`Reduction::Girard`], up to rounding. The kept generators do not count.
    /// Before the map the set can be wider
    /// along the axes, and nothing is promised for the maps after `next`: over many
    /// steps of a linear system with short steps it is about as tight as
    /// [`Reduction::Girard`], and [`Reduction::Pca`] can be tighter or wider.
    ///
    /// Without a known next map, the identity picks the smaller of the boxes of
    /// [`Reduction::Girard`] and [`Reduction::Pca`], by volume.
    ///
    /// Costs a few decompositions of `dim × dim` matrices. With the `sound`
    /// feature, up to `dim` generators for rounding errors come on top.
    ///
    /// # Panics
    ///
    /// Panics if `order < 1`, or if a reduction is needed and `next` does not have
    /// one column per dimension.
    ///
    /// ```
    /// use nalgebra::{DMatrix, DVector};
    /// use polyzonotope::{Reduction, Zonotope};
    ///
    /// // Three generators near the diagonal, before a map that shears.
    /// let z = Zonotope::new(
    ///     DVector::zeros(2),
    ///     DMatrix::from_row_slice(2, 3, &[1.0, 0.8, 0.5, 1.0, 0.7, 0.6]),
    /// );
    /// let next = DMatrix::from_row_slice(2, 2, &[1.0, -1.0, 0.0, 1.0]);
    ///
    /// let area = |z: Zonotope| {
    ///     let hull = z.linear_map(&next).interval_hull();
    ///     hull.0[0].width() * hull.0[1].width()
    /// };
    /// let girard = area(z.reduce(1.0, Reduction::Girard));
    /// assert!(area(z.reduce_for(1.0, &next)) < 0.2 * girard);
    /// ```
    #[must_use]
    pub fn reduce_for(&self, order: f64, next: &DMatrix<f64>) -> Self {
        self.reduce_with(order, |g, errs| reduce::enclose_for(g, next, errs))
    }

    /// The reduction to `order`, with `enclose` for the box around the dropped
    /// generators.
    fn reduce_with(
        &self,
        order: f64,
        enclose: impl FnOnce(&DMatrix<f64>, &mut RowErrors) -> DMatrix<f64>,
    ) -> Self {
        let g = &self.generators;
        let Some((kept, dropped)) = reduce::select(g.ncols(), self.dim(), order, |j| {
            reduce::girard_metric(g.column(j).iter())
        }) else {
            return self.clone();
        };

        let mut errs = RowErrors::new(self.dim());
        let dropped = g.select_columns(&dropped);
        let enclosure = enclose(&dropped, &mut errs);

        Self::with_errors(
            self.center.clone(),
            &hcat(&g.select_columns(&kept), &enclosure),
            &errs,
        )
    }

    /// Whether the zonotope meets the polytope `p`; see
    /// [`SparsePolyZonotope::intersection`]. Against a single halfspace the
    /// answer is definite without any splits, up to rounding at the boundary.
    ///
    /// # Panics
    ///
    /// Panics if a facet normal does not have the zonotope's dimension. With the
    /// `sound` feature, also panics if a facet normal has a NaN or infinite entry.
    #[must_use]
    pub fn intersection(&self, p: &Polytope, max_splits: usize) -> Intersection {
        SparsePolyZonotope::from_zonotope(self).intersection(p, max_splits)
    }

    /// A point of the zonotope that lies in the polytope `p`; see
    /// [`SparsePolyZonotope::intersection_witness`].
    ///
    /// The witness has no dependent factors: its
    /// [`beta`](Witness::beta) holds one value per generator, so
    /// [`evaluate`](Self::evaluate) on it gives the point.
    ///
    /// # Panics
    ///
    /// Panics if a facet normal does not have the zonotope's dimension. With the
    /// `sound` feature, also panics if a facet normal has a NaN or infinite entry.
    #[must_use]
    pub fn intersection_witness(&self, p: &Polytope, max_splits: usize) -> Option<Witness> {
        // `from_zonotope` turns generator `j` into the dependent factor `ids()[j]`.
        let w = SparsePolyZonotope::from_zonotope(self).intersection_witness(p, max_splits)?;

        Some(Witness {
            alpha: Vec::new(),
            beta: w.alpha,
            point: w.point,
        })
    }

    /// Whether the zonotope lies inside the polytope `p`; see
    /// [`SparsePolyZonotope::containment`]. The answer is definite without
    /// any splits, up to rounding at the boundary.
    ///
    /// # Panics
    ///
    /// Panics if a facet normal does not have the zonotope's dimension. With the
    /// `sound` feature, also panics if a facet normal has a NaN or infinite entry.
    #[must_use]
    pub fn containment(&self, p: &Polytope, max_splits: usize) -> Containment {
        SparsePolyZonotope::from_zonotope(self).containment(p, max_splits)
    }

    /// Vertices of a 2-D zonotope in counter-clockwise order, for drawing.
    ///
    /// Sorts the generators by angle and walks around the boundary, adding
    /// each one twice. Computed in plain `f64`, so it is an outline, not an
    /// enclosure. A zonotope without nonzero generators gives its center.
    ///
    /// # Panics
    ///
    /// Panics if the zonotope is not two-dimensional.
    #[must_use]
    pub fn polygon(&self) -> Vec<[f64; 2]> {
        assert_eq!(self.dim(), 2, "polygon needs a two-dimensional zonotope");
        // Point every generator into the half plane of angles in [0, π), then sort by angle.
        let mut gens: Vec<[f64; 2]> = self
            .generators
            .column_iter()
            .filter(|g| g[0] != 0.0 || g[1] != 0.0)
            .map(|g| {
                if g[1] < 0.0 || (g[1] == 0.0 && g[0] < 0.0) {
                    [-g[0], -g[1]]
                } else {
                    [g[0], g[1]]
                }
            })
            .collect();
        // Within a half plane, a comes first when b lies counter-clockwise of it.
        gens.sort_by(|a, b| {
            let cross = a[0] * b[1] - a[1] * b[0];
            // `>`/`<`, not `total_cmp`, so that -0.0 and 0.0 both count as parallel.
            if cross > 0.0 {
                core::cmp::Ordering::Less
            } else if cross < 0.0 {
                core::cmp::Ordering::Greater
            } else {
                core::cmp::Ordering::Equal
            }
        });

        // Start at the lowest vertex, c − Σ g, then go up the right side and down the left.
        let mut p = [self.center[0], self.center[1]];
        for g in &gens {
            p = [p[0] - g[0], p[1] - g[1]];
        }
        let mut vertices = alloc::vec![p];
        for sign in [2.0, -2.0] {
            for g in &gens {
                p = [p[0] + sign * g[0], p[1] + sign * g[1]];
                vertices.push(p);
            }
        }
        if !gens.is_empty() {
            vertices.pop(); // back at the start
        }

        vertices
    }

    /// Tight interval enclosure (rounded outward with the `sound` feature).
    #[must_use]
    pub fn interval_hull(&self) -> IntervalBox {
        IntervalBox(
            (0..self.dim())
                .map(|i| {
                    let r = round::abs_sum_up(self.generators.row(i).iter());
                    Interval::point(self.center[i]) + Interval::new(-r, r)
                })
                .collect(),
        )
    }
}
