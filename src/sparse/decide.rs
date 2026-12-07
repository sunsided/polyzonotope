//! Three-valued intersection and containment checks against polytopes.

use alloc::vec;
use alloc::vec::Vec;

use nalgebra::DMatrix;

use crate::round;
use crate::zonotope::containment::{Inner, Outer};
use crate::{
    Containment, FactorId, Halfspace, Intersection, Interval, IntervalBox, Polytope,
    SparsePolyZonotope, Witness, Zonotope,
};

impl SparsePolyZonotope {
    /// Whether the set meets the polytope `p`, refined by splitting.
    ///
    /// A piece is discarded when the sound lower bound of `aᵀ x` over it is
    /// strictly above `d` for some facet `aᵀ x <= d`. A piece whose witness
    /// point lies in `p` gives [`Intersection::Intersects`]; any other piece is
    /// split along its heaviest factor. At most `max_splits` splits are made
    /// in total. Factors with an exponent above the limit of
    /// [`split`](Self::split) are never split; a piece with no factor left
    /// that `split` accepts gives `Unknown`.
    ///
    /// # Panics
    ///
    /// Panics if a facet normal does not have the set's dimension. With the
    /// `sound` feature, also panics if a facet normal has a NaN or infinite entry.
    #[must_use]
    pub fn intersection(&self, p: &Polytope, max_splits: usize) -> Intersection {
        let found = self.branch_and_bound(p, max_splits, |piece| {
            piece
                .set
                .candidates(p)
                .iter()
                .any(|(alpha, beta)| p.contains(&piece.set.evaluate(alpha, beta), 0.0))
                .then_some(())
        });

        match found {
            Ok(()) => Intersection::Intersects,
            Err(verdict) => verdict,
        }
    }

    /// A point of the set that lies in the polytope `p`, with the factor
    /// values that give it; see [`Witness`].
    ///
    /// Runs the same branch and bound as [`intersection`](Self::intersection),
    /// but evaluates each candidate point on this set rather than on the split
    /// piece, and accepts it only if its enclosure lies in every facet of `p`.
    /// With the `sound` feature that check is rounded outward, so the witness
    /// certifies the intersection; a point too close to the boundary for the
    /// rounding is not accepted. `None` means the set is disjoint from `p` or
    /// no certified point was found within `max_splits` splits; ask
    /// [`intersection`](Self::intersection) which one.
    ///
    /// # Panics
    ///
    /// Panics if a facet normal does not have the set's dimension. With the
    /// `sound` feature, also panics if a facet normal has a NaN or infinite entry.
    #[must_use]
    pub fn intersection_witness(&self, p: &Polytope, max_splits: usize) -> Option<Witness> {
        let independent = self.gi.ncols();
        self.branch_and_bound(p, max_splits, |piece| {
            piece
                .set
                .candidates(p)
                .into_iter()
                .find_map(|(alpha, beta)| {
                    self.certify(p, piece.original(&alpha), beta[..independent].to_vec())
                })
        })
        .ok()
    }

    /// Splits the set until `found` accepts a piece that may meet `p`.
    ///
    /// Pieces that lie beyond a facet of `p` are discarded. Gives
    /// [`Intersection::Disjoint`] once every piece is discarded, and
    /// [`Intersection::Unknown`] when the `max_splits` budget runs out or a
    /// piece has no factor left to split.
    fn branch_and_bound<W>(
        &self,
        p: &Polytope,
        max_splits: usize,
        mut found: impl FnMut(&Piece) -> Option<W>,
    ) -> Result<W, Intersection> {
        let mut pieces = vec![Piece::whole(self)];
        let mut splits = 0;
        while let Some(piece) = pieces.pop() {
            if p.facets.iter().any(|h| piece.set.lies_beyond(h)) {
                continue;
            }

            if let Some(w) = found(&piece) {
                return Ok(w);
            }

            let Some(factor) = piece.set.heaviest_factor(None) else {
                return Err(Intersection::Unknown);
            };
            if splits == max_splits {
                return Err(Intersection::Unknown);
            }

            splits += 1;
            let (lower, upper) = piece.split(factor);
            pieces.push(lower);
            pieces.push(upper);
        }

        Err(Intersection::Disjoint)
    }

    /// The witness at factor values `alpha` and `beta` of this set, if the
    /// enclosure of its point lies in every facet of `p`.
    fn certify(&self, p: &Polytope, alpha: Vec<f64>, beta: Vec<f64>) -> Option<Witness> {
        let point = self.point_enclosure(&alpha, &beta);
        let bounds: Vec<(f64, f64)> = point.0.iter().map(|i| (i.lo, i.hi)).collect();
        if !p
            .facets
            .iter()
            .all(|h| round::dot_up(&h.normal, &bounds) <= h.offset)
        {
            return None;
        }

        Some(Witness { alpha, beta, point })
    }

    /// A box around the point of the set at factor values `alpha` (one per
    /// [`ids`](Self::ids) entry) and `beta` (one per independent generator).
    ///
    /// With the `sound` feature the box is rounded outward, so the exact
    /// point lies in it; without it the box is the point evaluated in plain
    /// `f64`. Unlike [`evaluate`](Self::evaluate), it never calls `f64::powi`.
    ///
    /// # Panics
    ///
    /// Panics if `alpha` or `beta` has the wrong length, or holds a value
    /// outside `[-1, 1]` or NaN, since the box would then not surround a
    /// point of the set. With `sound`, panics if a coefficient the point
    /// uses is not finite, like the rest of the set arithmetic.
    #[must_use]
    pub fn point_enclosure(&self, alpha: &[f64], beta: &[f64]) -> IntervalBox {
        assert_eq!(alpha.len(), self.id.len(), "one α per factor");
        assert_eq!(
            beta.len(),
            self.gi.ncols(),
            "one β per independent generator"
        );
        assert!(
            alpha.iter().chain(beta).all(|x| (-1.0..=1.0).contains(x)),
            "factor values must lie in [-1, 1]"
        );
        let bounds = round::point_bounds(&self.c, &self.g, &self.gi, &self.e, alpha, beta);

        IntervalBox(
            bounds
                .iter()
                .map(|&(lo, hi)| Interval::new(lo, hi))
                .collect(),
        )
    }

    /// Whether the set lies inside the zonotope `outer` widened by
    /// `tolerance`, i.e. in `outer ⊕ [-tolerance, tolerance]ⁿ`, refined by
    /// splitting.
    ///
    /// Each piece is enclosed by [`to_zonotope`](Self::to_zonotope) and
    /// checked with [`Zonotope::zonotope_containment`]; the answer is
    /// [`Containment::Inside`] once every piece is. A piece that is not
    /// proven inside is searched for a point of *this* set (not of the
    /// piece's enclosure) that provably lies outside, which gives
    /// [`Containment::NotInside`]; otherwise it is split along its heaviest
    /// factor. At most `max_splits` splits are made in total.
    ///
    /// A set or an `outer` zonotope with values that are not finite, or
    /// exceed `1e150` in magnitude, gives [`Containment::Unknown`].
    ///
    /// # Panics
    ///
    /// Panics if the dimensions differ, or if `tolerance` is negative or not finite.
    #[must_use]
    pub fn zonotope_containment(
        &self,
        outer: &Zonotope,
        tolerance: f64,
        max_splits: usize,
    ) -> Containment {
        assert_eq!(self.dim(), outer.dim(), "dimensions must match");
        assert!(
            tolerance.is_finite() && tolerance >= 0.0,
            "tolerance must be finite and non-negative, got {tolerance}"
        );
        let values = (self.c.iter().chain(&self.g).chain(&self.gi))
            .chain(outer.center().iter().chain(outer.generators().iter()));
        if !values.into_iter().all(|&x| crate::certify::tame(x)) {
            return Containment::Unknown;
        }
        let outer = Outer::new(outer, tolerance);
        let mut pieces = vec![Piece::whole(self)];
        let mut splits = 0;
        while let Some(piece) = pieces.pop() {
            let z = piece.set.to_zonotope();
            let inner = Inner {
                center: z
                    .center()
                    .iter()
                    .map(|&x| crate::certify::exact(x))
                    .collect(),
                generators: z.generators().clone(),
            };
            if outer.decide(&inner, 0) == Containment::Inside {
                continue;
            }
            if self.has_point_outside(&outer, &piece) {
                return Containment::NotInside;
            }

            let Some(factor) = piece.set.heaviest_factor(None) else {
                return Containment::Unknown;
            };
            if splits == max_splits {
                return Containment::Unknown;
            }

            splits += 1;
            let (lower, upper) = piece.split(factor);
            pieces.push(lower);
            pieces.push(upper);
        }

        Containment::Inside
    }

    /// Whether a candidate point of `piece`, evaluated on this set, provably
    /// lies outside `outer`: the piece's center and the corners that push
    /// each coordinate furthest either way.
    fn has_point_outside(&self, outer: &Outer, piece: &Piece) -> bool {
        let n = self.dim();
        let independent = self.gi.ncols();
        let zeros = (
            vec![0.0; piece.set.ids().len()],
            vec![0.0; piece.set.independent_generators().ncols()],
        );
        let corners = (0..n).flat_map(|i| {
            [1.0, -1.0].map(|s| {
                let a = nalgebra::DVector::from_fn(n, |k, _| if k == i { s } else { 0.0 });
                piece.set.descent_corner(&a)
            })
        });

        core::iter::once(zeros).chain(corners).any(|(alpha, beta)| {
            let point = self.point_enclosure(&piece.original(&alpha), &beta[..independent]);
            outer.point_outside(&point.0)
        })
    }

    /// Whether the set lies inside the polytope `p`, refined by splitting.
    ///
    /// For each facet `aᵀ x <= d`, branch and bound on `aᵀ x` either proves
    /// the maximum is at most `d`, or finds a point above `d`. At most
    /// `max_splits` splits are made in total. Factors with an exponent above
    /// the limit of [`split`](Self::split) are never split.
    ///
    /// # Panics
    ///
    /// Panics if a facet normal does not have the set's dimension. With the
    /// `sound` feature, also panics if a facet normal has a NaN or infinite entry.
    #[must_use]
    pub fn containment(&self, p: &Polytope, max_splits: usize) -> Containment {
        let mut budget = max_splits;
        let mut verdict = Containment::Inside;
        for h in &p.facets {
            let d = h.offset;
            let along = self.along(h);
            let search =
                along.search_upper_bound(0, 1.0, budget, |outer, inner| outer <= d || inner > d);
            budget -= search.splits;
            if search.inner > d {
                return Containment::NotInside;
            }

            if search.outer > d {
                verdict = Containment::Unknown;
            }
        }

        verdict
    }

    /// Pieces whose union is the set, from `splits` splits of the widest
    /// piece along its heaviest factor; fewer if no piece has a factor left.
    ///
    /// Each piece is exact. Their zonotope enclosures together hug the set
    /// much tighter than [`to_zonotope`](Self::to_zonotope) alone, which is
    /// what plots of curved sets use.
    #[must_use]
    pub fn split_pieces(&self, splits: usize) -> Vec<Self> {
        let mut pieces = vec![self.clone()];
        for _ in 0..splits {
            if !Self::split_widest(&mut pieces) {
                break;
            }
        }

        pieces
    }

    /// Splits the widest of `pieces` that has a factor left, by the sum of
    /// its hull's widths, along its heaviest factor; `false` if none has one.
    pub(crate) fn split_widest(pieces: &mut Vec<Self>) -> bool {
        let width = |pz: &Self| {
            pz.interval_hull()
                .0
                .iter()
                .map(crate::Interval::width)
                .sum::<f64>()
        };
        let splittable =
            (0..pieces.len()).filter_map(|i| Some((i, pieces[i].heaviest_factor(None)?)));
        let Some((i, factor)) =
            splittable.max_by(|a, b| width(&pieces[a.0]).total_cmp(&width(&pieces[b.0])))
        else {
            return false;
        };
        let (lower, upper) = pieces.swap_remove(i).split(factor);
        pieces.push(lower);
        pieces.push(upper);

        true
    }

    /// The 1-D set `{ aᵀ x | x ∈ self }` for the facet normal `a`.
    fn along(&self, h: &Halfspace) -> Self {
        self.linear_map(&DMatrix::from_row_slice(
            1,
            h.normal.len(),
            h.normal.as_slice(),
        ))
    }

    /// Whether every point of the set lies strictly outside `h`, from the
    /// sound lower bound of `aᵀ x`.
    fn lies_beyond(&self, h: &Halfspace) -> bool {
        self.along(h).interval_hull().0[0].lo > h.offset
    }

    /// Factor values `(α, β)` of candidate points of the set inside `p`: the
    /// center (all factors zero) and, per facet, the corner that minimises
    /// `aᵀ x` for a zonotope.
    fn candidates(&self, p: &Polytope) -> Vec<(Vec<f64>, Vec<f64>)> {
        let center = (
            vec![0.0; self.ids().len()],
            vec![0.0; self.independent_generators().ncols()],
        );
        let corners = p.facets.iter().map(|h| self.descent_corner(&h.normal));

        core::iter::once(center).chain(corners).collect()
    }

    /// Factor values that push `aᵀ x` down: each `β` and each `α_k` that
    /// appears alone with an odd power at the sign opposite to its pull.
    pub(super) fn descent_corner(&self, a: &nalgebra::DVector<f64>) -> (Vec<f64>, Vec<f64>) {
        let down = |x: f64| {
            if x > 0.0 {
                -1.0
            } else if x < 0.0 {
                1.0
            } else {
                0.0
            }
        };
        let (g, e) = (self.dependent_generators(), self.exponents());
        let alpha = (0..self.ids().len())
            .map(|k| {
                let alone_odd = |j: usize| {
                    e[(k, j)] % 2 == 1 && (0..e.nrows()).all(|r| r == k || e[(r, j)] == 0)
                };
                down(
                    (0..g.ncols())
                        .filter(|&j| alone_odd(j))
                        .map(|j| a.dot(&g.column(j)))
                        .sum(),
                )
            })
            .collect();
        let beta = self
            .independent_generators()
            .column_iter()
            .map(|gi| down(a.dot(&gi)))
            .collect();

        (alpha, beta)
    }

    /// The factor whose monomials weigh most, by `Σ_j |G[dim, j]| E[k, j]`
    /// for one dimension `dim`, or `Σ_j ‖G[:, j]‖₁ E[k, j]` over all of them
    /// for `None`; `None` if no monomial depends on a factor that
    /// [`split`](Self::split) accepts.
    pub(crate) fn heaviest_factor(&self, dim: Option<usize>) -> Option<FactorId> {
        let (g, e) = (self.dependent_generators(), self.exponents());
        let size = |j: usize| dim.map_or_else(|| g.column(j).lp_norm(1), |d| g[(d, j)].abs());
        let weight =
            |k: usize| -> f64 { (0..g.ncols()).map(|j| size(j) * f64::from(e[(k, j)])).sum() };

        (0..self.ids().len())
            .map(|k| (k, weight(k)))
            .filter(|&(k, w)| w > 0.0 && self.can_split_row(k))
            .max_by(|x, y| x.1.total_cmp(&y.1))
            .map(|(k, _)| self.ids()[k])
    }
}

/// A piece of a set during branch and bound, and how its dependent factors
/// map back to those of the set it was split from.
struct Piece {
    /// The piece itself.
    set: SparsePolyZonotope,
    /// One entry per factor of the original set, in the order of its ids.
    origins: Vec<Origin>,
}

/// Where one factor of the original set went: `α = scale · α' + offset` for
/// the piece's factor `α'`.
///
/// Splits halve the scale and shift the offset by powers of two, so both stay
/// exact for any practical number of splits.
#[derive(Clone, Copy)]
struct Origin {
    /// The piece's factor `α'`, or `None` once the piece no longer depends on
    /// it; `α'` is then taken as zero.
    current: Option<FactorId>,
    /// Factor of `α'`.
    scale: f64,
    /// Value of `α` at `α' = 0`.
    offset: f64,
}

impl Piece {
    /// The whole set, with every factor mapped to itself.
    fn whole(set: &SparsePolyZonotope) -> Self {
        let origins = set
            .ids()
            .iter()
            .map(|&id| Origin {
                current: Some(id),
                scale: 1.0,
                offset: 0.0,
            })
            .collect();

        Self {
            set: set.clone(),
            origins,
        }
    }

    /// [`SparsePolyZonotope::split`] of the piece, with the origins updated.
    fn split(&self, factor: FactorId) -> (Self, Self) {
        let (lower, upper) = self.set.split(factor);

        (
            self.half(lower, factor, -1.0),
            self.half(upper, factor, 1.0),
        )
    }

    /// The half `set` of this piece where `factor` lies between 0 and `sign`,
    /// which `split` replaced by `α_factor = (α' + sign) / 2`.
    fn half(&self, set: SparsePolyZonotope, factor: FactorId, sign: f64) -> Self {
        // `None` only if every coefficient of the fresh factor underflowed and
        // `compact` dropped it. `original` then takes `α' = 0`, which is still
        // a point of this half, and `certify` checks it on the whole set.
        let fresh = set
            .ids()
            .iter()
            .copied()
            .find(|id| !self.set.ids().contains(id));
        let origins = self
            .origins
            .iter()
            .map(|&o| {
                if o.current == Some(factor) {
                    let half = o.scale / 2.0;
                    Origin {
                        current: fresh,
                        scale: half,
                        offset: o.offset + sign * half,
                    }
                } else {
                    o
                }
            })
            .collect();

        Self { set, origins }
    }

    /// The original set's dependent factor values for the piece's values `alpha`.
    fn original(&self, alpha: &[f64]) -> Vec<f64> {
        self.origins
            .iter()
            .map(|o| {
                let value = o
                    .current
                    .and_then(|id| self.set.ids().iter().position(|&x| x == id))
                    .map_or(0.0, |k| alpha[k]);
                o.scale * value + o.offset
            })
            .collect()
    }
}
