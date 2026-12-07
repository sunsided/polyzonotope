//! Reachable sets of linear systems `x' = A x + B u` with `u ∈ U`
//! (Althoff 2010, Sec. 3.2; Girard 2005 for the time-interval hull).

use alloc::vec::Vec;

use nalgebra::{DMatrix, DVector};
use polyzonotope::{Interval, IntervalMatrix, Polytope, Reduction, SparsePolyZonotope, Zonotope};

use crate::ReachError;
use crate::collision::{self, Collision};
use crate::taylor::Taylor;

/// `x' = A x + B u`.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearSystem {
    /// State matrix `A`, `n × n`.
    pub a: DMatrix<f64>,
    /// Input matrix `B`, `n × m`.
    pub b: DMatrix<f64>,
}

/// The reachable sets of one step `[t_k, t_k + r]`.
#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    /// Every state the system can be in at `t_k + r`.
    pub time_point: SparsePolyZonotope,
    /// Every state the system can be in at some `t ∈ [t_k, t_k + r]`.
    pub time_interval: SparsePolyZonotope,
    /// The step length `r`: the configured step, unless adaptive steps
    /// (see [`Adaptive`](crate::Adaptive)) chose another.
    pub duration: f64,
}

/// Precomputed one-step propagation of a [`LinearSystem`] with time step `r`.
pub struct LinearReach {
    /// The system.
    system: LinearSystem,
    /// Taylor series of `e^{A r}` with its remainder.
    taylor: Taylor,
    /// `e^{A r}`, enclosed.
    exponential: IntervalMatrix,
    /// `Γ(r)`, the response to a constant input after one step.
    input_solution: IntervalMatrix,
    /// `F`, the time-interval correction of the state.
    state_correction: IntervalMatrix,
    /// `F̃`, the time-interval correction of a constant input.
    input_correction: IntervalMatrix,
}

impl LinearReach {
    /// Propagation of `system` in steps of `step`, with `taylor_terms` terms
    /// of the matrix exponential after the first.
    ///
    /// # Errors
    ///
    /// [`ReachError::InvalidStep`] if `step` is negative, infinite or NaN.
    /// [`ReachError::StepTooLarge`] if the Taylor remainder bound does not
    /// hold for this step and term count.
    ///
    /// # Panics
    ///
    /// Panics if `A` is not square or `B` does not have one row per state.
    pub fn new(system: LinearSystem, step: f64, taylor_terms: usize) -> Result<Self, ReachError> {
        let n = system.a.nrows();
        assert_eq!(system.a.ncols(), n, "A must be square");
        assert_eq!(system.b.nrows(), n, "B needs one row per state");
        let taylor = Taylor::new(&system.a, step, taylor_terms)?;

        Ok(Self {
            exponential: taylor.exponential(),
            input_solution: taylor.input_solution(),
            state_correction: taylor.state_correction(),
            input_correction: taylor.input_correction(),
            taylor,
            system,
        })
    }

    /// The reachable sets one step after `x`, for inputs in `u`: any
    /// integrable signal with values in `u`, the zonotope's center being the
    /// constant part.
    ///
    /// Time point: `e^{Ar} X ⊕ Γ(r) B c_u ⊕ R_p(B U_Δ)`. Time interval: the
    /// hull of `X` and `e^{Ar} X + Γ(r) B c_u`, plus `F X ⊕ F̃ B c_u ⊕ R_p(B U_Δ)`, where
    /// `R_p(V) = ⊕_{i=0}^{η} A^i r^{i+1} / (i+1)! V ⊕ E(r) r V` encloses the
    /// response to the varying part `U_Δ` of the input.
    ///
    /// # Panics
    ///
    /// Panics if `x` does not have one row per state or `u` one per input.
    #[must_use]
    pub fn step(&self, x: &SparsePolyZonotope, u: &Zonotope) -> Step {
        // `B U` with its rounding errors as generators: a constant is one of
        // the signals the varying part covers, so they may go there.
        let input = u.linear_map(&self.system.b);
        let constant = input.center().clone();
        let varying = Zonotope::new(DVector::zeros(input.dim()), input.generators().clone());
        let particular = self.varying_input_response(&varying);

        let input_effect = point_response(&self.input_solution, &constant);
        let time_point = x
            .interval_map(&self.exponential)
            .minkowski_sum(&input_effect)
            .minkowski_sum(&particular);
        let time_interval = hull_with_successor(x, &self.exponential, &input_effect)
            .minkowski_sum(&x.interval_map(&self.state_correction))
            .minkowski_sum(&point_response(&self.input_correction, &constant))
            .minkowski_sum(&particular);

        Step {
            time_point,
            time_interval,
            duration: self.taylor.step,
        }
    }

    /// The first proven collision of the trajectories from `x0` with one of
    /// `obstacles`, with one input set per step: step `k` runs under
    /// `inputs[k]`, and there are `inputs.len()` steps at most; `None` if no
    /// collision was proven. For a constant input set `u`, pass
    /// `&vec![u; steps]`.
    ///
    /// Each step starts from the time-point set of the one before, reduced
    /// to `order` with `method` if `reduction` is `Some((order, method))`, so
    /// that the number of generators stays bounded. The run stops at the
    /// first step whose time-point set, or else its time-interval set, is
    /// proven inside one obstacle with [`SparsePolyZonotope::containment`]
    /// and `max_splits` splits. An obstacle with a facet that is not finite
    /// is never reported.
    ///
    /// A `Some` is a proof about the sets: rigorous with the `sound`
    /// feature, every solution from `x0` under every input signal with
    /// values in `inputs[k]` during step `k` is inside the obstacle at every time in
    /// [`Collision::time`].
    ///
    /// # Panics
    ///
    /// Panics if `x0` does not have one row per state, an input set one per
    /// input, or an obstacle one column per state.
    #[must_use]
    pub fn first_inside(
        &self,
        x0: &SparsePolyZonotope,
        inputs: &[Zonotope],
        reduction: Option<(f64, Reduction)>,
        obstacles: &[Polytope],
        max_splits: usize,
    ) -> Option<Collision> {
        let mut x = x0.clone();
        let mut start = Interval::point(0.0);
        for (index, u) in inputs.iter().enumerate() {
            let step = self.step(&x, u);
            if let Some(found) = collision::in_step(
                index,
                start,
                core::slice::from_ref(&step),
                obstacles,
                max_splits,
            ) {
                return Some(found);
            }
            start = start + Interval::point(step.duration);
            x = match reduction {
                Some((order, method)) => step.time_point.reduce(order, method),
                None => step.time_point,
            };
        }

        None
    }

    /// `R_p(V) = ⊕_{i=0}^{η} A^i r^{i+1} / (i+1)! V ⊕ E(r) r V`.
    fn varying_input_response(&self, v: &Zonotope) -> SparsePolyZonotope {
        let pz = without_factors(v);
        (0..=self.taylor.terms())
            .map(|i| pz.interval_map(&self.taylor.input_term(i)))
            .fold(
                pz.interval_map(
                    &self
                        .taylor
                        .remainder
                        .scale(Interval::point(self.taylor.step)),
                ),
                |acc, term| acc.minkowski_sum(&term),
            )
    }
}

/// `{ M v | M ∈ m }` for a fixed vector `v`, as a set without factors.
fn point_response(m: &IntervalMatrix, v: &DVector<f64>) -> SparsePolyZonotope {
    let point = Zonotope::new(v.clone(), DMatrix::zeros(v.len(), 0));
    without_factors(&point.interval_map(m))
}

/// A zonotope as a polynomial zonotope with independent generators only, so
/// that its parts never correlate with anything else.
pub(crate) fn without_factors(z: &Zonotope) -> SparsePolyZonotope {
    SparsePolyZonotope::new(
        z.center().clone(),
        DMatrix::zeros(z.dim(), 0),
        z.generators().clone(),
        DMatrix::zeros(0, 0),
        Vec::new(),
    )
    .expect("consistent shapes")
}

/// An enclosure of `{ λ x + (1 − λ) (e^{Ar} x + w) | x ∈ X, λ ∈ [0, 1] }`
/// (Girard 2005), with `Φ = Φ_c ± R` the interval matrix `phi` and `w` from
/// `offset`, a point `w_c` plus independent generators:
///
/// `λ x + (1 − λ)(Φ_c x + w_c) = ½ (I + Φ_c) x + ½ w_c + (λ − ½)((I − Φ_c) x − w_c)`.
/// Both parts are linear maps of the one point `x`, so the first keeps the
/// factors of `X` and pairs each independent generator of `x` with its image
/// under `Φ_c`, as CORA's `enclose` does. In the second, `2λ − 1 ∈ [-1, 1]`
/// multiplies every term, so each generator of `½ (X − Φ_c X − w_c)`, its
/// center included, becomes an independent generator: even monomials lose
/// their sign there. `(Φ − Φ_c) x ∈ [-R, R] X` covers the spread of `phi`,
/// and the generators of `offset` cover the spread of `w`.
fn hull_with_successor(
    x: &SparsePolyZonotope,
    phi: &IntervalMatrix,
    offset: &SparsePolyZonotope,
) -> SparsePolyZonotope {
    let n = x.dim();
    let (center, radius) = phi.center_radius();
    let identity = DMatrix::identity(n, n);
    // ½ (I ± Φ_c) in interval arithmetic, so that the rounding of the sums
    // is enclosed; interval_map still maps every generator in place.
    let halved = |sign: f64| {
        IntervalMatrix::point(&identity)
            .add(&IntervalMatrix::point(&(&center * sign)))
            .scale(Interval::point(0.5))
    };
    let offset_point = Zonotope::new(offset.center().clone(), DMatrix::zeros(n, 0));
    let half_offset = without_factors(&offset_point).linear_map(&(&identity * 0.5));

    let mean = x.interval_map(&halved(1.0)).exact_plus(&half_offset);
    let difference = x
        .interval_map(&halved(-1.0))
        .exact_plus(&half_offset.linear_map(&-&identity));
    let swing = SparsePolyZonotope::new(
        DVector::zeros(n),
        DMatrix::zeros(n, 0),
        columns(&[
            difference.dependent_generators(),
            difference.independent_generators(),
            &DMatrix::from_column_slice(n, 1, difference.center().as_slice()),
        ]),
        DMatrix::zeros(0, 0),
        Vec::new(),
    )
    .expect("consistent shapes");
    let spread = IntervalMatrix(radius.map(|r| Interval::new(-r, r)));
    let offset_spread = offset.translate(&-offset.center());

    mean.minkowski_sum(&swing)
        .minkowski_sum(&x.interval_map(&spread))
        .minkowski_sum(&offset_spread)
}

/// The columns of all `parts`, side by side; all have the same row count.
fn columns(parts: &[&DMatrix<f64>]) -> DMatrix<f64> {
    let rows = parts[0].nrows();
    let all: Vec<f64> = parts.iter().flat_map(|m| m.iter().copied()).collect();
    DMatrix::from_vec(rows, all.len() / rows.max(1), all)
}
