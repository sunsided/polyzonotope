//! The frame of the box around dropped generators, chosen for the linear map
//! that comes next (`WrapMin`, Xie et al. 2026, arXiv:2612.20655).

use alloc::vec::Vec;

use nalgebra::{ComplexField, DMatrix};

/// Guards the logarithm of [`wrapping`] against zero widths (`ε` of the paper).
/// Relative, since [`choose`] scales both matrices to a largest entry of 1.
const WIDTH_FLOOR: f64 = 1e-12;

/// How much smaller the [`wrapping`] of a rotated frame must be to replace the
/// axis-aligned one, so that rounding noise never decides for a rotation.
const MARGIN: f64 = 1e-9;

/// Most iterations of an eigendecomposition. It needs a few per row; a frame
/// that takes more is no candidate.
const MAX_ITERATIONS: usize = 10_000;

/// The orthogonal frame in which the box around the generators `g` gets the
/// smallest [`wrapping`] after the map `w`, or `None` if no candidate beats the
/// axis-aligned box.
///
/// The candidates are the paper's: the right singular vectors of `w`, the left
/// singular vectors of `g`, and `orth(wᵀ P)` with `P` the left singular vectors
/// of `w g`. Computed in plain `f64`: the caller must bound how far the frame is
/// from orthogonal.
pub(super) fn choose(g: &DMatrix<f64>, w: &DMatrix<f64>) -> Option<DMatrix<f64>> {
    let (g, w) = (normalized(g)?, normalized(w)?);
    let axis_aligned = wrapping(&w, &g, &DMatrix::identity(g.nrows(), g.nrows()));

    candidates(&g, &w)
        .into_iter()
        .map(|t| (wrapping(&w, &g, &t), t))
        .filter(|(j, _)| *j < axis_aligned - MARGIN)
        .min_by(|(a, _), (b, _)| a.total_cmp(b))
        .map(|(_, t)| t)
}

/// `m` divided by its largest absolute entry; `None` if that is zero or not finite.
fn normalized(m: &DMatrix<f64>) -> Option<DMatrix<f64>> {
    let finite = m.iter().all(|&x| f64::is_finite(x));
    let largest = m.iter().fold(0.0, |a: f64, x| a.max(x.abs()));

    (finite && largest > 0.0).then(|| m.map(|x| x / largest))
}

/// The rotated frames to compare with the axis-aligned one.
fn candidates(g: &DMatrix<f64>, w: &DMatrix<f64>) -> Vec<DMatrix<f64>> {
    // The frames depend on `w` only through `wᵀ w`, which the triangular factor
    // keeps, so a tall map costs no more than a square one.
    let tall = w.nrows() > w.ncols();
    let w = if tall { w.clone().qr().r() } else { w.clone() };
    let residual = left_singular_vectors(&(&w * g)).map(|p| orthonormal(&(w.transpose() * p)));

    [
        left_singular_vectors(&w.transpose()),
        left_singular_vectors(g),
        residual,
    ]
    .into_iter()
    .flatten()
    .collect()
}

/// A full orthogonal basis of left singular vectors of `a`, largest singular
/// value first; `None` if the decomposition does not converge.
fn left_singular_vectors(a: &DMatrix<f64>) -> Option<DMatrix<f64>> {
    let eigen = (a * a.transpose()).try_symmetric_eigen(f64::EPSILON, MAX_ITERATIONS)?;
    let mut order: Vec<usize> = (0..a.nrows()).collect();
    order.sort_by(|&i, &j| eigen.eigenvalues[j].total_cmp(&eigen.eigenvalues[i]));

    Some(eigen.eigenvectors.select_columns(&order))
}

/// An orthogonal basis of the whole space whose first vectors span the columns
/// of `a`, in their order.
fn orthonormal(a: &DMatrix<f64>) -> DMatrix<f64> {
    // The identity fills the basis up where `a` has too few columns.
    crate::hcat(a, &DMatrix::identity(a.nrows(), a.nrows()))
        .qr()
        .q()
}

/// The objective `J(T) = Σ log(ε + r_i)`, with `r = |w T| |Tᵀ g| 1` the
/// half-widths after the map `w` of the box around `g` in the frame `t`.
fn wrapping(w: &DMatrix<f64>, g: &DMatrix<f64>, t: &DMatrix<f64>) -> f64 {
    let radii = t.tr_mul(g).abs().column_sum();
    let widths = (w * t).abs() * radii;

    widths
        .iter()
        .map(|r| ComplexField::ln(WIDTH_FLOOR + r))
        .sum()
}

#[cfg(test)]
mod tests {
    //! The choice of the frame on small matrices.

    use super::*;

    /// A fixed 2 × 5 block of generators along no common axis.
    fn block() -> DMatrix<f64> {
        DMatrix::from_row_slice(2, 5, &[1.0, 0.8, -0.3, 0.2, 0.5, 0.9, 0.7, -0.1, -0.2, 0.6])
    }

    /// A generator off the axes fits in a segment in a rotated frame (the worked
    /// example of the paper), which helps before a map that shears.
    #[test]
    fn a_diagonal_segment_gets_its_own_frame() {
        let g = DMatrix::from_row_slice(2, 1, &[1.0, 1.0]);
        let t = choose(&g, &DMatrix::from_row_slice(2, 2, &[1.0, -1.0, 0.0, 1.0]))
            .expect("a rotation helps");
        let radii = t.tr_mul(&g).abs().column_sum();

        assert!(radii.min() < 1e-12, "{radii}");
    }

    /// Axis-aligned generators before a diagonal map need no rotation.
    #[test]
    fn an_aligned_box_stays() {
        let g = DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 0.1]);

        assert_eq!(choose(&g, &DMatrix::identity(2, 2)), None);
    }

    /// The frame is orthogonal and no candidate does better, for wide, square and
    /// tall maps.
    #[test]
    fn takes_the_best_candidate() {
        for rows in [1, 2, 7] {
            let w = DMatrix::from_fn(rows, 2, |i, j| if (i + j) % 3 == 0 { 1.5 } else { -0.4 });
            let g = block();
            let frames = candidates(&g, &w);
            assert_eq!(frames.len(), 3);
            for t in &frames {
                assert!((t.tr_mul(t) - DMatrix::identity(2, 2)).abs().max() < 1e-12);
            }

            let (g, w) = (
                normalized(&g).expect("finite"),
                normalized(&w).expect("finite"),
            );
            let identity = DMatrix::identity(2, 2);
            let chosen = choose(&g, &w).unwrap_or_else(|| identity.clone());
            let best = wrapping(&w, &g, &chosen);
            for t in frames.iter().chain([&identity]) {
                assert!(best <= wrapping(&w, &g, t) + MARGIN);
            }
        }
    }

    /// The scale of the inputs does not matter, even where squares overflow or
    /// underflow.
    #[test]
    fn the_scale_does_not_matter() {
        let w = DMatrix::from_row_slice(2, 2, &[2.0, 1.0, 0.5, 1.0]);
        let t = choose(&block(), &w).expect("a rotation helps");
        for scale in [1e-200, 1e200] {
            let scaled = choose(&(block() * scale), &(&w * scale)).expect("a rotation helps");

            assert!((&scaled - &t).abs().max() < 1e-9);
        }
    }

    /// Without generators, without a map or with infinite entries the box stays
    /// axis-aligned.
    #[test]
    fn degenerate_inputs_keep_the_axes() {
        let identity = DMatrix::identity(2, 2);

        assert_eq!(choose(&DMatrix::zeros(2, 3), &identity), None);
        assert_eq!(choose(&block(), &DMatrix::zeros(3, 2)), None);
        assert_eq!(choose(&block(), &DMatrix::zeros(0, 2)), None);
        assert_eq!(choose(&(block() * f64::INFINITY), &identity), None);
    }
}
