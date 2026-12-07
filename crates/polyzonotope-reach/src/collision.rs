//! Proofs that every trajectory enters an obstacle.
//!
//! A reachable set encloses every state the system can be in. If the
//! enclosure of one step lies, piece by piece, inside an obstacle, so does
//! every trajectory at that time: an outer bound proves a collision as soon
//! as it is small enough to fit. The check is
//! [`SparsePolyZonotope::containment`], whose `Inside` is a proof, rigorous
//! with the `sound` feature.

use alloc::vec::Vec;

use polyzonotope::{Containment, Interval, IntervalBox, Polytope, SparsePolyZonotope};

use crate::Step;

/// A proven collision: every trajectory of the run is inside obstacle
/// `obstacle` at every time in `time`.
///
/// Returned by [`NonlinearReach::first_inside`](crate::NonlinearReach::first_inside)
/// and [`LinearReach::first_inside`](crate::LinearReach::first_inside).
#[derive(Clone, Debug, PartialEq)]
pub struct Collision {
    /// The step whose sets are inside, counted from 0.
    pub step: usize,
    /// The index of the obstacle, into the slice that was passed in.
    pub obstacle: usize,
    /// When: the end of the step, a point, if its time-point set was proven
    /// inside; otherwise the whole step, if its time-interval set was.
    /// Rounded outward with the `sound` feature, so it holds the exact sum
    /// of the step durations.
    pub time: Interval,
    /// A box around every state at `time`, the hull of the proven set.
    pub enclosure: IntervalBox,
}

/// The first obstacle that holds every set in `pieces`, with the hull of the
/// pieces; `None` if no obstacle provably holds them all. Obstacles with a
/// facet that is not finite are skipped: they prove nothing.
fn inside(
    pieces: &[&SparsePolyZonotope],
    obstacles: &[Polytope],
    max_splits: usize,
) -> Option<(usize, IntervalBox)> {
    let obstacle = obstacles.iter().position(|o| {
        let finite = o
            .facets
            .iter()
            .all(|h| h.offset.is_finite() && h.normal.iter().all(|a| a.is_finite()));
        finite
            && pieces
                .iter()
                .all(|p| p.containment(o, max_splits) == Containment::Inside)
    })?;

    Some((obstacle, hull(pieces)))
}

/// The interval hull of the union of `pieces`.
fn hull(pieces: &[&SparsePolyZonotope]) -> IntervalBox {
    let mut boxes = pieces.iter().map(|p| p.interval_hull().0);
    let first = boxes.next().unwrap_or_default();
    let joined = boxes.fold(first, |acc, b| {
        acc.iter()
            .zip(&b)
            .map(|(x, y)| Interval::new(x.lo.min(y.lo), x.hi.max(y.hi)))
            .collect()
    });

    IntervalBox(joined)
}

/// The collision proven by step `index`, which starts at `start`: its
/// time-point sets first, since they are tighter and a hit at one time is
/// enough, then its time-interval sets. The pieces of `steps` are the
/// pieces of one step, so they share its duration.
pub(crate) fn in_step(
    index: usize,
    start: Interval,
    steps: &[Step],
    obstacles: &[Polytope],
    max_splits: usize,
) -> Option<Collision> {
    let duration = steps.first().map_or(0.0, |s| s.duration);
    debug_assert!(
        steps
            .iter()
            .all(|s| s.duration.to_bits() == duration.to_bits()),
        "the pieces of one step share its duration"
    );
    let end = start + Interval::point(duration);

    let points: Vec<&SparsePolyZonotope> = steps.iter().map(|s| &s.time_point).collect();
    if let Some((obstacle, enclosure)) = inside(&points, obstacles, max_splits) {
        return Some(Collision {
            step: index,
            obstacle,
            time: end,
            enclosure,
        });
    }

    let intervals: Vec<&SparsePolyZonotope> = steps.iter().map(|s| &s.time_interval).collect();
    let (obstacle, enclosure) = inside(&intervals, obstacles, max_splits)?;

    Some(Collision {
        step: index,
        obstacle,
        time: Interval::new(start.lo, end.hi),
        enclosure,
    })
}

#[cfg(test)]
mod tests {
    use nalgebra::{DMatrix, DVector};
    use polyzonotope::{Interval, IntervalBox, Polytope, SparsePolyZonotope, Zonotope};

    use super::in_step;
    use crate::Step;

    /// The one-dimensional set `[lo, hi]`.
    fn segment(lo: f64, hi: f64) -> SparsePolyZonotope {
        SparsePolyZonotope::from_zonotope(&Zonotope::new(
            DVector::from_element(1, lo.midpoint(hi)),
            DMatrix::from_element(1, 1, (hi - lo) / 2.0),
        ))
    }

    /// The obstacle `[0, 1]`.
    fn unit() -> Polytope {
        Polytope::from_box(&IntervalBox(alloc::vec![Interval::new(0.0, 1.0)]))
    }

    /// A step whose time-point set misses the obstacle but whose
    /// time-interval set fits reports the whole step.
    #[test]
    fn time_interval_sets_report_the_whole_step() {
        let step = Step {
            time_point: segment(0.5, 1.5),
            time_interval: segment(0.25, 0.75),
            duration: 0.5,
        };
        let collision =
            in_step(3, Interval::point(1.0), &[step], &[unit()], 0).expect("the interval fits");

        assert_eq!((collision.step, collision.obstacle), (3, 0));
        assert!(collision.time.lo <= 1.0 && collision.time.hi >= 1.5);
        assert!(collision.time.lo > 0.99 && collision.time.hi < 1.51);
    }

    /// A time-point set that fits reports the end of the step.
    #[test]
    fn time_point_sets_report_the_end() {
        let step = Step {
            time_point: segment(0.25, 0.75),
            time_interval: segment(-1.0, 2.0),
            duration: 0.5,
        };
        let collision =
            in_step(0, Interval::point(1.0), &[step], &[unit()], 0).expect("the point fits");

        assert!(collision.time.lo <= 1.5 && collision.time.hi >= 1.5);
        assert!(collision.time.hi - collision.time.lo < 1e-9);
    }
}
