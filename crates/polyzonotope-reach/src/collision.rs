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
/// enough, then its time-interval sets.
pub(crate) fn in_step(
    index: usize,
    start: Interval,
    steps: &[Step],
    obstacles: &[Polytope],
    max_splits: usize,
) -> Option<Collision> {
    let duration = steps.first().map_or(0.0, |s| s.duration);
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
