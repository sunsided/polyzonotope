//! Proven point and zonotope containment: fixed cases in up to six
//! dimensions, and random 2-D cases checked against the outer polygon.

use nalgebra::{DMatrix, DVector};
use polyzonotope::{Containment, FactorId, Interval, IntervalBox, SparsePolyZonotope, Zonotope};
use proptest::collection::vec;
use proptest::prelude::*;

/// The zonotope `c + G β` from row-major generator entries.
fn zonotope(c: &[f64], g: &[f64]) -> Zonotope {
    let n = c.len();
    Zonotope::new(
        DVector::from_row_slice(c),
        DMatrix::from_row_slice(n, g.len() / n, g),
    )
}

/// `c + λ (Z − c)`: the zonotope shrunk about its center.
fn shrunk(z: &Zonotope, lambda: f64) -> Zonotope {
    Zonotope::new(z.center().clone(), z.generators() * lambda)
}

/// A fixed six-dimensional zonotope with twelve generators: the identity
/// and a dense block, so its facets are not axis-aligned.
fn six_d() -> Zonotope {
    let g = DMatrix::from_fn(6, 12, |i, j| {
        if j < 6 {
            if i == j { 1.0 } else { 0.0 }
        } else {
            0.25 * f64::from(u8::try_from((i + 2 * j) % 5).expect("small")) - 0.5
        }
    });
    Zonotope::new(DVector::from_element(6, 0.5), g)
}

/// Points of the unit square: inside, outside, and on a corner.
#[test]
fn points_in_the_unit_square() {
    let square = zonotope(&[0.0, 0.0], &[1.0, 0.0, 0.0, 1.0]);
    let at = |x: f64, y: f64| square.contains_point(&DVector::from_row_slice(&[x, y]));

    assert_eq!(at(0.5, -0.25), Containment::Inside);
    assert_eq!(at(1.5, 0.0), Containment::NotInside);
    assert_eq!(at(1.0, 1.0), Containment::Inside, "exact corners still fit");
}

/// A point off the line a flat zonotope spans is separated by the
/// direction orthogonal to it; one on the line is inside.
#[test]
fn points_and_a_flat_zonotope() {
    let segment = zonotope(&[0.0, 0.0], &[1.0, 1.0]);

    assert_eq!(
        segment.contains_point(&DVector::from_row_slice(&[0.5, 0.0])),
        Containment::NotInside
    );
    assert_eq!(
        segment.contains_point(&DVector::from_row_slice(&[0.5, 0.5])),
        Containment::Unknown,
        "no basis to absorb a residual, so membership is not proven"
    );
}

/// Above four dimensions and twelve generators: the shrunk set is inside,
/// a shifted copy is not, and the set is inside itself.
#[test]
fn six_dimensions_twelve_generators() {
    let outer = six_d();
    assert_eq!(
        shrunk(&outer, 0.5).zonotope_containment(&outer, 0.0, 0),
        Containment::Inside
    );
    assert_eq!(
        outer.zonotope_containment(&outer, 0.0, 0),
        Containment::Inside
    );

    let shifted = outer.translate(&DVector::from_element(6, 0.75));
    assert_eq!(
        shifted.zonotope_containment(&outer, 0.0, 0),
        Containment::NotInside
    );
}

/// A tolerance widens the outer set: a slightly shifted copy fits once the
/// tolerance covers the shift.
#[test]
fn tolerance_absorbs_a_small_shift() {
    let outer = six_d();
    let nudged = outer.translate(&DVector::from_element(6, 1e-6));

    assert_ne!(
        nudged.zonotope_containment(&outer, 0.0, 0),
        Containment::Inside
    );
    assert_eq!(
        nudged.zonotope_containment(&outer, 1e-5, 0),
        Containment::Inside
    );
}

/// A shrunk copy of a zonotope with many dense generators is proven inside:
/// the joint program needs hundreds of pivots here, which once left the
/// tableau so inaccurate that the optimum broke its bounds.
#[test]
fn shrunk_copies_with_many_generators() {
    for (n, m) in [(2, 20), (3, 16), (5, 12), (6, 24)] {
        let g = DMatrix::from_fn(n, m, |i, j| {
            f64::from(u8::try_from((i * 7 + j * 13) % 17).expect("small")) / 17.0 - 0.45
        });
        let outer = Zonotope::new(DVector::zeros(n), g);

        assert_eq!(
            shrunk(&outer, 0.9).zonotope_containment(&outer, 1e-9, 0),
            Containment::Inside,
            "{n} dimensions, {m} generators"
        );
    }
}

/// The vertex search agrees with the certificate where both decide.
#[test]
fn vertex_search_agrees() {
    let outer = zonotope(&[0.0, 0.0], &[1.0, 0.0, 1.0, 0.0, 1.0, -1.0]);
    let inner = zonotope(&[0.1, 0.0], &[0.5, 0.2, 0.0, 0.4]);

    let quick = inner.zonotope_containment(&outer, 0.0, 0);
    let searched = inner.zonotope_containment(&outer, 0.0, 1_000);
    assert_ne!(searched, Containment::Unknown);
    assert!(quick == Containment::Unknown || quick == searched);
}

/// The half planes `aᵀx <= b` of a 2-D zonotope's polygon, from its
/// counter-clockwise vertices.
fn half_planes(z: &Zonotope) -> Vec<([f64; 2], f64)> {
    let vertices = z.polygon();
    (0..vertices.len())
        .filter_map(|i| {
            let (p, q) = (vertices[i], vertices[(i + 1) % vertices.len()]);
            let a = [q[1] - p[1], p[0] - q[0]];
            let len = a[0].hypot(a[1]);
            (len > 1e-12).then(|| ([a[0] / len, a[1] / len], (a[0] * p[0] + a[1] * p[1]) / len))
        })
        .collect()
}

/// Largest violation of `outer`'s half planes over every vertex of `inner`.
fn worst_violation(inner: &Zonotope, outer: &Zonotope) -> f64 {
    let planes = half_planes(outer);
    let m = inner.num_generators();
    (0..1_u32 << m)
        .map(|mask| {
            let beta: Vec<f64> = (0..m)
                .map(|j| if mask >> j & 1 == 1 { 1.0 } else { -1.0 })
                .collect();
            let x = inner.evaluate(&beta);
            planes
                .iter()
                .map(|(a, b)| a[0] * x[0] + a[1] * x[1] - b)
                .fold(f64::NEG_INFINITY, f64::max)
        })
        .fold(f64::NEG_INFINITY, f64::max)
}

/// A random 2-D zonotope with 2–4 generators, none of them tiny.
fn arb_zonotope() -> impl Strategy<Value = Zonotope> {
    (2usize..=4).prop_flat_map(|m| {
        (vec(-1.0..1.0f64, 2), vec(-1.0..1.0f64, 2 * m)).prop_filter_map(
            "generators span the plane",
            move |(c, g)| {
                let z = zonotope(&c, &g);
                let g = z.generators();
                let spans = (0..m).any(|i| {
                    (i + 1..m).any(|j| (g[(0, i)] * g[(1, j)] - g[(1, i)] * g[(0, j)]).abs() > 0.1)
                });
                spans.then_some(z)
            },
        )
    })
}

proptest! {
    /// Every proof agrees with the outer polygon: `Inside` only if every
    /// inner vertex satisfies every half plane, `NotInside` only if one
    /// does not.
    #[test]
    fn verdicts_agree_with_the_polygon(
        outer in arb_zonotope(),
        inner in arb_zonotope(),
        scale in 0.1..1.5f64,
    ) {
        let inner = shrunk(&inner, scale);
        let worst = worst_violation(&inner, &outer);
        match inner.zonotope_containment(&outer, 0.0, 64) {
            Containment::Inside => prop_assert!(worst <= 1e-9, "Inside, but violation {worst}"),
            Containment::NotInside => prop_assert!(worst > -1e-9, "NotInside, but slack {worst}"),
            Containment::Unknown => prop_assert!(worst.abs() < 0.05, "Unknown far from the boundary: {worst}"),
        }
    }

    /// A shrunk copy is inside, and the vertex search is never needed for it.
    #[test]
    fn shrunk_copies_are_inside(outer in arb_zonotope(), lambda in 0.05..0.95f64) {
        prop_assert_eq!(
            shrunk(&outer, lambda).zonotope_containment(&outer, 0.0, 0),
            Containment::Inside
        );
    }

    /// Points agree with the polygon the same way.
    #[test]
    fn points_agree_with_the_polygon(z in arb_zonotope(), x in -3.0..3.0f64, y in -3.0..3.0f64) {
        let worst = half_planes(&z)
            .iter()
            .map(|(a, b)| a[0] * x + a[1] * y - b)
            .fold(f64::NEG_INFINITY, f64::max);
        match z.contains_point(&DVector::from_row_slice(&[x, y])) {
            Containment::Inside => prop_assert!(worst <= 1e-9),
            Containment::NotInside => prop_assert!(worst > -1e-9),
            Containment::Unknown => prop_assert!(worst.abs() < 1e-6, "Unknown at {worst}"),
        }
    }
}

/// `{ α − α² | α ∈ [-1, 1] }` is `[-2, 1/4]`, while its plain hull is `[-2, 1]`.
fn alpha_minus_alpha_squared() -> SparsePolyZonotope {
    SparsePolyZonotope::new(
        DVector::zeros(1),
        DMatrix::from_row_slice(1, 2, &[1.0, -1.0]),
        DMatrix::zeros(1, 0),
        DMatrix::from_row_slice(1, 2, &[1, 2]),
        FactorId::fresh_n(1),
    )
    .expect("consistent shapes")
}

/// The interval `[lo, hi]` as a 1-D zonotope.
fn segment(lo: f64, hi: f64) -> Zonotope {
    Zonotope::from_box(&IntervalBox(vec![Interval::new(lo, hi)]))
}

/// Splitting proves `α − α²` inside `[-2.5, 0.5]`, which its hull is not;
/// `[-2.5, 0.2]` misses its maximum 1/4 at `α = 1/2`, a point of the set.
#[test]
fn sparse_set_in_a_segment() {
    let pz = alpha_minus_alpha_squared();

    assert_eq!(
        pz.zonotope_containment(&segment(-2.5, 0.5), 0.0, 0),
        Containment::Unknown
    );
    assert_eq!(
        pz.zonotope_containment(&segment(-2.5, 0.5), 0.0, 20),
        Containment::Inside
    );
    assert_eq!(
        pz.zonotope_containment(&segment(-2.5, 0.2), 0.0, 20),
        Containment::NotInside
    );
}

/// The enclosure surrounds the evaluated point, and values outside
/// `[-1, 1]` are refused.
#[test]
fn point_enclosure_surrounds_the_point() {
    let pz = alpha_minus_alpha_squared();
    let point = pz.evaluate(&[0.3], &[]);

    assert!(pz.point_enclosure(&[0.3], &[]).contains(&point, 1e-15));
    assert!(std::panic::catch_unwind(|| pz.point_enclosure(&[1.5], &[])).is_err());
}

/// `G₂ Γ₀` for a dense `Γ₀` whose rows of `|Γ₀|` sum to `scale`: inside
/// for `scale < 1`, and no column is a multiple of an outer generator, so
/// the certificate has to come from the linear programs.
fn dense_image(outer: &Zonotope, columns: usize, scale: f64) -> Zonotope {
    let m = outer.num_generators();
    let raw = DMatrix::from_fn(m, columns, |i, j| {
        let v = f64::from(u32::try_from((7 * i + 3 * j) % 11).expect("small")) - 5.0;
        v + 0.37
    });
    let rows: Vec<f64> = raw
        .row_iter()
        .map(|r| r.iter().map(|x| x.abs()).sum())
        .collect();
    let gamma = DMatrix::from_fn(m, columns, |i, j| raw[(i, j)] / rows[i] * scale);
    Zonotope::new(outer.center().clone(), outer.generators() * gamma)
}

/// Six dimensions, twelve outer and eight inner generators, where only the
/// linear programs can find the certificate or the separating direction.
#[test]
fn six_dimensions_need_the_programs() {
    let outer = six_d();
    let started = std::time::Instant::now();

    assert_eq!(
        dense_image(&outer, 8, 0.9).zonotope_containment(&outer, 0.0, 0),
        Containment::Inside
    );
    assert_eq!(
        dense_image(&outer, 8, 1.5).zonotope_containment(&outer, 0.0, 0),
        Containment::NotInside
    );
    eprintln!("6-D containment took {:?}", started.elapsed());
}

/// Values that are not finite give `Unknown`, never a proof or a panic.
#[test]
fn non_finite_values_are_unknown() {
    let square = zonotope(&[0.0, 0.0], &[1.0, 0.0, 0.0, 1.0]);
    let broken = zonotope(&[f64::INFINITY, 0.0], &[0.5, 0.0, 0.0, 0.5]);

    assert_eq!(
        square.contains_point(&DVector::from_row_slice(&[f64::NAN, 0.0])),
        Containment::Unknown
    );
    assert_eq!(
        broken.zonotope_containment(&square, 0.0, 10),
        Containment::Unknown
    );

    let huge = zonotope(&[0.0, 0.0], &[1e308, 1e308, 1e308, -1e308]);
    let small = zonotope(&[0.0, 0.0], &[0.1, 0.0, 0.0, 0.1]);
    assert_eq!(
        small.zonotope_containment(&huge, 0.0, 10),
        Containment::Unknown
    );
    assert_eq!(
        small.zonotope_containment(
            &small.linear_map(&(DMatrix::identity(2, 2) * 1e300)),
            0.0,
            10
        ),
        Containment::Unknown
    );

    let broken = SparsePolyZonotope::from_zonotope(&broken);
    for splits in [0, 3] {
        assert_eq!(
            broken.zonotope_containment(&square, 0.0, splits),
            Containment::Unknown
        );
    }

    let unbounded = Zonotope::new(
        DVector::zeros(1),
        DMatrix::from_element(1, 1, f64::INFINITY),
    );
    assert_eq!(
        alpha_minus_alpha_squared().zonotope_containment(&unbounded, 0.0, 10),
        Containment::Unknown
    );
}

/// A tiny tolerance never loses an answer the zero tolerance proves.
#[test]
fn tiny_tolerance_keeps_the_proof() {
    let outer = six_d();
    let inner = dense_image(&outer, 8, 0.9);

    assert_eq!(
        inner.zonotope_containment(&outer, 0.0, 0),
        Containment::Inside
    );
    assert_eq!(
        inner.zonotope_containment(&outer, 1e-14, 0),
        Containment::Inside
    );
}
