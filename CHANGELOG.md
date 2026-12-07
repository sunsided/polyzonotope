# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.5.0](https://github.com/sunsided/polyzonotope/compare/v0.4.2...v0.5.0) - 2026-12-07

### Added

- Add the intersection witness to zonotopes
- Add a certified intersection witness

### Changed

- Cover the collision branches from review
- Prove collisions from reachable sets
- Keep the simplex accurate over long runs
- Answer Unknown for a sparse set that is not finite
- Keep the containment checks clear of overflow
- Answer Unknown for an unbounded outer zonotope
- Check perturbed containment certificates against the truth
- Prove containment in zonotopes
- Pin the finite bounds of unbounded products and quotients
- Keep operations with an infinite operand exact
- Build the whole workspace for Cortex-M0 with sound
- Make sound mode work without std
- Re-export nalgebra and add a certified intersection witness ([#40](https://github.com/sunsided/polyzonotope/pull/40))
- Document the sound-mode panic on non-finite facet normals
- Re-export nalgebra from the crate root

### Fixed

- Fix the rustdoc link to a function-local constant

### Security

- Harden the containment checks

### Changed

- `sound` no longer needs `std` or inari: outward rounding now comes from error-free transformations (`TwoSum`, `TwoProduct`) with `f64::next_up`/`next_down`, so sound mode also runs on Cortex-M; exact operations still add no error generators
- The inari backend moved to the new `sound-inari` feature (needs `std` and x86-64 Haswell or AArch64), in both crates

### Added

- Re-export `nalgebra` from the crate root, so dependents use the same version as this crate ([#39](https://github.com/sunsided/polyzonotope/issues/39))
- `Zonotope::contains_point` and `Zonotope::zonotope_containment`: proven point and zonotope-in-zonotope containment. `Inside` comes from a Sadraddini–Tedrake certificate and `NotInside` from a separating direction, both checked with outward rounding; an optional depth-first vertex search decides the remaining cases within a node budget
- `SparsePolyZonotope::zonotope_containment`, the same refined by splitting, and `SparsePolyZonotope::point_enclosure`, a box around one point of the set
- The `microlp` feature (needs `std`) solves the certificate programs that are too large for the built-in dense simplex
- `SparsePolyZonotope::intersection_witness` and `Zonotope::intersection_witness`, a point of the set inside a polytope with its factor values, certified with the `sound` feature ([#37](https://github.com/sunsided/polyzonotope/issues/37))

## [0.4.2](https://github.com/sunsided/polyzonotope/compare/v0.4.1...v0.4.2) - 2026-11-22

### Changed

- Open the README with what the crate computes
- Link the crate to its page on the planning and search site
- Point the SBOM submission at the generated file
- Report dependencies and workflow findings to GitHub code security

## [0.4.1](https://github.com/sunsided/polyzonotope/compare/v0.4.0...v0.4.1) - 2026-11-22

### Changed

- Stop tracking Cargo.lock ([#31](https://github.com/sunsided/polyzonotope/pull/31))
- Describe the scope and audience of both crates in their READMEs
- Stop tracking Cargo.lock

## [0.4.0](https://github.com/sunsided/polyzonotope/compare/v0.3.0...v0.4.0) - 2026-11-21

### Added

- Add cubic_map for sparse polynomial zonotopes

### Changed

- Share the corner search, factor ranking and split loop

## [0.3.0](https://github.com/sunsided/polyzonotope/compare/v0.2.0...v0.3.0) - 2026-11-21

### Added

- Add a benchmark for nonlinear reachability
- Add linear reachability to polyzonotope-reach
- Add interval arithmetic and interval-matrix maps

### Changed

- Render the release PR title for several crates
- Build tests at opt-level 1
- Turn the repository into a workspace with polyzonotope-reach

## [0.2.0](https://github.com/sunsided/polyzonotope/compare/v0.1.0...v0.2.0) - 2026-11-20

### Added

- Add constrained polynomial zonotopes
- Add plotters examples and an RRT that keeps only proven-safe edges
- Add three-valued intersection and containment checks
- Add interval_hull_split, a hull tightened by branch and bound
- Add Girard and PCA order reduction
- Add quadratic_map for sparse polynomial zonotopes
- Add a sound mode with outward rounding via inari
- Support no_std with alloc
- Add the semver check to CI now that 0.1.0 is published

### Changed

- Word the unsplittable case of the checks accurately
- Word the no-factor case of the split hull accurately
- Address review: guard the CORA case count, match extractAfter
- Address review: plain-mode feasibility slack, outward slack halving
- Address review: unsplittable factors, README table, Unknown wording
- Skip factors split cannot take in the split hull
- Keep the halfspace constraint on the set's own β
- Sort polygon generators by the sign of the cross product
- Say that the proof verdicts are rigorous only with sound
- Cross-check enclosures and reductions against CORA
- Fall back to the plain hull when rounding crosses the split bounds
- Check Girard's box against the exact radius in sound mode
- Check quadratic_map against the exact square in sound mode
- Address review: exponent limit, compact growth, sound docs
- Check sound results against the stored error radius exactly
- Cover shape errors and the zonotope operations in tests
- Test the power helpers directly
- Check the no_std build in CI and document it
- Assert the β count in zonotope_coefficients
- Relate reachability to RRT planning in the README
- Index zonotope coefficients cyclically in from_zonotope_is_exact
- Leave zero generators out of to_zonotope
- Test from_zonotope, Zonotope::order and the new panics
- Explain in the README what the crate is for
- Run the semver check in task ci
- Reject NaN points and the order of zero-dimensional zonotopes
- Evaluate positional factor values without a HashMap
- Make the Zonotope fields private
- Test the Minkowski sum against independent factor values
- Keep independent generators in compact

### Dependencies

- Bump the version to 0.2.0 for the private Zonotope fields

### Removed

- Drop needless clones and repeated column builders

## [0.1.0](https://github.com/sunsided/polyzonotope/releases/tag/v0.1.0) - 2026-11-19

### Added

- Add strict lint table, clippy and rustfmt configuration
- Add release-plz and tag-triggered crates.io publishing
- Add CONTRIBUTING.md
- Add prek hooks and Copilot review instructions
- Add crate keywords, categories and README badges
- Add REUSE licensing metadata and a README license section
- Add cargo-deny, typos and Dependabot configuration
- Add Codecov configuration
- Add Taskfile and split CI into per-check jobs
- Add README
- Add a quadratic dependency example
- Add property tests
- Add sparse polynomial zonotopes
- Add zonotopes
- Add intervals and interval boxes

### Changed

- Report mermaid blocks without a closing fence
- Refuse to publish tags that are not on main
- Document every branch prefix the branch check accepts
- Run actionlint from its official image in CI
- Give release PRs an imperative title
- Separate statement blocks with blank lines in sparse.rs
- Document every item and fix pedantic clippy findings
- Use the README as crate docs and render mermaid on docs.rs
- Move property tests to tests/it and add criterion benches
- Update nalgebra to 0.35 and raise MSRV to 1.89
- Initial commit

### Fixed

- Fix β alignment in the split property
- Fix stale and dangling comments in workflows and configs
