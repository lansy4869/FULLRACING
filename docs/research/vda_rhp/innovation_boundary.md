# VDA-RHP Innovation Boundary

NOVELTY_GATE: OPEN
FULL_TEXT_REVIEW: COMPLETE
SOURCE_CODE_STATUS: NOT_FOUND_AFTER_DOCUMENTED_SEARCH
REPRODUCTION_FIDELITY: FUNCTIONAL_FULLTEXT_INFORMED

Opening this gate permits implementation; it does not assert universal novelty.

Full-text-informed functional reproduction of Kusuma & Kim (2025), independently implemented; original source code and complete parameterization were unavailable. Not an exact reproduction.

## Reviewed artifact

- Reviewer: Codex evidence registrar; this review establishes an implementation boundary, not legal advice or universal novelty approval.
- Review date: 2026-07-14.
- Local PDF: `/home/jetson/Downloads/Receding Horizon Smooth Trajectory Generation and Tracking for Autonomous Mapless Racing.pdf`.
- SHA256: `73c942e1d5b1ea2e89389113010988903164781dfda1dad2eebeb0c88bc3e51d`.
- Page count: 13.
- Bibliographic pages: 3302-3314.
- Embedded files: `NOT_FOUND_AFTER_DOCUMENTED_SEARCH` (the local PDF reported zero embedded files).

## Full-text implementation boundary

The reviewed paper confirms the following baseline scope:

1. Current-scan local centerline and width estimation follows Evans et al. 2024.
2. Cubic-spline normal-offset minimum-curvature QP and forward/backward speed profiling appear on pp. 3303-3304, Eq. (1)-(3).
3. Origin insertion, removal of negative-x segments, point-count-based width scheduling, and Python `quadprog` appear on pp. 3306-3307, Algorithm 1.
4. The committed reference trajectory is continuously transformed with odometry and regenerated at normalized progress `0.325` or displacement `2.5 m` on pp. 3307-3308, Algorithm 2.
5. Nonlinear MPC uses point-count-dependent diagonal Q/R, `N=5`, `T=0.125 s`, and CasADi/IPOPT on p. 3308, Eq. (11)-(13).
6. The paper reports average compute of 3.3 ms for minimum curvature and 15.3 ms for MPC and identifies delayed replanning and high lap-time variance as limitations on pp. 3312-3313.

These findings define functional targets and prior-art boundaries. They do not authorize copying code, importing a package dependency, claiming parameter equivalence beyond the located statements, or using an exact-reproduction label.

## Source-code and reproduction search

The local PDF embedded-file inventory, Springer article and supplement links, public author project links, and public GitHub/web searches by title, DOI, and author names were reviewed on 2026-07-14. The outcomes for embedded files, a supplement, an author repository, and a third-party full reproduction are each `NOT_FOUND_AFTER_DOCUMENTED_SEARCH`. This is a dated result of the documented search, never an absolute non-existence claim.

The functional reproduction must be independently implemented. The pinned upstream behavior, test-oracle, external-oracle, and forbidden-runtime dispositions are recorded in `upstream_sources.yaml`, with attribution obligations in `THIRD_PARTY_NOTICES.md`.

## Contribution overlap decisions

C1_OVERLAP_DECISION: NO_MATERIAL_OVERLAP_WITH_2025_FULL_TEXT

The paper describes current-scan local geometry and odometry transformation of a committed reference, but not explicit source/age/odometry-distance/support confidence or decay over historical boundary evidence. Current-scan extraction and constant-width inference remain established prior art.

C2_OVERLAP_DECISION: NO_MATERIAL_OVERLAP_WITH_2025_FULL_TEXT

The paper describes trajectory speed profiling and NMPC, but not a speed cap coupling trusted horizon with measured end-to-end delay, braking distance, tracking margin, footprint, and uncertainty. Visibility-limited conservative speed behavior remains established prior art.

C3_OVERLAP_DECISION: NO_MATERIAL_OVERLAP_WITH_2025_FULL_TEXT

The paper reports fixed trajectory-generation and MPC methods plus delayed-replanning limitations, but not deadline-driven compute-tier allocation using trusted horizon, geometry, scan age, predicted delay, and braking pressure. Anytime feasible SQP, early termination, and efficient motion primitives remain established prior art.

Broader-literature novelty is not proven for C1, C2, or C3. These decisions only close the overlap review against the 2025 full text and permit the independently implemented plans to proceed under the frozen evidence and reuse boundaries.
