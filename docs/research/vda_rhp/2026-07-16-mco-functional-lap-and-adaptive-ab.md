# MCO 2025-Functional Complete-Lap and Adaptive-Handoff A/B Evidence

**Date:** 2026-07-16
**Status:** first fixed/adaptive complete-lap pair accepted; repeated thesis
evaluation remains open.

## Claim boundary

Use this exact label for the baseline:

> Full-text-informed functional reproduction of Kusuma & Kim (2025),
> independently implemented; original source code and complete
> parameterization were unavailable. Not an exact reproduction.

This report does not claim access to the authors' implementation, exact track
reproduction, exact parameter recovery, or paper-equivalent performance. The
available full text informed the structure. The implementation is independent.

The small proposed master's contribution is **scan-consistency adaptive
trajectory handoff**. Current-scan corridor extraction, minimum-curvature
optimization, speed profiling, committed-reference transport, and MPC tracking
belong to the functional baseline and are not claimed as new contributions.

## Implemented closed-loop architecture

```text
LaserScan in the current vehicle frame
  -> paired local boundaries, centerline, and usable widths
  -> clean-room normal-offset minimum-curvature QP
  -> forward/backward speed profile
  -> fresh candidate versus odometry-transformed committed reference
  -> fixed or scan-consistency adaptive handoff
  -> N=5, T=0.125 s Ackermann tracker
  -> /drive_vda_shadow -> /drive_sim
```

The paper used a nonlinear optimization stack whose complete implementation and
parameters were unavailable. CasADi/IPOPT was unavailable in this workspace,
so the tracker is a persistent OSQP linear-time-varying approximation. This is
a deliberate, declared substitution and prevents an exact-reproduction claim.

Planner authority stayed isolated: the simulation path was
`/drive_vda_shadow -> /drive_sim`; the VDA planner did not publish `/drive`.
Map truth, global progress, lap count, and collision state were evaluator-only
signals and were not planner inputs.

## Frozen first-pass policy

The fixed baseline retains the paper-shaped mandatory lifecycle:

- commit when normalized progress reaches `0.325` or displacement exceeds
  `2.5 m`;
- never delay a mandatory fixed handoff.

The optional adaptive policy recommends an earlier commit only when all of the
following hold:

- normalized disagreement `e_cons >= 0.35` for `K=3` consecutive valid scans;
- at least `0.50 s` has elapsed since the prior handoff;
- the candidate is feasible and a `base_link` candidate has at least 10 points;
- both the candidate metadata and independent current-scan certificate report
  clearance at least `0.53 m`;
- exact committed progress is inside `[0.30, 0.325)`.

The optional `0.53 m` reserve equals the physical `0.43 m` clearance contract
plus the frozen `0.10 m` maximum handoff-discontinuity allowance. Qualifying
evidence may accumulate before progress `0.30`, capped at `K-1`; authorization
still requires a complete current valid frame inside the bounded window.

## Formal terminal evidence

Every directory below contains the prepared manifest and parameters, raw bag
binding, graph and vehicle-contract evidence, `metrics.json`, and terminal
`verdict.md`.

The first-lap crossing times below were audited from the first evaluator-status
sample whose lap count reached one; they are not inferred from terminal process
wall time.

- fixed `60 s` PASS:
  `results/vda_rhp_mco_fixed_60s_v48_hybrid_wall_certificate/rhp_mco_fixed_60s/rhp_2025_functional/mco/seed_001/`
- fixed complete-lap PASS:
  `results/vda_rhp_mco_fixed_lap_v46_terminal_sliver_recovery/rhp_mco_fixed_lap/rhp_2025_functional/mco/seed_001/`
- adaptive `60 s` PASS:
  `results/vda_rhp_mco_adaptive_60s_v53_fast_finite_validation/rhp_mco_adaptive_60s/rhp_2025_functional/mco/seed_001/`
- adaptive complete-lap PASS:
  `results/vda_rhp_mco_adaptive_lap_v50_fast_finite_validation/rhp_mco_adaptive_lap/rhp_2025_functional/mco/seed_001/`

### Gate and performance summary

| Metric | Fixed `60 s` | Adaptive `60 s` | Fixed lap | Adaptive lap |
| --- | ---: | ---: | ---: | ---: |
| terminal verdict | PASS | PASS | PASS | PASS |
| progress delta | `46.120464 m` | `46.092358 m` | `194.398453 m` | `205.183655 m` |
| lap count | `0` | `0` | `1` | `1` |
| first lap crossing | unavailable | unavailable | `311.019989 s` | `297.720001 s` |
| collision / reset | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` |
| minimum clearance | `0.613216 m` | `0.588131 m` | `0.496185 m` | `0.502199 m` |
| candidate feasible rate | `99.545%` | `97.959%` | `96.245%` | `96.076%` |
| committed coverage | `100.000%` | `100.000%` | `99.789%` | `99.578%` |
| deadline-miss rate | `0.455%` | `0.454%` | `0.970%` | `0.338%` |
| emergency / fallback rate | `0.455% / 0.455%` | `0.680% / 0.680%` | `1.561% / 1.561%` | `0.886% / 0.886%` |
| lateral-error RMS | `0.013755 m` | `0.014776 m` | `0.023166 m` | `0.019389 m` |
| heading-error RMS | `0.020979 rad` | `0.023449 rad` | `0.070163 rad` | `0.052943 rad` |
| handoff-discontinuity P95 | `0.049079 m` | `0.040088 m` | `0.071766 m` | `0.063947 m` |
| MPC success rate | `100.000%` | `100.000%` | `99.958%` | `100.000%` |
| MPC solve P95 | `3.235 ms` | `3.272 ms` | `3.214 ms` | `3.134 ms` |
| planner latency P50 / P95 / P99 | `69.226 / 97.250 / 109.242 ms` | `68.130 / 93.419 / 113.803 ms` | `67.687 / 97.526 / 124.456 ms` | `65.996 / 91.520 / 109.873 ms` |
| adaptive consistency P50 / P95 | unavailable | `0.142481 / 0.541801` | unavailable | `0.168753 / 0.557977` |
| adaptive consistency-valid rate | unavailable | `97.000%` | unavailable | `87.141%` |
| adaptive evaluation rate | unavailable | `90.703%` | unavailable | `89.578%` |
| adaptive trigger / switch rate | unavailable | `1.000% / 0.907%` | unavailable | `0.801% / 0.717%` |
| trigger-to-switch success | unavailable | `100.000%` | unavailable | `100.000%` |

The complete-lap adaptive trajectory also remained within the reported dynamic
envelope: maximum absolute curvature `1.76894 1/m`, curvature rate
`2.99563 1/m^2`, steering `0.416378 rad`, and commanded speed `0.802273 m/s`.

### Adaptive-trigger audit

The immutable adaptive complete-lap bag contains 17 trigger frames. Their exact
pre-switch committed-progress values are:

```text
0.305514, 0.313678, 0.323966, 0.313541, 0.311589, 0.307781,
0.306132, 0.310291, 0.312209, 0.304702, 0.309169, 0.323465,
0.313805, 0.319041, 0.304755, 0.309789, 0.300551
```

Thus every observed adaptive trigger is inside `[0.30, 0.325)`. Across those
adaptive triggers, maximum handoff discontinuity is `0.066287 m`, below the
`0.10 m` contract, and minimum fresh debug clearance is `0.53291 m`, above the
`0.53 m` authorization reserve. The artifact's global maximum handoff
discontinuity is `0.193707 m`; that statistic also includes mandatory baseline
commits and is not the adaptive-trigger maximum or the declared P95 gate.

## What was fixed, including failed experiments

Failures were preserved as evidence and were used to distinguish safety bugs,
evaluator semantics, and performance effects.

1. The corridor safety path was hardened with a two-tier wall certificate:
   conservative guarded observed-wall geometry first, followed by exact raw
   endpoint/polyline escalation when needed. The first footprint yaw is now
   evaluated at the physical origin. These changes avoid both optimistic wall
   clearance and avoidable conservative rejection.
2. Terminal local-map slivers could leave no trackable reference. A midpoint
   recovery and a `0.4 m` current-scan-certified recovery arc with zero terminal
   speed were added so the controller can leave the sliver without weakening
   clearance gates.
3. Early adaptive commits initially shifted the lifecycle too far into turns.
   The authorization interval was bounded to `[0.30, 0.325)`, with `0.53 m`
   fresh reserve and the `N>=10` visibility rule.
4. A valid geometry score was previously marked invalid whenever a stricter
   safety prefilter rejected the optional switch. Score validity and trigger
   authorization are now orthogonal audit facts; the real score is retained,
   while the switch still rejects and the consecutive state still resets.
5. Built-in finite-number validation was optimized without changing arbitrary
   integral semantics. A 100-frame offline profile fell from about `7.58 s` to
   `6.85 s`; this helped retain the deadline margin in the final run.

| Preserved run | Terminal observation | Diagnosis / action |
| --- | --- | --- |
| `vda_rhp_mco_adaptive_lap_v46_near_turn_handoff` | FAIL; no lap, clearance `0.4036 m`, emergency `6.126%` | early phase shift into a turn; introduced the bounded progress window and stricter eligibility |
| `vda_rhp_mco_adaptive_lap_v47_bounded_progress_window` | FAIL; lap `1`; safety gates pass; consistency-valid `60.96%` | evaluator conflated a safety-ineligible trigger with invalid score geometry; corrected audit semantics without authorizing extra switches |
| `vda_rhp_mco_adaptive_lap_v48_consistency_audit` | FAIL; lap `1`; consistency-valid `85.97%`; deadline `1.392%`, emergency `2.152%` | semantics fixed, but runtime margins missed; profiled validation hot paths |
| `vda_rhp_mco_adaptive_lap_v49_physical_certificate_early_exit` | FAIL; no lap; emergency `69.21%`, MPC success `31.01%` | an aggressive shortcut skipped trust/heading recovery after the physical certificate and led to repeated `primal infeasible`; the shortcut was fully reverted |
| `vda_rhp_mco_adaptive_lap_v50_fast_finite_validation` | PASS; lap `1`; all declared gates pass | robust recovery retained; only the semantics-preserving finite-validation fast path remained |

The `v49` failure is especially important: a physical clearance certificate
alone was insufficient justification to skip trajectory-shape recovery. The
failed optimization is not part of the final implementation.

## First A/B interpretation

For this one non-simultaneous seed pair:

- adaptive first-lap crossing is `13.300 s`, or `4.28%`, lower than fixed;
- adaptive handoff-discontinuity P95 is about `18.3%` lower in the `60 s` pair;
- adaptive handoff-discontinuity P95 is about `10.9%` lower in the lap pair;
- both complete-lap runs pass every declared gate with zero collision/reset.

These results show that the proposed trigger is live, bounded, and compatible
with a successful lap. They do not prove the planned `30%` handoff improvement,
lap-time variance reduction, or statistical significance.

| Preregistered direction | Status after one pair |
| --- | --- |
| handoff P95 improves by at least `30%` | not established; observed `10.9%` on the lap pair |
| lap-time variation improves by at least `20%` | cannot be evaluated with one sample per mode |
| mean lap time no worse than `+2%`, target `1–3%` faster | encouraging single observation (`4.28%` faster), not a mean |
| collision, clearance, and solver success do not regress | both runs pass for this pair |
| switching remains bounded and does not chatter | observed trigger rate `0.801%`; repeated-run confirmation needed |

## Verification

The final source state completed:

- `519` ROS-free core tests;
- `86` planner tests;
- `820` benchmark/bridge tests;
- `7` message-contract tests;
- total: `1,432` passing tests;
- a successful five-package `colcon build --symlink-install` for
  `vda_rhp_core`, `vda_rhp_msgs`, `vda_rhp_planner`, `vda_rhp_benchmark`, and
  `f1tenth_gym_ros_bridge`.

## Limitations and fastest next route

The current evidence is one track and one seed per mode. Fixed and adaptive
runs were not simultaneous, and they were not all generated from one frozen
commit, although final changes outside adaptive mode were limited to shared
validation and hardening. AUT assets have not yet been accepted as a second
frozen evaluation track. No real-vehicle result exists, and the vehicle
contract remains explicitly simulation-only provisional for hardware.

The shortest defensible route from here is:

1. freeze one source revision and bind the four accepted MCO records to it;
2. run six fixed and six adaptive MCO laps without tuning between samples;
3. reconcile AUT map provenance and repeat six fixed and six adaptive laps;
4. report lap-time mean/standard deviation, paired differences where valid,
   confidence intervals, effect sizes, handoff P95, collision/reset, clearance,
   solver success, and latency;
5. keep scan-consistency handoff as the only required contribution; do not make
   C1/C2/C3, MPCC, HIL, or higher speed prerequisites for the first thesis
   result;
6. only after frozen simulation evidence, validate the vehicle contract and
   start conservative low-speed hardware tests.

If repeated runs show a null or mixed adaptive effect, report that result and
begin a separately declared tuning phase. Do not reinterpret this single pair
as a confirmed master's contribution.
