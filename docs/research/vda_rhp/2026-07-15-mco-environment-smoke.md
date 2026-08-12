# MCO Isolated Environment Smoke — 2026-07-15

## Result

The existing ROS 2/F1TENTH simulation stack moved a vehicle on the local MCO
asset using a private command topic and an isolated ROS domain. This is an
environment smoke only. It is not evidence of the 2025 RHP functional
reproduction and is not a completed lap.

## Safety boundary

- Worktree: `/home/jetson/slash_ws/.worktrees/vda-rhp-foundation`
- ROS domain: `140`
- Command topic: `/vda_rhp/sim_drive`
- `/drive`: absent from the observed graph
- Command graph: one `battle_fast2_node` publisher and one
  `f1tenth_gym_bridge` subscriber
- No VESC, Livox, FAST-LIO, hardware bringup, or ackermann mux process was
  launched.
- Collision auto-reset was disabled.

The reusable script defaults to domain `141` and additionally forces
`ROS_LOCALHOST_ONLY=1`:

```bash
cd /home/jetson/slash_ws/.worktrees/vda-rhp-foundation
scripts/run_vda_rhp_mco_environment_smoke.sh
```

Use `USE_RVIZ=false` for a headless run. The script refuses `/drive` and any
ROS domain outside `120..179`.

## Observed moving window

An eight-second observer window recorded:

- `342` odometry messages;
- `343` private drive messages;
- `342` typed experiment-status messages;
- displacement: `5.069250143 m`;
- maximum measured speed: `1.5 m/s`;
- last commanded speed: `1.5 m/s`;
- accumulated progress at the end of the window: `58.671806 m`;
- collision count: `0`;
- reset count: `0`.

A second QoS-correct observer saw `146` full-scan messages in four seconds,
confirming that the first observer's zero scan count was only a reliable versus
best-effort QoS mismatch.

## Terminal observation

The legacy reactive controller later stopped safely rather than completing a
lap:

- progress: `72.097214 m`;
- MCO centerline length in the local asset: approximately `178.944 m`;
- collision count: `0`;
- reset count: `0`;
- final measured speed: effectively zero;
- final command speed: `0.0 m/s`;
- final pose: approximately `(33.08446, -37.97344)` in the simulator map frame.

The process group was then stopped with SIGINT and the bridge, planner, and
RViz exited cleanly.

## Reusable-script validation

The checked-in helper was then run headless on domain `141` with
`ROS_LOCALHOST_ONLY=1`. A six-second observer recorded:

- `291` odometry messages;
- `253` private drive messages;
- `292` experiment-status messages;
- displacement: `4.349753 m`;
- maximum measured speed: `1.5 m/s`;
- progress at observation end: `29.093229 m`;
- collision: `false`;
- reset count: `0`;
- `/drive`: absent.

The helper's rejection paths were also exercised: a domain outside `120..179`
and a requested `/drive` topic both exited with status `2` before launching any
node. The headless process group exited cleanly on SIGINT.

## Why this is not research evidence

- The legacy bridge publishes `/odom` in the global `map` frame. The formal
  mapless benchmark must instead use the foundation benchmark mode's
  zero-origin relative odometry and keep global truth evaluation-only.
- `battle_fast2` is only a moving environment probe. It has optional map and
  advisor interfaces even when global behavior is disabled.
- The local MCO asset comes from the installed `simple_f1tenth_drl` checkout.
  Its exact identity with the paper's Mco asset and its redistribution terms
  have not been established.
- The vehicle stopped before one lap, so this run is a successful environment
  smoke and a failed lap gate.

The next valid milestone is a new planner whose graph consumes only relative
odometry, scan, vehicle state, and configuration, with map/global truth routed
only to the evaluator.
