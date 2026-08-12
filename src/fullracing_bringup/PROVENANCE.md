# Hardware shadow/prearm provenance

This package is a bounded port of the working-tree safety chain used by
`runtime_tools/run_v9_track_guarded.sh` in `/home/jetson/slash_ws` on
2026-08-12.  The old tree was on branch `v9win0803` at
`adbdc0a80a3259dc5eba97a48be17ac20c1b09c7`, with the runtime files themselves
untracked.  They were copied from the live working tree, not reconstructed
from Git history.

| FULLRACING module | Old source | Old SHA-256 |
|---|---|---|
| `hardware_scan_pool_core.py` | `runtime_tools/v9_hardware_scan_pool_core.py` | `37abb337070a3db41e6e65914e6d1a7c59490a314501ec1a99092a69580a1659` |
| `hardware_scan_pool_node.py` | `runtime_tools/v9_hardware_scan_pool_node.py` | `c47e69e8576b0afc9b3a2adfb82f135aef146355a1cd9e06a59d4793046dbbc4` |
| `hardware_front_stop_core.py` | `runtime_tools/v9_hardware_front_stop_core.py` | `1ff292222a3cbf1bcb58122f65a708eb7107771caac2fe82d4a89e4dc4eb4e68` |
| `hardware_guard_core.py` | `runtime_tools/v5_hardware_guard_core.py` | `b7304c0bbd98e1a99225b5c910ffff055c5584cb1791278af2cb4a56d7357e72` |
| `hardware_guard_node.py` | `runtime_tools/v5_hardware_guard_node.py` | `f79685160654483a86a2e57b3cfd868b13b0afb4c7c874099765e279416aecc8` |

Intentional port changes are limited to package-relative imports, names and
fail-safer defaults matching the latest track runner: candidate
`/drive_v9_shadow`, raw/control scans `/scan_raw` and `/scan_control_hw`,
isolated output `/v5_hw/ackermann_cmd`, button 7, 1.2 m/s cap, 0.095 m LiDAR
offset from the geometric centre, and `arming_enabled=false`.  A true arm
request is rejected in this first-stage package; false/disarm remains
available.  No VESC, Ackermann-to-VESC converter, mux or public command topic
is part of this package.

The controller parameters are derived at launch time from the immutable formal
case `mco_mapless_rh_local_time_gain_lap.yaml`, whose expected SHA-256 is
`7e02b7de457ad27c85c6527ee33d48d6e9b5e5645f80081eed912dc366a71036`.
Hardware-only topic, steering-stability and side-commit overrides are then
applied and validated before launch actions are returned.
