# VDA-RHP Third-Party Notices and Reuse Obligations

This repository does not vendor the reviewed upstream Python implementation.
It now contains the independently wrapped, behavior-derived FTG adapter listed
below, together with the byte-exact upstream Apache-2.0 license.  The registry
also freezes other approved candidates and the obligations that apply if more
code or parameters are later adapted.  Source-file hashes identify reviewed
upstream bytes; they do not imply that those source bytes are present here.

## Runtime-derived candidates

### BDEVAN5_FOLLOW_THE_GAP_PY

- Project: [BDEvan5/f1tenth_benchmarks](https://github.com/BDEvan5/f1tenth_benchmarks)
- Pin: `c9730789dd0fa85fc18dd4b600c5246e134ebe22`
- License: `Apache-2.0`
- Selected file: `f1tenth_benchmarks/mapless_racing/FollowTheGap.py`
- SHA256: `ff306511c431a280ddfbddd178fa6057f92d25586bdd39b8121b821b6b6904dd`
- Approved boundary: adapt only scan/gap behavior behind the VDA pure safe interface. A future implementation must add no-gap, nonfinite-scan, and variable-beam-count fail-safe tests.

Any derived file must retain attribution and a prominent modification notice identifying the VDA changes and their date. Distribution must preserve the upstream Apache-2.0 license and any applicable NOTICE material.

### BDEVAN5_FOLLOW_THE_GAP_PARAMS

- Project: [BDEvan5/f1tenth_benchmarks](https://github.com/BDEvan5/f1tenth_benchmarks)
- Pin: `c9730789dd0fa85fc18dd4b600c5246e134ebe22`
- License: `Apache-2.0`
- Selected file: `params/FollowTheGap.yaml`
- SHA256: `c09778f02bfa2e28ff5de821694726e23bd27c5f8aecf6e99a361d681feb64c4`
- Approved boundary: use parameter names or behavior only through independently validated VDA configuration; no upstream value bypasses local safety-bound tests.

Any derived configuration must retain attribution and a prominent modification notice. Distribution must preserve the upstream Apache-2.0 license and any applicable NOTICE material.

#### SpaceRacing functional adapter (implemented 2026-08-09)

The approved behavior and parameters are now adapted at these paths:

- `src/slash_navigation/spaceracing_2026/spaceracing_2026/bdevan5_ftg_core.py`
- `src/slash_navigation/spaceracing_2026/spaceracing_2026/bdevan5_ftg_node.py`
- `src/slash_navigation/spaceracing_2026/third_party/BDEvan5_f1tenth_benchmarks_LICENSE.md`

Both Python files carry a prominent modification notice.  The implementation
extracts a pure function, adds ROS 2 topic isolation, validates the formal
1080-beam/4.7-radian scan contract, and fails closed on malformed, non-finite,
or no-gap evidence.  It intentionally retains the pinned implementation's
actual rightmost-first qualifying-segment selection; it does not relabel that
behavior as a true maximum-gap search.  No upstream Python package is imported
at runtime.  The installed license file is byte-identical to upstream
`LICENSE.md` (SHA256
`094bedda295c0702807d1027a00e1134f4cb71d523dc49f6d4b3caf589053068`).
The pinned upstream root contains no `NOTICE` or `NOTICE.md` file.

## Test-only and external oracles

### BDEvan5 local-map behavior oracle

`f1tenth_benchmarks/localmap_racing/LocalMapGenerator.py` at pin `c9730789dd0fa85fc18dd4b600c5246e134ebe22` and SHA256 `b6e88c757d9a6d5b0cef5b5ef550818978014434d7c5f767acd9d11be7ed033c` is behavior/oracle guidance only. A runtime boundary subset must be independently rewritten from scan geometry after removing every `trajectory_planning_helpers` dependency.

Do not vendor or import `local_opt_min_curv.py`, `LocalMap.py`, `LocalReference.py`, `LocalMapPP.py`, `LocalMPCC.py`, or `trajectory_planning_helpers`. The minimum-curvature file retains TUM/LGPL provenance despite the repository root Apache-2.0 license.

### f1tenth/f1tenth_planning formula oracles

The MIT-licensed project [f1tenth/f1tenth_planning](https://github.com/f1tenth/f1tenth_planning) is pinned at `70f0b6ccd09a975ee8711e132e75800da6cc61e0`.

- `f1tenth_planning/control/kinematic_mpc/kinematic_mpc.py`, SHA256 `5f8fe12ac5aa19f889f1af1930d0d42be563cb794303305671f5e0c684e6282f`
- `f1tenth_planning/utils/utils.py`, SHA256 `6528c20fa1709cc01a85488e58350a7b610d266bc4eb3a2176090b080d0249b1`

These files are test-only formula/oracle candidates. Do not add the package, CVXPY, or its solver closure as a VDA runtime dependency. Any later copied test fragment must preserve copyright and license text under the MIT license.

### alexliniger/MPCC external oracle

The Apache-2.0 project [alexliniger/MPCC](https://github.com/alexliniger/MPCC) is pinned at `bd331621ba47ae3326711922a863bdb1cdf2d2ea`. It remains external/oracle-only because its BLASFEO/HPIPM native dependency closure is not pinned for the ROS runtime. Do not vendor or link that dependency tree into VDA runtime.

GPL, LGPL, and unlicensed projects remain external comparison/oracle references only. No root repository license overrides a more restrictive file-level notice or dependency license.

## Obligations before any future vendoring or derivation

Before committing any third-party-derived code, configuration, formula fixture, or vendored artifact:

1. verify file-level provenance and the complete transitive dependency/license closure;
2. update upstream_sources.yaml with the exact upstream commit, branch, file path, SHA256, disposition, and dependency risk;
3. preserve copyright and license text and include any license or NOTICE file required for distribution;
4. add a prominent modification notice to every Apache-2.0-derived file or configuration;
5. update this notice with the affected repository path and the nature/date of local modifications;
6. rerun the dependency-ban and safety-contract tests before accepting runtime-derived behavior.
