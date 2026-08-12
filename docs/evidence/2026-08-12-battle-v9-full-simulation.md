# Battle Fast2 与 v9 完整仿真证据（2026-08-12）

## 结论

在 FULLRACING 的固定 MCO/AUT/GBR 六格矩阵中，Mapless-RH v9 相对冻结的 `battle_fast2_node.py` 基线通过性能复现；所有 v9 case 均为零碰撞、零复位、零非有限命令。历史固定的 `0.43 m` 绝对净空门没有通过，因此本结果不是实车安全批准，也不授权 arm 或提高实车速度上限。

```text
infrastructure_integrity: PASS
performance_reproduction: PASS
mco_v9_apex_semantic_audit: PASS
absolute_clearance_acceptance: FAIL
```

## 冻结身份

- 仿真源码提交：`ad9b4b662122d19105ea02d3eb4a8ab929cd5aa8`
- 原始 Battle SHA256：`0e348d4218b8ccf924a65a6fb35a98addd6ce5918926520c3a566fe1cbe0b69c`
- v9 controller SHA256：`28ede3c4665ad6d6122b3755c3f3b6e1f1c3409f1558bf77c8b8fa2437edc6d2`
- Gym scan RNG：`12345`
- 起点：`1`
- 仿真步长：`0.02 s`
- 每个正式 case 时长：`120 s`
- 执行方式：六格严格顺序运行，localhost/DDS domain 隔离
- 本机证据根：`/home/jetson/FULLRACING/results/full_20260812_ad9b4b6`

外部依赖 commit、Python 版本和九个地图资产 SHA256 由该结果根内的 `matrix.lock.yaml`、`dependencies.lock.yaml` 与 `track_assets.sha256` 冻结；每个 cell 另有 `case_source_identity.yaml` 和规范化后的 immutable manifest。

## 本轮结果

| 赛道 | Battle | v9 | v9 相对结果 | Battle / v9 最小净空 |
|---|---:|---:|---:|---:|
| MCO | 85.740 s，0 碰撞 | 79.680 s，0 碰撞 | 快 6.060 s（7.068%） | 0.0304 / 0.0721 m |
| AUT | 46.240 s，0 碰撞 | 43.600 s，0 碰撞 | 快 2.640 s（5.709%） | 0.0405 / 0.0493 m |
| GBR | 0 圈，碰撞终止 | 89.440 s，0 碰撞 | v9 完圈，Battle DNF | 0.0000 / 0.0428 m |

MCO 与 AUT 两组均使用本轮新生成的 Battle 数据作直接比较，不用 2026-08-09 的历史成绩代替。GBR Battle 的 primary outcome 精确为 `collision/collision_observed`；v9 为 `completed/duration_reached`，完成一圈。

## 证据完整性

- 六个 cell 均生成 manifest、参数、ROS 图、进程表、事件、metrics、verdict 和 rosbag。
- 六个 cleanup proof 均为 `cleanup_complete=true`，无 cleanup failure；每格所有 expected process group 都出现在 absent 集合中，recorder 均收到 SIGINT。
- 六个 bag 共记录 `193867` 条消息；SQLite 数据文件合计 `232562688` 字节，本机结果目录约 `225 MiB`。
- MCO v9 独立 APEX bag 审计读取 `5718` 条 schema-16 state message，识别一条授权链；最大授权计算时间 `3.631 ms`（预算 `5 ms`），最大 handoff age `17.359 ms`（上限 `50 ms`），审计结果 PASS。
- 运行结束后的进程审计未发现 ROS、DDS、rosbag、VESC、Livox 或点云转换进程。

根证据校验和：

```text
a3cdaafa148285703cababf54862689f072afc94cfd18f6f5342bfe95bce16fd  summary.json
c399d4bb0b059bc68317986b93ec8c0edb111f60659fd99ae8892256f2eb688a  matrix.lock.yaml
f6bab78af99a2280044722660b9fb8f743b75c45f592832b53a52f31ab84c629  campaign_status.csv
```

原始 bag 和完整运行目录被 `.gitignore` 排除，不随仓库分发。上述摘要不能替代本机的逐文件 SHA256 绑定；需要复核原始轨迹时应读取保留的 immutable 结果根。

## 构建与测试

- ROS 2 Foxy 隔离 overlay：7 个包构建成功。
- 仓库全量测试：`2732 passed, 6 skipped, 2 warnings in 96.15 s`。
- MCO 两格 smoke：基础设施 PASS、性能未评估、两格均 `completed/duration_reached`、零碰撞、完整清理。
- 正式命令退出码：0。

复现命令：

```bash
./fullracing deps --install-python
./fullracing build
./fullracing test
./fullracing sim smoke --results results/smoke_01
./fullracing sim full --results results/full_01
```

## 明确限制

1. 所有 case 都没有达到 `0.43 m` 绝对净空门；相对性能 PASS 不会覆盖这个 FAIL。
2. 本轮没有运行 Livox、VESC、旧 `f1tenth_stack`、硬件 shadow 或任何 arm/实车命令。
3. `mapless-reactive.service` 在仿真后为 enabled 但 inactive；实车前仍须由现场操作者 `disable --now` 并复核无旧 ROS/VESC 进程。
4. 首阶段 hardware shadow 不包含 VESC 执行器；其 Livox、点云转换和 `/odom` 现场依赖也不属于这个自包含仿真闭包。
5. 初次实车仍应保持 `1.2 m/s` 总上限，并经过 shadow、抬轮、0.30/0.60/1.20 m/s 封闭场地逐级验证；不能由本报告直接跳到提速实车运行。
