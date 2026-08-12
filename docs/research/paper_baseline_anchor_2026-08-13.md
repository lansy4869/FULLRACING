# 论文 baseline anchor：Battle、FTG、Disparity、RHP、v9 与 Global PP

本页冻结 2026-08-12 至 2026-08-13 在 Jetson 上完成的论文 baseline
描述性 anchor。它回答的是“在同一仿真协议与各自原生配置下，这些完整系统如何表现”，
不是多随机种子统计检验，也不是实车安全认证。

## 方法身份与比较分组

Mapless 主比较包含五种方法：

| 显示名 | 仓库 ID | 在线信息 | 身份边界 | 声明速度上限 |
| --- | --- | --- | --- | ---: |
| Battle-Frozen | `battle` | LiDAR scan | 用户提供、逐字节冻结的实车工程基线；不是学术算法 | 约 2.7 m/s |
| FTG-BDEvan5-F | `ftg` | LiDAR scan | 固定 BDEvan5 commit 的行为型功能适配；不是 Sezer--Gokasan 原代码或精确复现 | 5.0 m/s |
| DE-F | `disparity` | LiDAR scan | 依据 Otterness 公开说明独立实现；速度律、曲率限制与平局规则是本地选择 | 3.0 m/s |
| RHP-OSQP-F | `rhp_fixed` | scan + relative odometry | 依据 Kusuma--Kim 2025 独立功能复现；用 OSQP/LTV MPC 替代作者的 CasADi/IPOPT NMPC | 1.0 m/s |
| Ours-v9 | `v9` | scan + relative odometry | FULLRACING 本文候选 | 3.2 m/s |

`global_pp` 使用完整赛道中心线和仿真器 reset-relative pose。它只作为
`map_aware_upper_bound` 单列，不进入 mapless 排名或因果结论。

选择这些方法的原因是它们覆盖工程反应式基线、经典 gap 方法、显式车宽反应式
方法、滚动时域优化方法以及本文方法。标准 DWA/RRT 需要 costmap/pose/goal 等不同
信息预算，当前仓库也没有可审计的同协议实现，所以没有为了增加方法数量而临时
改造后混入主表。DRL 同样需要预先冻结训练地图、训练预算、奖励和随机种子，不能
与纯在线规划器仓促混比。

## 冻结实验合同

- 仿真器：固定 `f1tenth_gym` commit `4fdb9c7e6fb7c701290f4dc18377d07c1681724f`；
- 地图：MCO、AUT、GBR 的 YAML/PNG/centerline 九个资产逐文件 SHA256 锁定；
- 车辆、LiDAR 与动力学相同；`dt=0.02 s`，`start_index=1`；
- 每格活动窗口 120 s，`scan_seed=12345`，碰撞后不自动 reset；
- 18 格执行顺序在运行前显式冻结，赛道之间使用顺序反转/混排；
- bridge 在正式开始前冻结 physics、sim time 和 scan RNG；控制器、recorder、
  monitor 与私有 relay 全部就绪后，首个有限因果命令触发 `step 0 -> step 1`；
- 计时和离线评价只使用这个受审计的活动窗口，启动期仍保留在原始 bag 中；
- 所有控制器只发布私有 `/drive_vda_shadow`，通过隔离 relay 进入 `/drive_sim`；
- 地图、中心线、圈数、进度和碰撞真值只供 simulator/offline evaluator 使用；
- 比赛结果与证据有效性正交：完整碰撞、120 s 未完圈仍是有效算法结果；
  基础设施无效才会令 campaign fail-stop。

这是 `native_as_configured` 对照。方法速度上限不同，因此圈时差同时包含路线、
控制和速度调度差异；不能把它解释为纯路径几何的单因素效应。控制器在冻结的
reset 观测上可以 warm-to-ready，所以这也不是 cold-start 时延对照。

## Anchor 结果

全部 18 格均为 `evidence_validity=VALID`，其中 12 格干净完圈、3 格碰撞 DNF、
3 格 120 s 未完圈。`—` 表示没有可报告的干净首圈时间；不会给 DNF 伪造
120 s 惩罚圈时。

### Mapless 主表

| Track | Method | Outcome | Laps | First clean lap (s) | Progress (m) | Collision/reset/nonfinite | Min clearance (m) | Speed p50/p90/max (m/s) |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| MCO | Battle | clean completion | 1 | 83.820 | 258.353 | 0/0/0 | 0.0209 | 1.945/2.246/2.700 |
| MCO | FTG | collision DNF | 0 | — | 16.585 | 1/0/0 | 0.0000 | 4.996/5.000/5.000 |
| MCO | Disparity | clean completion | 1 | 64.680 | 334.291 | 0/0/0 | 0.0193 | 2.987/3.000/3.000 |
| MCO | RHP-fixed | timeout, no lap | 0 | — | 72.493 | 0/0/0 | 0.5254 | 0.799/0.800/0.802 |
| MCO | v9 | clean completion | 1 | 78.260 | 275.692 | 0/0/0 | 0.0555 | 2.129/2.460/2.970 |
| AUT | Battle | clean completion | 2 | 44.640 | 256.701 | 0/0/0 | 0.0348 | 1.939/2.238/2.250 |
| AUT | FTG | collision DNF | 0 | — | 9.170 | 1/0/0 | 0.0000 | 4.938/4.999/5.000 |
| AUT | Disparity | clean completion | 3 | 35.980 | 321.087 | 0/0/0 | 0.0282 | 2.954/3.000/3.000 |
| AUT | RHP-fixed | timeout, no lap | 0 | — | 64.316 | 0/0/0 | 0.4724 | 0.610/0.800/0.802 |
| AUT | v9 | clean completion | 2 | 41.740 | 273.913 | 0/0/0 | 0.0541 | 2.132/2.462/2.475 |
| GBR | Battle | clean completion | 1 | 93.640 | 258.332 | 0/0/0 | 0.0039 | 1.946/2.248/2.700 |
| GBR | FTG | collision DNF | 0 | — | 79.707 | 1/0/0 | 0.0000 | 5.000/5.000/5.000 |
| GBR | Disparity | clean completion | 1 | 73.500 | 332.031 | 0/0/0 | 0.0140 | 2.987/3.000/3.000 |
| GBR | RHP-fixed | timeout, no lap | 0 | — | 24.400 | 0/0/0 | 0.4101 | 0.000/0.800/0.801 |
| GBR | v9 | clean completion | 1 | 87.360 | 276.751 | 0/0/0 | 0.0440 | 2.139/2.471/2.970 |

RHP 的 GBR speed p50 接近零是原始结果：该格 fallback/emergency rate 为
`0.702326`，不是缺失值。MCO、AUT、GBR 的 deadline-miss rate 分别为
`0.009335`、`0.026901`、`0.023256`；仅 MCO 低于预设 1% 门限。

### Map-aware 系统参考

| Track | Method | Outcome | Laps | First clean lap (s) | Min clearance (m) | Speed p50/p90/max (m/s) |
| --- | --- | --- | ---: | ---: | ---: | --- |
| MCO | Global PP | clean completion | 1 | 65.840 | 0.4756 | 2.994/3.000/3.000 |
| AUT | Global PP | clean completion | 3 | 35.720 | 0.5676 | 2.992/3.000/3.000 |
| GBR | Global PP | clean completion | 1 | 72.900 | 0.5103 | 2.995/3.000/3.000 |

### 预注册主对比：v9 与 Battle

| Track | Battle (s) | v9 (s) | Reduction (s) | Reduction (%) | Clearance Battle -> v9 (m) |
| --- | ---: | ---: | ---: | ---: | ---: |
| MCO | 83.820 | 78.260 | 5.560 | 6.633% | 0.0209 -> 0.0555 |
| AUT | 44.640 | 41.740 | 2.900 | 6.496% | 0.0348 -> 0.0541 |
| GBR | 93.640 | 87.360 | 6.280 | 6.707% | 0.0039 -> 0.0440 |

三条赛道上 v9 与 Battle 都是无碰撞干净完圈，因而圈时可直接配对比较。
Disparity 在三条赛道的条件首圈均更快，但最小净空分别仅为 0.0193、0.0282、
0.0140 m；FTG 三条赛道均碰撞；RHP 三条赛道均未完圈但有较大净空。

所有 mapless clean-completion 格的净空都低于项目冻结的 `0.43 m` 绝对门。
因此本文可以报告“固定仿真协议下的相对性能复现”，不能报告“整体安全验收通过”。
Global PP 通过净空门也不能反向用于证明 mapless 方法安全。

## 证据完整性与可复现性

运行绑定提交：`137dbfc27fb30e91a3f313e1dab959018891e0cd`  
overlay：`simulation-137dbfc27fb3`  
matrix SHA256：`09edef58e9ed293df45dca54c1023675a542a5969abffd4668029a5a8a6fc7ec`

本次独立校验结果：

- 18/18 status 行按 sequence 唯一且均为 `VALID`；
- 849 个 identity input SHA256 与当前冻结输入逐项匹配；
- 18 份 planned/generated/nested manifest 逐字节一致；
- 18/18 cleanup proof 为 complete，recorder 均收到 SIGINT；
- 90/90 expected process groups 均在结束后证明 absent；
- 无 `.db3-wal`/`.db3-shm` sidecar，无残留 ROS/rosbag 进程；
- 全量测试：`2882 passed, 6 skipped, 2 warnings`。

原始结果约 612 MiB，保留在被 Git 忽略的
`results/paper_anchor_137dbfc/`，不把 rosbag 推入 Git。小型派生文件的哈希为：

| Artifact | SHA256 |
| --- | --- |
| `campaign_plan.json` | `10c2df9e579bc7e5dbf75b42495180cc20d3b0df0e97fa0d677f5412e9722ccb` |
| `campaign_status.jsonl` | `4235f3df2154488e49c0f6f46155efc490adcc4f020d8642f26fa94b345d4755` |
| `matrix.lock.yaml` | `09edef58e9ed293df45dca54c1023675a542a5969abffd4668029a5a8a6fc7ec` |
| `manifest_registry.sha256` | `6862427b5ba33973c0163f7b802db62b9798f0ab644c3b7ef812840abfe38101` |
| `summary.json` | `c7a6eedd8900eeb517ecc434fe795de16751943cc2000ac10fcb04da85139502` |
| `summary.csv` | `6bd842be0d6f6f077acabe7616bdd576f0f35ba2639bac0c37d02531920f54e6` |
| `summary.md` | `c0cfe1abcd44fc2d3c258875644015dbffc3ac86d71532fd6ac04b87cedc4a00` |

复现命令：

```bash
./fullracing build
./fullracing paper-campaign anchor --results results/paper_anchor_137dbfc
./fullracing paper-summary results/paper_anchor_137dbfc
```

结果根必须是新路径；工具拒绝覆盖已有证据。

## 论文可以与不可以声称什么

可以声称：在这个固定 seed、固定起点、native-as-configured 仿真 anchor 中，
v9 在三条赛道均比 Battle 快约 6.5% 至 6.7%，且两者均无碰撞；v9 的净空也
高于 Battle，但仍未达到绝对门。

不可以声称：统计显著、跨 seed 稳健、纯规划结构造成全部收益、实车安全通过，
或者 Global PP 属于 mapless 方法。三条赛道是三个任务，不是同一总体的三个
独立重复；每个 `track x method` 目前只有一个固定 scan seed，所以不计算 p 值、
置信区间或“显著优于”。重复运行 seed 12345 只验证复现性，不会增加样本量。

下一阶段应先使用已冻结的 10 个全新 paired pilot seeds 估计方差和功效；如果
pilot 参与任何调参，它就不能再充当确认集。确认实验应冻结主对比、结局层级、
DNF 规则和 matched speed/steering/acceleration envelope，再使用每赛道至少 30 个
全新 paired seeds。当前 native 表仍应保留，并与 matched-envelope 表并列。

## 一手来源

1. Sezer, V. and Gokasan, M. “A novel obstacle avoidance algorithm:
   Follow the Gap Method.” *Robotics and Autonomous Systems* 60(9), 2012.
   <https://doi.org/10.1016/j.robot.2012.05.021>
2. Evans et al. “Unifying F1TENTH Autonomous Racing: Survey, Methods and
   Benchmarks.” 2024. <https://arxiv.org/abs/2402.18558>. 本实验 FTG 适配绑定
   <https://github.com/BDEvan5/f1tenth_benchmarks/tree/c9730789dd0fa85fc18dd4b600c5246e134ebe22>。
3. Otterness, N. “The Disparity Extender Algorithm, and F1/Tenth.” 2019.
   <https://www.nathanotterness.com/2019/04/the-disparity-extender-algorithm-and.html>。
   这是作者技术说明，不是同行评议论文。
4. Kusuma, A. A. K. A. and Kim, J.-S. “Receding Horizon Smooth Trajectory
   Generation and Tracking for Autonomous Mapless Racing.” *International
   Journal of Control, Automation and Systems* 23(11), 2025.
   <https://doi.org/10.1007/s12555-025-0581-9>；作者项目页：
   <https://sites.google.com/view/recedinghorizonplanner>。
5. Evans, B. D., Jordaan, H. W. and Engelbrecht, H. A. “High-performance
   Racing on Unmapped Tracks using Local Maps.” IEEE IV 2024.
   <https://arxiv.org/abs/2401.17732>。
6. Coulter, R. C. “Implementation of the Pure Pursuit Path Tracking
   Algorithm.” CMU-RI-TR-92-01, 1992.
   <https://publications.ri.cmu.edu/implementation-of-the-pure-pursuit-path-tracking-algorithm>。
7. O'Kelly et al. “F1TENTH: An Open-source Evaluation Environment for
   Continuous Control and Reinforcement Learning.” PMLR 123, 2020.
   <https://proceedings.mlr.press/v123/o-kelly20a.html>。

Battle 冻结文件没有可识别的上游许可证头或论文出处。论文可把它报告为作者持有的
in-house 工程对照及其 SHA256；在公开分发源码前，仍需由权利人确认授权。
