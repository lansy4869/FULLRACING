# FULLRACING

FULLRACING 是一个从 Battle Fast2 实车基线继承出来、以“先完成可审计仿真，再进入实车 shadow/prearm”为边界的 ROS 2 Foxy 工作空间。第一版候选采用已经在同条件仿真中胜过 Battle 的 Mapless-RH v9 selective-APEX 控制器，不把未经证明更快的 v12/SN 分支冒充正式版本。

当前稳定入口只运行 localhost 隔离仿真：

```text
v9 or frozen Battle -> /drive_vda_shadow -> guarded relay -> /drive_sim
```

它不会启动 VESC、Livox、旧 `f1tenth_stack`，也不会发布公共 `/drive`。

## 为什么选 v9

用户确认的原始文件保存在 `baselines/battle_fast2_node.py`，SHA256 为：

```text
0e348d4218b8ccf924a65a6fb35a98addd6ce5918926520c3a566fe1cbe0b69c
```

benchmark 中的冻结 base64 解码后与它逐字节一致。`spaceracing_2026/battle_fast2_node.py` 是 v9 继承所需的扩展父实现；FULLRACING 把它的默认输出从公共 `/drive` 收紧到 `/drive_vda_shadow`，当前派生 SHA256 为 `dcca7c...`，不再等于旧工作树的 `685f38...`。两者不能与原始 Battle 基线互相覆盖。

v9 在 Battle 的局部反应基础上加入连续安全速度、候选轨迹滚动预测和选择性弯心预瞄。它主要通过减少不必要的转向和减速来缩短圈时，而不是把实车速度上限简单调高。

2026-08-09 的历史同条件参考结果为：

| 赛道 | Battle | v9 | 参考结论 |
|---|---:|---:|---|
| MCO | 85.400 s | 79.580 s | v9 快 5.820 s（6.815%） |
| AUT | 46.140 s | 43.300 s | v9 快 2.840 s（6.155%） |
| GBR | 碰撞 DNF | 90.140 s 完圈 | v9 零碰撞完圈 |

这些是历史参考，不是对任意机器或实车的保证。新运行只依据自己生成的 rosbag、metrics、cleanup proof 和语义审计作结论。

## 从零复现

要求：Ubuntu 20.04、ROS 2 Foxy、Python 3.8，以及约 250 MB 的完整六组 rosbag 空间。

```bash
git clone git@github.com:lansy4869/FULLRACING.git
cd FULLRACING

# 拉取固定 commit；地图只作为外部评测资产，不被本仓库重新分发
./fullracing deps --install-python

# 当前 Jetson 如果已有本地 Git 镜像，可避免网络下载
FULLRACING_F110_SOURCE=/home/jetson/f1tenth_gym \
FULLRACING_MAP_SOURCE=/home/jetson/simple_f1tenth_drl \
  ./fullracing deps

./fullracing build
./fullracing test

# 约 30 秒，仅检查启动、ROS 图、录包与清理；不形成“更快”结论
./fullracing sim smoke --results results/smoke_01

# MCO 成对正式复现，约 6 分钟
./fullracing sim mco --results results/mco_01

# MCO/AUT/GBR × Battle/v9，共六个 120 秒 case，约 18 分钟
./fullracing sim full --results results/full_01
```

所有结果根目录必须是新路径；工具拒绝覆盖已有证据。`--resume` 只允许从完整 cell 边界继续，已经具有完整 `metrics.json` 和 cleanup proof 的 cell 不会重跑；如果中断留下半成品 cell，应保留它作为失败记录并换一个全新结果根，不得删除后伪装成无中断运行。

六组正式 case 固定使用 `simulator_scan_seed=12345`、`start_index=1`、`dt=0.02 s`。旧证据目录名里的 `seed_001` 只是历史标签；当时 Gym 未显式传参而实际也使用默认 RNG 12345。FULLRACING 把标签修正为 `seed_12345`，物理随机条件不变，但不再沿用会误导的旧命名。

Jetson 冷启动时 Gym 的 Numba/LLVM 首次编译可能超过 15 秒；矩阵只把 simulator bridge 的启动握手预算设为 120 秒，内部 recorder/monitor 仍跟随非 simulator 进程的 15 秒预算。这段时间发生在计时车辆运行之前，不改变每个 case 的 15/120 秒评测时长。工具不依赖机器上偶然存在的 JIT cache。

生成器会用 benchmark 自身的 `CaseManifest` 做一次幂等规范化，将 `package://` 车辆合同解析到当前源码快照，并固定所有 ROS 参数顺序；根 manifest 与 runner 内部 immutable manifest 必须严格等值，否则 campaign 按基础设施失败处理。

环境也可单独核验：

```bash
./fullracing check
./fullracing check --json
```

## 如何读仿真结论

`summary.json` 和 `summary.md` 总是分别报告：

- `infrastructure_integrity`：录包、ROS 图和进程清理证据是否完整；
- `performance_reproduction`：MCO/AUT 是否严格快于 Battle、GBR 是否完成优势，以及 v9 是否零碰撞/零复位/零非有限命令；
- `absolute_clearance_acceptance`：所有 case 是否达到历史固定的 `0.43 m` 绝对净空门；
- `mco_v9_apex_semantic_audit`：MCO v9 的 schema-16 预瞄授权链是否通过独立 bag 审计。

允许且历史上预计出现：

```text
performance_reproduction: PASS
absolute_clearance_acceptance: FAIL
```

这表示“在固定仿真条件下相对更快”得到复现，同时绝对净空验收没有通过。它不是实车安全批准，也不能隐藏第二项失败。

## 旧启动命令如何迁移

原来的五条 launch 不应原样拼接：

- `f1tenth_stack/bringup_launch.py` 会直接启动 VESC 和 Ackermann 转换器；
- Livox `xfer_format=4` 时，PointCloud2 是 `/livox/lidar/pointcloud`，`/livox/lidar` 是 CustomMsg；
- 旧 linefit 配置订阅了错误消息类型；
- 旧 pointcloud-to-laserscan 的 `scan_time=0.3333`/`0.05` 均不满足已验证的 `0.10 s` front-stop 合同；
- 旧 `range_min=0.45` 会屏蔽 `0.40 m` 硬停区。

因此 linefit/RViz 只可作为隔离的可视化支路。正式实车链必须使用 `/livox/lidar/pointcloud -> /scan_raw -> 当前帧 min pool -> /scan_control_hw -> /drive_v9_shadow -> guard`，并在独立的现场 prearm 流程中显式启用执行器。详见 `docs/hardware/SAFETY_BOUNDARY.md`。

## 仓库结构

```text
baselines/                    原始 Battle 冻结副本
config/                       依赖、地图哈希和 3×2 矩阵锁
src/slash_navigation/         v9、VDA 核心/消息/车辆合同
src/slash_sim/                Gym bridge 与可审计 benchmark
src/fullracing_bringup/       仅 shadow/prearm、不可 arm 的实车第一阶段
tools/                        构建、case、campaign 和 bag auditor
tests/                        仓库级隔离/矩阵合同测试
runtime_generated/            本机构建产物（忽略）
.deps/                        固定 commit 的外部依赖（忽略）
results/                      rosbag 与 metrics（忽略）
```

benchmark 源目录里仍保留少量上游研究 case 供溯源；Battle/v9 一键入口只支持
原六格矩阵锁指定的两份 MCO template，论文入口另有六份显式白名单 template。
两条入口都会由生成器重绑 AUT/GBR 地图；不要直接运行未列入任一矩阵的旧 YAML。

## 论文 baseline 实验

论文实验使用独立的 `config/paper_baseline_campaign.yaml` 和
`tools/paper_case_projection.py`；它们不会改变上面的 Battle/v9 六格复现矩阵。
当前冻结的方法为：

- `battle`：用户提供并按字节冻结的实车工程基线，不宣称是论文原作者实现；
- `ftg`：固定 BDEvan5 commit 的行为型功能适配，不宣称是 Sezer--Gokasan 原代码；
- `disparity`：根据 Otterness 公开算法说明独立实现，未复制第三方代码；
- `rhp_fixed`：Kusuma--Kim 2025 全文指导的独立功能复现，使用 OSQP/LTV
  后端，不是作者 CasADi/IPOPT NMPC 的精确复刻；
- `v9`：本文候选方法；
- `global_pp`：使用完整中心线和仿真器 reset-relative 位姿的 Pure Pursuit，
  仅作为 map-aware 系统上界，严禁混入 mapless 排名。

先构建与当前 commit 匹配的 overlay，再用全新结果根运行单格：

```bash
./fullracing build
./fullracing paper-case mco disparity 12345 15 \
  results/paper_smoke_mco_disparity
```

完整的固定 seed 描述性 anchor 会按矩阵中显式冻结的顺序依次运行 18 格，
并将预生成 manifest、矩阵锁、追加式状态和汇总表放在同一结果根：

```bash
./fullracing paper-campaign anchor \
  --results results/paper_anchor_$(git rev-parse --short=7 HEAD)
./fullracing paper-summary \
  results/paper_anchor_$(git rev-parse --short=7 HEAD)
```

输出的 `summary.csv`、`summary.md` 和 `summary.json` 将证据有效性与比赛结果
分开；碰撞或 120 秒未完圈仍是有效的算法负结果，圈时保持为空，不会伪造为
120 秒。`global_pp` 只出现在 map-aware upper-bound 分组。

paper matrix 中的 `anchor` 只做固定 RNG=12345 的描述性复现；10 个全新、
真实传入 Gym 的 `pilot_seeds` 用于估计 paired 方差，不能直接当确认性显著性
结论。正式确认实验应根据 pilot 功效计算另建新版本矩阵，且每赛道不少于 30 个
全新 paired seeds。碰撞、120 秒未完圈和控制器 DNF 都必须保留；基础设施失败
单列，不得删除不利运行或伪造惩罚圈时。

当前 `native_as_configured` profile 的速度上限并不相同（RHP 1.0 m/s、Battle
约 2.7 m/s、FTG 5.0 m/s 等），所以它比较的是“原生配置端到端系统”，不是纯路径
算法。论文应另做相同速度/转角/加速度 envelope 的次要实验，并同时报告两张表。
一次六方法三赛道 anchor 约 0.8 小时/0.7 GiB；10-seed pilot 约 8 小时/7 GiB。

2026-08-13 已在提交 `137dbfc` 上完成一轮 18 格 anchor：18/18 证据有效。
v9 相对 Battle 在 MCO、AUT、GBR 的首圈时间分别缩短 6.633%、6.496%、
6.707%；FTG 三赛道均碰撞，Disparity 三赛道均完圈但净空很低，RHP 三赛道
均无碰撞但 120 秒未完圈。完整方法身份、表格、证据哈希与可引用限制见
[`docs/research/paper_baseline_anchor_2026-08-13.md`](docs/research/paper_baseline_anchor_2026-08-13.md)。
该 anchor 只有一个 simulator seed，不能产生显著性结论；所有 mapless 完圈格也
仍未达到冻结的 `0.43 m` 绝对净空门。

依赖 commit、Python 精确版本和九个地图资产 SHA256 都在 `config/` 中冻结。`simple_f1tenth_drl` 根目录没有可确认的 LICENSE，因此地图由使用者从固定上游 commit 获取，本仓库不重新分发。

## 安全状态

仿真复现完成前禁止把候选输出接到 `/drive`。即使仿真通过，初次实车也保持 `1.2 m/s` 总上限，通过 shadow、抬轮、低速封闭场地逐级验证；提速应来自路线和转向稳定性，而不是直接提高最大速度。

旧主机上还发现启用但入口失效的用户服务 `~/.config/systemd/user/mapless-reactive.service`，会每约 2 秒重启一次。进入任何实车部署前必须由操作者显式禁用并确认无旧 ROS/VESC 进程；本仓库不会替用户修改 systemd 状态。

仓库提供的首阶段硬件入口也只是不可 arm 的 shadow 图：

```bash
ros2 launch fullracing_bringup hardware_shadow.launch.py \
  target:=hardware stage:=shadow max_speed_mps:=1.2
```

它会启动传感器到 guard 的隔离链，但没有 VESC、Ackermann-to-VESC 或自动 arm 路径，`/v5_hw/ackermann_cmd` 也没有执行器消费者。本次交付只做静态合同和单元测试，不会在无人看护时启动它。

## License

本仓库原创编排代码采用 Apache-2.0。第三方代码和冻结研究来源保留各自许可证及 provenance；参见各包和 `docs/research/vda_rhp/THIRD_PARTY_NOTICES.md`。
