# Mapless RH：Battle Fast2 基线冻结与混合恢复正式 A/B 报告

**日期：** 2026-07-17
**状态：** 单赛道、单 seed 的 v4 正式仿真已跑通；严格相对 A/B 为 PASS。
随后发现 v4 的自适应 rollout 曲率与最终执行转角存在证据错配，现已修复并通过
60 秒无碰撞筛查，新的 120 秒双边正式 A/B 正在重跑。v4 数值保留为历史证据，最终
论文引用应以修复后的新批次为准；多 seed 统计验证仍待完成。

## 结论与当前路线决策

从本报告开始，用户指定的
`/home/jetson/Downloads/battle_fast2_node.py` 是 Mapless RH 路线的权威性能基线，
不再以此前低速 VDA-RHP 功能复现的圈速作为主要对照。该文件已经按字节冻结，正式
MCO 单圈实验使用同一车辆、地图、起点、seed、仿真步长、命令中继和离线评估器。

当前 `mapless_rh_highspeed_hybrid` 的正式结果满足本阶段最重要的相对目标：

- 首圈 `84.05999756 s`，比冻结 Battle 基线快 `2.36000061 s`，即 `2.73085%`；
- 碰撞和重置均为 `0 / 0`；
- 最小车体净空从 `0.0356325751 m` 提升到 `0.1162428367 m`，增加
  `0.0806102616 m`，即 `226.226%`（约为基线的 `3.262` 倍）；
- `120 s` 内进度从 `256.7999878 m` 提升到 `261.6098938 m`，增加
  `4.8099060 m`，即 `1.873%`；
- 最大绝对转角记录为 `0.418900013 rad`，与仿真车辆合同中的
  `0.4189 rad` 限幅一致；多出的约 `1.3e-8 rad` 是 Float32 序列化误差。

因此，这一版可以作为“已经超过强手写基线的可运行起点”。它仍然只是一个 seed 的
工程事实，不能写成统计显著的论文结论，也不能直接外推到真车。

> **修正说明：** 最终审计发现 v4 的自适应 rollout 曾允许上游候选
> `path_curvature` 覆盖 P/D 与 turn-rate 处理后的实际执行转角。v4 的实测圈速、碰撞
> 和车体净空仍然有效，但不能把其内部预测净空称为严格的“已执行命令轨迹认证”。
> 当前代码已统一使用合同限幅后的实际主转角进行 rollout 和方向净空计算；修正后的
> 60 秒筛查为 `0` 碰撞、`0` 复位、`0.1246940 m` 最小净空和
> `132.4982 m` 进度。完整单圈结果将在新批次中替换本节的主结论。

## 权威基线的冻结方式

原始文件：`/home/jetson/Downloads/battle_fast2_node.py`

```text
SHA256: 0e348d4218b8ccf924a65a6fb35a98addd6ce5918926520c3a566fe1cbe0b69c
size:   28040 bytes
method: battle_fast2_download_baseline
```

仓库中保存的是 Base64 冻结副本和来源说明：

- `src/slash_sim/vda_rhp_benchmark/vda_rhp_benchmark/frozen/battle_fast2_node.py.b64`
- `src/slash_sim/vda_rhp_benchmark/vda_rhp_benchmark/frozen/battle_fast2_node.provenance.yaml`

基线入口在启动前同时校验文件大小和 SHA256；校验不一致就拒绝运行。这保证后续调参
不能悄悄改变对照组。正式 manifest 还记录同一个摘要：

`src/slash_sim/vda_rhp_benchmark/config/cases/mco_battle_fast2_baseline_lap.yaml`

## 正式 A/B 证据

### 证据目录

冻结 Battle 基线：

```text
results/battle_baseline_formal_lap_v1/
  battle_fast2_mco_baseline_lap/
  battle_fast2_download_baseline/mco/seed_001/
```

混合候选 v4：

```text
results/mapless_rh_hybrid_formal_lap_v4/
  mapless_rh_highspeed_mco_lap/
  mapless_rh_highspeed_hybrid/mco/seed_001/
```

每个叶子目录均包含准备后的 manifest/params、原始 rosbag 绑定、`metrics.json` 和
`verdict.md`。首圈时间取自实验状态中 `lap_count` 第一次由 `0` 变为 `1` 的仿真
时间，不是进程墙钟时间或终端运行时长。

### 同条件结果

| 指标 | 冻结 Battle 基线 | Mapless RH hybrid v4 | 候选相对变化 |
| --- | ---: | ---: | ---: |
| first lap time | `86.41999817 s` | `84.05999756 s` | `-2.36000061 s` / `-2.73085%` |
| lap count | `1` | `1` | 相同 |
| collision / reset | `0 / 0` | `0 / 0` | 相同 |
| minimum footprint clearance | `0.0356325751 m` | `0.1162428367 m` | `+0.0806102616 m` / `+226.226%` |
| progress at `120 s` | `256.7999878 m` | `261.6098938 m` | `+4.8099060 m` / `+1.873%` |
| speed P50 | `1.9446898 m/s` | `2.1192924 m/s` | `+0.1746026 m/s` |
| speed P90 | `2.2450978 m/s` | `2.3811843 m/s` | `+0.1360866 m/s` |
| speed P99 | `2.6959383 m/s` | `2.7189382 m/s` | `+0.0229999 m/s` |
| maximum command speed | `2.6999996 m/s` | `2.9690256 m/s` | `+0.2690260 m/s` |
| maximum absolute steering | `0.3790614 rad` | `0.418900013 rad` | 候选达到合同边界 |
| command finite violations | `0` | `0` | 相同 |
| real-time factor | `1.000165` | `0.999823` | 均约为 `1.0` |

两条正式记录都以 `completed (duration_reached)` 正常结束。候选记录有 `5409` 条
控制命令、`6089` 条扫描/状态记录；基线有 `6092` 条控制命令和扫描/状态记录。

### 为什么两个 `verdict.md` 仍显示 FAIL

两个正式记录唯一失败项都是旧 VDA 功能基线遗留的绝对门限：

```text
minimum_clearance_m >= 0.43 m
```

冻结 Battle 的净空是 `0.0356325751 m`，混合候选是 `0.1162428367 m`，因此二者
都会触发这个绝对门限。这里的 `FAIL` 不能解释为“候选没有超过 Battle”，也不能
解释为碰撞或运行异常；二者碰撞/重置均为零，候选在同一评估器下的净空提高
`226.226%` 且首圈快 `2.73085%`。

后续报告必须同时保留两种结论，不得删除或放宽旧门限来制造 PASS：

1. **绝对安全合同结论：** 当前两者均未达到 `0.43 m`，仍需继续提高净空；
2. **相对 A/B 结论：** hybrid v4 在本次同条件单 seed 中同时更快、净空更大。

## 当前混合架构

```text
LaserScan
  -> BattleFast2 原有局部目标与转向逻辑（主候选）
  -> cap-only 自适应速度上限
       安全帧：保留 Battle 给出的速度
       风险帧：只向下限速，不凭空加速
  -> 主候选可行性检查
       可行：发布主候选
       不可行：进入混合恢复仲裁
          -> 满足前向净空与最低预测净空：低速保留主候选
          -> 备选常曲率弧满足独立净空下限，且比主候选至少改善规定裕度：切换备选弧
          -> 两者都不可行：停车
  -> 备选弧切换时限制转角变化率
  -> 最终速度/转角合同裁剪
  -> /drive_vda_shadow -> /drive_sim
```

关键点不是简单把 Battle 全局加速。`adaptive_passthrough_ceiling` 把安全层定义为
“上限”而不是第二个速度规划器，安全帧不会破坏原控制器已经验证过的速度形状。
当单一主弧被判不可行时，过去会反复输出零速，使车辆姿态和扫描都不变化，形成
“零速吸收态”。混合恢复把 Battle 主命令和独立常曲率可达弧同时作为候选：

- 主候选满足较低但明确的预测净空及前向净空时，以受限速度继续前进；
- 备选弧只有达到独立净空下限，并且相对主候选取得足够净空增益时才能取代主候选；
- 转角速率限制只用于真正的弧源切换，不在偶发风险帧中二次扭曲 Battle 已选转角；
- 没有任何可行候选时才停车。

正式 v4 使用 `15` 条转角采样弧和 `scan_stride=2`，把恢复搜索的计算量控制在仿真
实时预算内。全局地图、中心线、真值里程、圈数和碰撞状态只供仿真/评估使用，不是
控制器输入；正式控制权始终经过 `/drive_vda_shadow -> /drive_sim`，没有发布公共
`/drive`。

## 可以写进硕士论文的小创新与边界

建议论文工作题目为：

> 基于局部走廊置信度与制动可行裕度的多源轨迹仲裁及多弧恢复方法

当前 v4 已实现其中最小可运行核心：**强手写主策略 + 独立可达弧的可行性/净空增益
仲裁，以及对零速吸收态的显式消除**。下一阶段再加入局部走廊置信度、时间迟滞和
制动裕度分级，形成完整论文方法。换言之，v4 是创新点的工程起点，不应声称已经
完成“置信度时序模型”。

以下内容已有大量公开工作，不能单独当成创新：

- Follow-the-Gap、Pure Pursuit、Stanley 或其普通调参；
- 从当前 LiDAR 扫描提取局部边界/中心线；
- 最小曲率轨迹、前向/后向速度规划、MPCC/MPC；
- 常曲率 motion primitives 或普通多候选打分；
- 单独增加安全限速器、碰撞检查或转角限幅；
- 直接照搬公开代码，或仅把几个已有模块串联。

可辩护的贡献应限定为：在**无全局地图控制输入**的约束下，用统一的车体净空、
制动可行裕度和局部几何置信度，对强反应式主策略与多弧恢复候选进行保守仲裁；
通过主候选保活、备选净空增益门限、切换迟滞/转角连续性，消除安全过滤器造成的
零速死锁，并用严格同条件基线证明安全—速度折中改善。

论文写作必须区分：

- **已实现并有证据：** v4 的主/备候选仲裁、净空改善门限、受限恢复、cap-only
  速度层、正式单 seed A/B；
- **下一阶段待实现/验证：** 显式走廊置信度、时序迟滞、制动裕度分级、多 seed
  统计、第二赛道、真车；
- **不作声明：** 复现了 2025 论文原作者源码、达到论文完全相同参数/赛道/性能，
  或当前单 seed 已达到统计显著。

## 失败调参与得到的工程教训

下面的失败不是无效工作，而是确定最终结构的消融证据。

| 尝试 | 结果 | 保留下来的结论 |
| --- | --- | --- |
| 启用旧 local racing-line + adaptive | 局部线把车辆带近墙并提前停止 | 当前最终配置关闭 local racing-line；在局部走廊可靠性不足前不让它取得控制权 |
| 最初恢复弧只要求约 `0.016 m` 净空 | 选择贴墙弧并碰撞 | 备选弧必须有独立绝对下限，还必须相对主候选取得净空增益 |
| 直接把最高速度推到 `3.2 m/s` | 碰撞 | 速度上限不能代替转弯可行性和制动裕度 |
| 仅调整 `.25/.35/.40` 一组阈值 | 在同一弯道重复碰撞 | 单阈值调参不能解决候选源错误和零速死锁 |
| 保守 `0.43 m` 目标、fallback `1.2 m/s` | 手动约 `84.24 s`，正式约 `86.52 s` | 能提高保守性但不足以稳定超过强基线；必须保留安全帧的原策略速度 |
| fallback `1.4 m/s` | 手动约 `81.66 s` 且无碰撞 | 表明恢复速度有收益，但单次手动结果不能替代正式证据 |
| fallback `1.6 m/s` | 碰撞 | 恢复速度存在清晰上界，不能继续线性外推 |
| `43` 条弧、全 `1080` 束扫描 | 正式运行计算过慢，控制命令显著少于扫描 | 采用 `15` 条弧和 `scan_stride=2`，算法可行性必须包含实时计算可行性 |
| 普通安全调度器全面重写 Battle 速度 | 破坏原策略在安全帧的速度形状 | 改为 cap-only：安全时透传，只在必要时向下限速 |

最终手动候选曾达到约 `81.80 s`，但正式可引用结果只能是绑定 rosbag、metrics 和
verdict 的 v4：`84.05999756 s`。调参中更快的临时观察不得替代正式记录。

## 公开研究与代码边界

调研结论是：2025 目标论文可公开访问论文和项目视频，但截至本次检索没有找到作者
发布的完整对应源码或全部复现参数。因此本工程只能称为受论文启发的独立实现，不能
称为原仓库复现。

| 来源 | 可借鉴内容 | 许可证/使用边界 |
| --- | --- | --- |
| [Kusuma & Kim, Receding Horizon Smooth Trajectory Generation and Tracking for Autonomous Mapless Racing](https://doi.org/10.1007/s12555-025-0581-9)；[作者项目页](https://sites.google.com/view/recedinghorizonplanner) | 目标效果、receding-horizon 局部轨迹结构和实验表达 | 论文思想可引用；没有找到可直接复用的完整源码，必须标为独立功能实现 |
| [Evans 等人的 local-map 工作](https://arxiv.org/abs/2401.17732)；[BDEvan5/f1tenth_benchmarks](https://github.com/BDEvan5/f1tenth_benchmarks) | 从 LiDAR 建局部赛道、不同规划器的统一 benchmark | 主仓库 Apache-2.0；其 `trajectory_planning_helpers` 子模块另有 LGPL-3.0，复用时需分别审计 |
| [TUM trajectory_planning_helpers](https://github.com/TUMFTM/trajectory_planning_helpers) | 样条、曲率、最小曲率和速度剖面参考 | LGPL-3.0；当前路线优先 clean-room 重写数学接口，不直接复制源码 |
| [TUM GraphBasedLocalTrajectoryPlanner](https://github.com/TUMFTM/GraphBasedLocalTrajectoryPlanner) | 多动作/多轨迹候选、不可行候选剔除和行为选择思想 | LGPL-3.0；只借鉴架构概念，若链接或复制代码必须履行许可证义务 |
| [F1TENTH planning](https://github.com/f1tenth/f1tenth_planning) | Follow-the-Gap、Pure Pursuit、Stanley 等标准基线 | MIT；可作为算法基线，不作为本文创新 |
| [MCTR](https://arxiv.org/html/2508.12729)；[代码](https://github.com/ZJU-DDRX/MCTR) | 中点修正/三角化的局部几何思路 | 检索时仓库未见明确许可证；默认只读论文和算法思想，不复制/分发代码 |
| [DTR](https://arxiv.org/html/2505.24320) | 动态轨迹重规划、速度与局部风险联合考虑 | 论文思想对比；实现需自行完成并引用 |
| [RaceMOP](https://arxiv.org/abs/2403.07129)；[代码](https://github.com/raphajaner/raceMOP) | mapless 在线规划和 residual policy 对比 | GPL；不是最快毕业路线，当前不引入其代码或 RL 依赖 |
| [Local Stanley](https://arxiv.org/abs/2408.15152) | 局部路径跟踪基线和误差定义参考 | 论文引用；不把普通 Stanley 改进包装成本文核心创新 |

最快路线不会从零重做 RL、非线性 MPCC 或大型图规划器。公开项目主要用于确定合理
模块边界、比较指标和消融组；任何实际复制或链接第三方代码前，都要重新核对其精确
commit 的许可证和 NOTICE，而不是只依据本表。

## RViz 可视化

在 Jetson 桌面终端运行 hybrid：

```bash
cd /home/jetson/slash_ws/.worktrees/vda-rhp-foundation
scripts/run_mapless_rh_mco_rviz.sh hybrid
```

运行冻结 baseline：

```bash
cd /home/jetson/slash_ws/.worktrees/vda-rhp-foundation
scripts/run_mapless_rh_mco_rviz.sh baseline
```

脚本会显示 MCO 地图、车辆、LaserScan、中心线、实际轨迹和当前控制箭头。它使用独立
ROS domain（默认 hybrid `161`、baseline `160`），并在退出时清理所有子进程。
这是可视化运行，不会生成可用于论文的正式 benchmark 证据。

## 测试与正式复现实验

### 构建和针对性回归

```bash
cd /home/jetson/slash_ws/.worktrees/vda-rhp-foundation
source /opt/ros/foxy/setup.bash
colcon build --symlink-install --packages-select \
  roboracer_china_2025 vda_rhp_benchmark f1tenth_gym_ros_bridge
source install/setup.bash

PYTHONDONTWRITEBYTECODE=1 pytest -q \
  src/slash_navigation/roboracer_china_2025/test/test_battle_fast2_defaults.py \
  src/slash_navigation/roboracer_china_2025/test/test_adaptive_speed_scheduler.py \
  src/slash_navigation/roboracer_china_2025/test/test_hybrid_recovery.py \
  src/slash_navigation/roboracer_china_2025/test/test_mapless_rh_highspeed_node.py \
  src/slash_sim/vda_rhp_benchmark/test/test_battle_fast2_baseline.py \
  src/slash_sim/vda_rhp_benchmark/test/test_mapless_rh_highspeed_candidate.py \
  src/slash_sim/vda_rhp_benchmark/test/test_rviz_simulation_assets.py
```

### 重新跑冻结 Battle 正式单圈

输出目录必须不存在；不要覆盖上面已经接受的证据。

```bash
cd /home/jetson/slash_ws/.worktrees/vda-rhp-foundation
source /opt/ros/foxy/setup.bash
source install/setup.bash
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/src/slash_navigation/vda_rhp_core:$PWD/src/slash_navigation/vda_rhp_planner:$PWD/src/slash_navigation/roboracer_china_2025:$PWD/src/slash_sim/vda_rhp_benchmark:$PWD/src/slash_sim/f1tenth_gym_ros_bridge:/home/jetson/f1tenth_gym/gym:${PYTHONPATH:-}"

bash scripts/run_vda_rhp_benchmark.sh \
  --manifest "$PWD/src/slash_sim/vda_rhp_benchmark/config/cases/mco_battle_fast2_baseline_lap.yaml" \
  --results-root "$PWD/results/battle_baseline_formal_lap_repro" \
  --entrypoint vda_rhp_run_case \
  --run-id battle_fast2_mco_baseline_lap \
  --method battle_fast2_download_baseline \
  --track mco --seed 1 --domain 149 --vehicle-domain 10 \
  --ros-localhost-only 1
```

### 重新跑 hybrid 正式单圈

```bash
cd /home/jetson/slash_ws/.worktrees/vda-rhp-foundation
source /opt/ros/foxy/setup.bash
source install/setup.bash
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/src/slash_navigation/vda_rhp_core:$PWD/src/slash_navigation/vda_rhp_planner:$PWD/src/slash_navigation/roboracer_china_2025:$PWD/src/slash_sim/vda_rhp_benchmark:$PWD/src/slash_sim/f1tenth_gym_ros_bridge:/home/jetson/f1tenth_gym/gym:${PYTHONPATH:-}"

bash scripts/run_vda_rhp_benchmark.sh \
  --manifest "$PWD/src/slash_sim/vda_rhp_benchmark/config/cases/mco_mapless_rh_highspeed_lap.yaml" \
  --results-root "$PWD/results/mapless_rh_hybrid_formal_lap_repro" \
  --entrypoint vda_rhp_run_case \
  --run-id mapless_rh_highspeed_mco_lap \
  --method mapless_rh_highspeed_hybrid \
  --track mco --seed 1 --domain 151 --vehicle-domain 10 \
  --ros-localhost-only 1
```

正式对比只接受完整、非覆盖、输入绑定一致的结果目录。若代码、manifest、车辆合同、
地图摘要或依赖锁变化，应视为新实验批次，不与旧批次伪装成同一冻结 A/B。

## 最快的后续论文路线

### P0：立即冻结本阶段结果

1. 固定当前代码 revision、车辆合同、MCO 地图摘要和两个 manifest；
2. 保存严格相对 A/B 报告：圈速、碰撞/重置、净空、进度、命令有限性和 RTF；
3. 把 `0.43 m` 绝对门限与“相对优于 Battle”的结论并列，不为了 PASS 改门限；
4. 将 hybrid v4 作为后续所有改动的消融起点。

### P1：补齐最小论文方法，不大改控制器

1. 从当前扫描构造短时局部走廊质量/置信度，禁止使用全局地图真值；
2. 把候选评价统一成车体净空、前向自由距离、制动停止距离和转角连续性；
3. 为主候选、备选弧和停车加入进入/退出迟滞，明确证明不再出现零速吸收态；
4. 保留 Battle 为强主策略，不从零替换成复杂优化器；
5. 只做能直接支持论文主张的参数，不引入 RL、完整 MPCC 或动态障碍大系统。

### P2：冻结后做多 seed 统计

先在 MCO 上至少运行 `6` 个 seed 的 baseline/hybrid 配对实验，且批次内禁止调参。
推荐最终使用 `10` 个或以上 seed。报告：

- 首圈时间的均值、中位数、标准差、95% 置信区间和配对差；
- 碰撞率、重置率、完成率；
- 最小净空及其低分位数，而不只报告均值；
- `120 s` 进度、速度 P50/P90/P99、转角峰值、RTF 和控制命令缺失率；
- 恢复触发率、主 fallback/备选弧占比、连续停车最长时长；
- Battle、仅 cap-only、仅多弧恢复、完整方法四组消融。

预先登记成功标准，建议至少包括：碰撞/重置不劣于 Battle、首圈时间均值显著不慢，
且净空分布有实质改善。不要以某一个最好的 seed 代表整体。

### P3：第二赛道与毕业闭环

在 MCO 冻结后再选择一个来源明确的第二赛道，原样复用参数，重复同样的 paired
multi-seed 实验。若 MCO 和第二赛道方向一致，就已经形成一个规模合适的硕士闭环：

1. 强公开/用户基线；
2. 一个明确且有限的仲裁与恢复创新；
3. 同条件正式仿真、消融、多 seed 和跨赛道验证；
4. 最后再做保守低速真车可行性展示。

如果多 seed 结果不显著，应如实报告，并开启一个新的、明确标记的调参批次；不得把
当前单 seed 的 `2.73085%` 写成已证明的总体性能提升。

## 2026-07-28 v5 直道振荡修复：选择性最新扫描

### 问题与根因

冻结 v5 在 MCO 完整单圈中的主控制回调约为 `45.26 Hz`，而激光扫描为 `50 Hz`，
主订阅仍使用 `KeepLast(10)`。逐帧对齐正式 rosbag 后，控制命令所绑定扫描的年龄
P50/P95 为 `212.82/222.35 ms`，命令产生时通常已有约 `10` 帧更新扫描到达。该排队
延迟使 v5 在直道上持续对过去的横向误差作反应，形成图中可见的蛇形往复，而不是单纯
的绘图噪声。

两类看似直接的方案已由闭环反例否定：

- 将整个 v5 主订阅改成 `KeepLast(1)` 能明显变平滑，但改变了紧弯入弯相位，正式
  60 秒最小净空仅约 `0.0201 m`；
- 对排队 v5 的转角输出做低通，离线命令更平滑，但闭环横向摆动反而加重，且正式
  60 秒最小净空降至 `0.09094 m`，低于冻结 v5 的相对安全线。

因此不能把全局 QoS 改动或事后信号滤波包装成安全修复。

### 最终实现

新增独立仿真候选 `mapless_rh_highspeed_hybrid_fresh`，不修改冻结 v5
`battle_fast2_node.py`，也不重调其速度、转角或恢复参数。主控制订阅继续保持
`KeepLast(10)`；仅复用原 shield 通道接收 `BestEffort + KeepLast(1)` 最新扫描。
只有同时满足下列条件时，下一个 v5 更新才消费最新扫描：

1. 前一 v5 状态已同时判定 `GO_STARIGHT` 和 `last_in_straight`；
2. 不处于 `Follow`、`chaoche` 或动态障碍状态；
3. 前一 v5 转角绝对值不超过 `0.06 rad`；
4. 最新扫描接收年龄不超过 `50 ms`，并严格新于主回调排队扫描；
5. 当前扫描前方 `±10°` 最小自由距离不小于 `4.2 m`；
6. `±90°` 内最长 `>=2.5 m` 开口宽度至少 `42°`，开口中心偏角不超过 `6°`；
7. 上述当前证据连续出现在 `3` 个不同扫描时间戳中。

任一条件失败都会在同帧撤销最新扫描选择，回到原 v5 路径。最新扫描在交给旧代码前
深拷贝，避免旧实现原地修改共享 `ranges`。输出 header 保留较老的主回调时间戳：
前一排队 v5 状态也是这次选择的因果输入，因此该时间戳是保守的最老证据时间，不会
虚报新鲜度，也避免时间戳倒退。

这里的“开阔直道证据”是有界启用条件，不是对道路曲率的数学安全证书。单帧局部激光
不能在所有位置严格区分平行弯墙和直墙；安全结论仅限于下面两次同配置 MCO 仿真，
不能外推为任意赛道或实车的零风险证明。

候选源码 SHA256：
`598816d2991256835f2f2d8ed176533c29ed9c8be0437be2ecbb8964442062b6`。

### 正式闭环结果

固定比较基准是冻结 v5 正式首圈 `84.04000092 s`、碰撞/复位 `0/0`、最小净空
`0.09421851345 m`。先完成一轮正式 60 秒测试，再用两个全新结果目录重复完整单圈：

| 方法/批次 | 首圈时间 (s) | 相对 v5 | 最小净空 (m) | 碰撞/复位 | 非有限命令 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 冻结 v5 | 84.040001 | — | 0.094219 | 0/0 | 0 |
| selective-latest lap 01 | 83.099998 | -0.940002 s (-1.1185%) | 0.096409 | 0/0 | 0 |
| selective-latest lap 02 | 83.040001 | -1.000000 s (-1.1899%) | 0.105377 | 0/0 | 0 |

60 秒正式测试目录
`results/mco_v5_fresh_visual_60s_20260728_12` 的碰撞/复位/非有限命令为 `0/0/0`，
最小净空 `0.11460081 m`，选择最新扫描 `430` 次。两个完整单圈分别选择 `965` 和
`873` 次；均完成至少一圈，且同时满足“快于 v5、净空不低于 v5、碰撞/复位为零”
的项目相对验收门。

第二次完整单圈与同一冻结 v5 rosbag 用同一分析脚本重算，四段固定直道的去趋势横向
指标如下：

| 指标 | 冻结 v5 | selective-latest lap 02 | 变化 |
| --- | ---: | ---: | ---: |
| 横向 RMS (m) | 0.033820 | 0.018361 | 降低 45.7% |
| 横向绝对误差 P95 (m) | 0.057904 | 0.039209 | 降低 32.3% |
| 最坏直道峰峰值 (m) | 0.152993 | 0.115283 | 降低 24.6% |
| 轨迹曲率能量，0.25–2 cycle/m | 0.047482 | 0.046812 | 降低 1.4% |
| 转角能量，0.5–10 Hz | 0.003099 | 0.002929 | 降低 5.5% |
| 转角总变差率 (rad/s) | 0.250568 | 0.251698 | 增加 0.45% |

这支持“直道可见蛇形明显减小”，但不能声称所有频域指标均减半。分析器还包含一个
故意严苛的研究目标——六项振荡指标必须全部不超过 v5 的 `50%`——当前结果未通过
该复合目标；它不否定上述逐项改善，也不应被改写或删除。类似地，仓库通用 verdict
仍使用 `0.43 m` 绝对净空门，因而显示 FAIL；本批次接受的是预先冻结的 v5 相对门
`0.09421851345 m`，两者必须在论文中分开报告。

证据目录：

- `results/mco_v5_fresh_visual_lap_20260728_01`
- `results/mco_v5_fresh_visual_lap_20260728_01_analysis_01`
- `results/mco_v5_fresh_visual_lap_20260728_02`
- `results/mco_v5_fresh_visual_lap_20260728_02_analysis_01`
- `results/mco_v5_selective_latest_paper_20260728_01`（PNG、矢量 PDF 和 JSON
  provenance）

该修复目前是仿真验证候选，不等同于已经验证过的实车 v5。实车部署前应保持冻结 v5
作为可回退控制器，先做架空和低速验证，再逐级开放选择性最新扫描。

## 2026-07-28 MCO 复合弯性能消融：LS-MR-RSO / curve_fast_div2

### 身份、目标和禁止混称

本节是在冻结 v5 之外新增的性能消融，不修改冻结
`battle_fast2_node.py`，也不改变前述选择性最新扫描候选的结论。为了准确描述实际代码，
本文将其命名为：

> **LS-MR-RSO：Latest-Scan Multi-Rate Recovery-Speed Override**
>
> 最新扫描、多速率、恢复速度覆盖消融

源码和结果目录中仍出现 `mapless_rh_continuous_v8`，只是因为复用了已有 benchmark
的话题、manifest 和可执行程序注册；这个兼容 ID 不能当作算法身份。该版本既不是
ET-SCA-RC，也不是证书背书的“连续安全 v8”，论文图表必须标为
`curve_fast_div2 performance ablation` 或 `LS-MR-RSO`。

本轮单一性能目标是解决 MCO `62–86 m` 复合弯中 v5 明显慢于 Battle、路径摆动和
三段 `1.2 m/s` 硬平台的问题。冻结对比证据显示：

| 方法 | 62–86 m 用时 (s) | 物理路径约 (m) | 段内实速最低/均值 (m/s) |
| --- | ---: | ---: | ---: |
| Battle Fast2 | 10.361 | 19.73 | 1.81 / 1.90 |
| 冻结 v5 图表包 | 11.857 | 20.48 | 1.20 / 1.73 |
| fixed-1.4 probe | 约 11.37 | 约 20.6 | 1.40 / 约 1.81 |

固定 `1.4 m/s` 只能回收约 `0.5 s`，不能超过 Battle；全局最新扫描单独使用时虽能把
路径缩短到接近 Battle，却会在原恢复调度中形成更多 `1.2 m/s` 平台。结论是：旧扫描、
较长走线和恢复硬降速必须同时处理，单改任意一项都不够。

### 最终实现

`curve_fast_div2` 保留 v5 的几何目标选择与基础转向公式，但改变其运行时序和恢复速度：

1. 主 `LaserScan` 订阅改为 `BestEffort + KeepLast(1)`，去掉实测约 `0.21 s` 的
   depth-10 排队；
2. 每个最新扫描仍产生基础转向命令；
3. 整个继承的自适应速度/恢复决策每两个控制回调执行一次，间隔帧零阶保持上一有限
   速度；这不应被缩写成“只跳过一小段计算”，因为间隔帧也不会重新运行父类的候选
   有效性、恢复转向和调试状态更新；
4. 当父类已进入有效的 `primary_fallback` 或 `recovery_arc` 恢复簇时，显式把
   `1.2 m/s` 平台覆盖成 `1.90 m/s`；
5. 父候选重新有效后，立即使用父速度，不让旧 committer 的 `1.2 m/s` 状态继续钳制；
6. `continuity_enabled=False`，没有另加转角低通、中心线跟踪器或新轨迹优化器。

因此，本轮平滑改善主要来自删除旧扫描相位滞后，而不是靠事后滤波把曲线画平。
分频 2 也确实在包内生效：`adaptive debug / drive` 消息数约为 `0.5`。

关键注册参数：

| 参数 | 值 |
| --- | ---: |
| 主扫描 QoS | BestEffort KeepLast(1) |
| `curve_fast_speed_schedule_divider` | 2 |
| `curve_fast_recovery_speed_mps` | 1.90 m/s |
| 内部候选车长/宽 | 0.55 / 0.293 m |
| benchmark method 兼容 ID | `mapless_rh_continuous_v8` |
| 正式论文身份 | `LS-MR-RSO / curve_fast_div2 performance ablation` |

### 闭环结果

下面的 Battle 与冻结 v5 数字来自同一批 MCO seed 1 可视化完整单圈包；项目早先冻结的
正式 v5 首圈仍是 `84.04000092 s`，两种 v5 数字用途不同，不能互换。lap 02、04 和
05 都是新目录，不覆盖任何旧证据：

| 方法/批次 | 首圈 (s) | 62–86 m (s) | 最小净空 (m) | C/R/非有限 |
| --- | ---: | ---: | ---: | ---: |
| Battle Fast2 | 85.560 | 10.361 | 0.03210 | 0/0/0 |
| 冻结 v5 图表包 | 83.260 | 11.857 | 0.07771 | 0/0/0 |
| curve_fast_div2 lap 02 | 81.260 | 约 10.15 | 0.05069 | 0/0/0 |
| curve_fast_div2 lap 04 | 79.740 | 10.119 | 0.04577 | 0/0/0 |
| curve_fast_div2 lap 05 | **79.580** | **10.114** | 0.04899 | **0/0/0** |

lap 05 的 `62–86 m` 路径为 `19.8216 m`，实际速度
min/mean/P10 为 `1.6280/1.9586/1.7625 m/s`。相对 Battle，该段快
`0.2472 s`（`2.386%`）；相对冻结 v5 图表包快 `1.7432 s`（`14.701%`）。
lap 04 与 lap 05 的该段仅差约 `0.0054 s`，支持目标段收益可重复，而不是只挑一次
偶然最快样本。

lap 05 相对完整单圈指标如下：

| 指标 | Battle | 冻结 v5 图表包 | curve_fast lap 05 |
| --- | ---: | ---: | ---: |
| 轨迹曲率能量 | 0.012046 | 0.046128 | 0.014452 |
| 转角 0.5–10 Hz 能量 | 0.000521 | 0.002894 | 0.000616 |
| 转角总变差率 (rad/s) | 0.218337 | 0.246973 | 0.232004 |
| 直道横向 RMS (m) | 0.004066 | 0.040074 | 0.004574 |
| 直道绝对误差 P95 (m) | 0.008648 | 0.071906 | 0.008027 |
| 最坏直道峰峰值 (m) | 0.027134 | 0.158063 | 0.028046 |
| 控制频率 (Hz) | 49.98 | 43.63 | 48.63 |
| 命令年龄 P50/P95 (ms) | 15.19/25.17 | 213.77/223.58 | 21.70/26.87 |

所以可支持的准确结论是：

- 目标复合弯已经比 Battle 快约 `2.4%`；
- 全圈比 Battle 快 `5.98 s`（约 `6.99%`），比冻结 v5 图表包快 `3.68 s`
  （约 `4.42%`）；
- 轨迹曲率能量相对 v5 降低约 `68.7%`，直道 RMS 降低约 `88.6%`；
- 仍不能声称“所有平滑指标都优于 Battle”：lap 05 的曲率能量、转角能量和 TV
  分别比 Battle 高约 `20.0%`、`18.2%` 和 `6.3%`，只有直道 P95 已低约 `7.2%`。

lap 04 的曲率能量为 `0.012874`，只比 Battle 高约 `6.9%`，且转角 TV 比 Battle
低约 `4.1%`；它证明该结构可以非常接近 Battle 的视觉丝滑度。但不同闭环运行仍有
小幅离散，不能只报告最好的一圈。

### 证据完整性和负面证据

lap 05 完成整个 `120 s` 仿真，bag 有 `33916` 条消息，七个必需话题齐全，
SQLite `integrity_check` 与 `quick_check` 均为 `ok`，cleanup 完成。源码旁证记录为：

- `continuous_safety.py`：
  `6e730a9641856c71f3db1c14a6ff7f28c1853b1b0d12bf07d5404f78c5b3b914`
- `mapless_rh_continuous_node.py`：
  `6781ab6787bf3b0b7d808272d2f79eb467034f58e3dc7eedef98a22023c47355`
- lap 05 bag：
  `86114acf4618734b7fed07a0b564aa7a41d02e3da1842d8f9a1ac7888f45671b`
- 下载权威 Battle：
  `0e348d4218b8ccf924a65a6fb35a98addd6ce5918926520c3a566fe1cbe0b69c`

manifest 没有原生嵌入两个控制源码哈希，所以这里应表述为“构建软链接、加载路径、
mtime 和当前 SHA 一致，运行身份 operationally consistent”，而不是声称已有
加密级源码绑定。补充 sidecar 位于
`results/mco_v8_curve_fast_lap_20260728_05_identity_01/controller_identity.json`。

必须保留的负面证据：

1. `1.90 m/s` 覆盖没有由 `certify_tail` 认证；证书路径仍只按 `1.4 m/s` 计算；
2. 分频保持帧跳过整个父类自适应调度，负证据可能多保持一个约 `20 ms` 周期；
3. 结果最小净空低于冻结 v5，仓库固定 `0.43 m` 绝对净空门因此仍显示 FAIL；
4. 仿真/evaluator 几何仍为 `0.50 × 0.29 m`，内部候选使用用户提供的
   `0.55 × 0.293 m`，本轮不能宣称已按真实车长完成碰撞验证；
5. 当前结果仅是 MCO seed 1 的性能消融，不是统计显著性结论，也不能直接外推为实车
   控制器。

### 回归、结果与论文图

最终针对性回归：

```text
89 passed
```

ROS 2 构建 `roboracer_china_2025` 与 `vda_rhp_benchmark` 成功，
`git diff --check` 通过。主要证据目录：

- `results/mco_v8_curve_fast_lap_20260728_02`
- `results/mco_v8_curve_fast_lap_20260728_04`
- `results/mco_v8_curve_fast_lap_20260728_05`
- `results/mco_v8_curve_fast_lap_20260728_05_analysis_vs_battle_01`
- `results/mco_v8_curve_fast_lap_20260728_05_analysis_vs_v5_01`
- `results/mco_battle_curve_fast_paper_20260728_03`

图表脚本已支持 `--candidate-label`，避免再把性能候选误标成冻结 v5。论文级 PNG/PDF
同时给出全圈实车位姿轨迹着色图和按赛道进度对齐的实际速度曲线；中心线只用于离线
进度/圈评估，不是控制器输入。

## 2026-07-29 v9 局部时间收益路线：选择性 APEX 提前交接

### 方法身份和与 v8 的关系

本节候选的运行时 ID 为 `mapless_rh_local_time_gain_v9`。它保留上一节
LS-MR-RSO / `curve_fast_div2` 的最新扫描、两控制帧一次自适应调度和
`1.90 m/s` 恢复速度覆盖，不修改冻结 v5 或下载权威 Battle。新增部分不是全局地图
raceline，也没有使用中心线、MPCC 或 RL；它只在当前激光扫描上评价一组有界转角
residual，并用 ENTRY/APEX/EXIT 路线承诺状态机保持候选连续。

最终相对上一版 v9 的关键改动是“选择性 APEX 提前交接”：

1. 在继承转角绝对值低于 `0.10 rad` 且仍上升时，记录 APEX onset 的当前扫描身份；
2. 第一次跨过 `0.10 rad` 必须同时满足窗口斜率不低于 `0.10 rad/s`、
   arm-to-cross secant 不低于 `0.12 rad/s`、跳变不超过 `0.006 rad`，且粗开口
   side/centre/width 身份连续；
3. 预览候选使用固定 `0.012 rad` residual；首张 rollout 证书可在完整 ENTRY hold
   前一帧计算，但绝不在 `minimum_entry_frames=6` 之前授权；
4. 授权仍需要两个不同的最新扫描证据，每张证书的当前转角斜率不低于
   `0.08 rad/s`，计算时间不超过 `5 ms`，扫描 handoff 年龄不超过 `50 ms`；
5. 首证书的基础候选预测净空必须不高于 `0.32 m`。`0.32–0.34 m` 的
   continuation-only 区间只能完成已经绑定的严格首证书，不能在帧间断、候选变化或
   转角超 slew 后重新播种；
6. rollout False、重复/回滚证据、候选或转角不匹配都会清除信用并抬高负证据 floor；
   同一负扫描即使后来换候选也不能变成正证书。

这里的“提前一帧”只提前取得第一张安全/收益证书，不提前改变车辆命令。最终触发仍
要求 onset 已真实跨阈值、完整 ENTRY hold 已满足、第二张当前扫描证书已经返回。
因此它解决的是控制相位与 rollout 交接延迟，而不是通过降低净空门或复用旧扫描抢
时间。

状态话题升级为 schema `16`、`125` 个字段，在原 schema 尾部追加基础/所选/所需
预测净空和 continuation-confined 标志。独立只读 auditor 会复核 onset、两证书、
候选身份、转角连续性、计算时限、handoff 年龄和负证据隔离；缺少实际授权时结论为
INCONCLUSIVE，不能伪报 PASS。

最终控制源码 SHA256 为
`28ede3c4665ad6d6122b3755c3f3b6e1f1c3409f1558bf77c8b8fa2437edc6d2`。
60 秒和单圈 manifest SHA256 分别为
`70e70a2c14e4db6dcadd76876a6de248e730e3599ad26051886b24c14cfb83d5` 和
`f51e6c7ae1e84b4ee5f7f37fee35f4aa5601680c03e1abfffd4827d037d9ed3f`。

### 正式 60 秒闭环

最终 60 秒目录为
`results/mco_v9_local_time_gain_60s_20260729_34`。运行完成
`138.8083 m`，碰撞/复位/非有限命令为 `0/0/0`，最小净空 `0.048473 m`，
控制频率 `48.29 Hz`。唯一 APEX 提前授权约发生在 `75.764 m`；auditor 结论为
PASS、零违规，最大候选计算时间 `2.945 ms`，最大命令 handoff 年龄
`16.508 ms`，最大 preview handoff 年龄 `15.170 ms`。

同批无授权对照 `_60s_28` 的最终进度为 `138.6255 m`，`62–86 m` 用时
`10.152 s`；本次为 `10.069 s`，局部快约 `0.083 s`。这只是同 seed 的成对因果
旁证，不是统计显著性结论。

### 两次完整单圈

| 批次 | 首圈 (s) | 最小净空 (m) | C/R/非有限 | 控制频率 (Hz) | 首圈内 APEX 提前授权 |
| --- | ---: | ---: | ---: | ---: | --- |
| 旧 v9 最好 lap 08 | 79.560 | 0.047925 | 0/0/0 | 48.47 | 无 |
| selective APEX lap 14 | **79.380** | 0.048528 | 0/0/0 | 48.52 | 约 70.40 m |
| selective APEX lap 15 | **79.540** | 0.052323 | 0/0/0 | 48.56 | 无；自然趋势已先进入 APEX |

两次新圈平均 `79.460 s`，范围 `0.160 s`；均快于旧 v9 最好值。最好圈相对旧 v9
快 `0.180 s`，相对 v8 `curve_fast` 最好 `79.580 s` 快 `0.200 s`，相对冻结
v5 正式 `84.04000092 s` 快 `4.660 s`（`5.545%`），相对下载 Battle 的
`85.560 s` 快 `6.180 s`（`7.223%`）。

lap 14 的唯一授权具有完整两证书谱系：onset source/cross/authorization frame 为
`1562/1564/1566`，arm-to-cross secant 为 `0.1342 rad/s`，授权帧当前斜率为
`0.1607 rad/s`，最大计算时间 `2.866 ms`，handoff 年龄 `16.407 ms`。
lap 15 首圈在 ENTRY 第四帧已经自然跨阈值，趋势检测先于预览证书窗口进入 APEX；
算法正确旁路，没有为了提高“授权率”而强行干预。它在第二圈约 `249.53 m` 才出现
一次合法授权。两个 bag 的 auditor 均为 PASS、零违规。

### “更快路线”的准确解释

按首圈 ground-truth、同一进度区间重算，Battle 在 `62–86 m` 的物理路径为
`19.7165 m`、用时 `10.3596 s`、平均实速 `1.9033 m/s`；v9 lap 14 的路径为
`19.7712 m`、用时 `10.1206 s`、平均实速 `1.9541 m/s`。v9 在该段快
`0.2390 s`（约 `2.31%`），但路径反而长约 `0.055 m`。`68–76 m` APEX 区间的
实际轨迹相对 Battle 按进度对齐后平均偏移约 `0.026 m`、最大约 `0.044 m`。

因此不能把结果写成“找到了更短的全局最短线”。可支持的结论是：

> v9 用候选级当前扫描 rollout 和相位承诺，选择了一条与 Battle 局部不同、长度近似
> 但允许更高平均速度的高吞吐路线；收益来自更早且连续地释放 ENTRY residual，而不是
> 单纯提高全局速度上限。

### 负面边界与证据目录

仓库固定 `0.43 m` 绝对净空门未修改，两次单圈和 60 秒 verdict 因该门仍显示
FAIL。新圈的最小净空与 v8/旧 v9 同量级，但低于冻结 v5 的 `0.094219 m`；本节只能
作为 MCO seed 1 的性能与方法消融，不能声明安全性优于 v5，也不能直接部署为实车
控制器。两圈相对旧 v9 的收益仅有 `0.02–0.18 s`，还需要 multi-seed 和第二赛道
验证才能写成总体性能结论。

最终针对性回归为 `453 passed`，三个 ROS 包构建成功，安装态 node/manifest 与源码
逐字一致，`git diff --check` 通过。正式证据：

- `results/mco_v9_local_time_gain_60s_20260729_34`
- `results/mco_v9_local_time_gain_lap_20260729_14`
- `results/mco_v9_local_time_gain_lap_20260729_15`
- `results/mco_v9_selective_apex_paper_20260729_03`（Battle、旧 v9 lap 08 与
  selective-onset v9 lap 14 的全圈速度着色图、`62–86 m` 走线/路径分离/实速图、
  矢量 PDF 和 SHA256 provenance）

每个目录均保留原始 rosbag、metrics、manifest、params、process graph、verdict 和
schema-16 APEX auditor JSON；没有覆盖旧结果。

## 2026-08-09 v10：SN-LPTG 扫描原生局部通过时间梯度

### 方法身份与冻结边界

本节新增候选的运行时 ID 为 `mapless_rh_sn_lptg_v10`，核心创新命名为：

> **SN-LPTG：Scan-Native Local Passage-Time Gradient**
>
> 扫描原生局部通过时间梯度

它是冻结 v9 旁路上的加性性能选择器，不修改 v9 主控制源码，也不修改下载权威
Battle。最终复核身份为：

- 冻结 v9 `mapless_rh_local_time_gain_node.py`：
  `28ede3c4665ad6d6122b3755c3f3b6e1f1c3409f1558bf77c8b8fa2437edc6d2`；
- 下载权威 `battle_fast2_node.py`：
  `0e348d4218b8ccf924a65a6fb35a98addd6ce5918926520c3a566fe1cbe0b69c`。

本轮只运行 localhost 隔离域内的 MCO 仿真并发布 `/drive_sim`，没有启动 Livox、
VESC 或其他实车节点。

### 核心数学对象

SN-LPTG 不再预先规定 ENTRY/APEX/EXIT 阶段的残差符号，而是在父策略当前转角
`delta_B` 两侧，对同一张最新扫描评价两个反事实转角。首先沿父策略给出的目标方向
`e_k` 建立所有候选共享的扫描原生进度门：

```text
H_req = clip(max(v_ref, v_min) * (T_h + tau_scan), H_min, H_max)
H_k   = min(H_req, H_visible)
Gamma_k = {p | e_k^T p = H_k}
```

当前实现使用 `T_h=0.90 s`、`H_min=0.80 m`、`H_max=2.50 m`，并用目标方向附近
扫描束的保守可见分位数限制 `H_visible`。该门不是中心线、全局赛车线或历史地图，
只是同一当前扫描内的候选共同终端事件。

每个候选在 Ackermann 常曲率 rollout 上使用同一 footprint、扫描束角宽不确定性和
`0.10 s` 已执行控制前缀。沿弧长的速度上界统一为：

```text
v_cap(s, delta) = min(v_hw, v_lat, v_brk, v_reach)
T_k(delta)      = integral[0,s_Gamma(delta)] ds / v_cap(s, delta)
```

其中 `v_lat` 来自横向加速度约束，`v_brk` 完整计入扫描年龄与计算预算，`v_reach`
来自前向加速、反向制动的可达速度包络。footprint 碰撞、净空不足、速度不可达或不能
正向穿越公共进度门的候选，其通过时间视为无效。

只在父转角邻域计算对称差分：

```text
delta_minus = delta_B - h
delta_plus  = delta_B + h
g_hat       = (T(delta_plus) - T(delta_minus)) / (2 h)
r           = clip(-alpha * g_hat, -r_max, r_max)
delta_C     = delta_B + r
```

最终参数为 `h=0.0175 rad`、`alpha=0.015 rad^2/s`、`|r|<=0.035 rad`。梯度只负责
提出候选；候选必须再做一次完整精确 rollout，并满足父策略相对鲁棒时间下降：

```text
T_hat(delta_C) + epsilon_C + Delta_T
    <= T_hat(delta_B) - epsilon_B
```

当前 `epsilon_B=epsilon_C=0`、`Delta_T=0.002 s`。因此它已经是可逐帧审计的
预测时间下降门，但误差界尚未由同状态反事实实验校准，不能把预测下降直接写成真实
时间下降定理。

### 终端回归、时序确认和跨帧残差暴露

通过时间更短并不保证候选在有限预测域末端容易回到父策略。实现因此比较候选与父弧
在同一公共进度门处的横向位移、航向差、目标航向退化和解析回归时间。若原始残差不
满足终端集合，只按解析边界缩放残差，随后最多进行两次完整精确 rollout；插值值自身
从不取得授权。schema 14 的最终横向边界为 `0.045 m`，其余边界为航向差
`0.06 rad`、航向退化 `0.02 rad`、解析回归时间 `0.65 s`。

候选随后还必须经过以下执行链：

1. 两张不同且方向一致的最新扫描确认；
2. `Follow/chaoche/dynamic_obs` 父策略负上下文不存在；父层实际评价的帧上，当前
   候选仍有效且没有进入恢复；
3. 精确候选计算不超过 `15 ms`，最终 handoff 扫描年龄不超过 `50 ms`；
4. 父层和预测 shield 后的最终转角仍与候选完全一致；预测 shield 始终保留最终
   降速与转角覆盖权；
5. 最后通过跨帧残差偏航暴露门，才允许发布残差。

新增的泄漏偏航暴露状态只累计 SN-LPTG 相对同帧父转角产生的差分偏航：

```text
E_pre   = exp(-dt / tau_E) * E_previous
Delta_w = v_E / L * (tan(delta_C) - tan(delta_B))
E_trial = E_pre + Delta_w * dt
```

其中 `tau_E=0.65 s`、`|E|<=0.035 rad`、迟滞释放阈值 `0.021 rad`、有效
`dt<=0.10 s`。`v_E` 取父输入速度、父层后速度和最终 shield 速度的有限非负最大值，
避免用降速结果低估残差剂量。超限会锁存该方向；同号残差在释放前继续被拒绝，反号
残差可以消减暴露。被拒绝或未实际执行的残差不提交新剂量；重复、倒退、过大时间步
和非有限状态均 fail closed，且不能借异常时间清空历史。

任何一层拒绝时，同一个控制帧恢复到冻结父策略的原始转角，但保留父层或预测 shield
已经产生的降速。状态话题升级为 schema `14`、`74` 个有限字段，逐帧记录公共门、
四类通过时间、梯度、预测收益、精确 rollout、终端误差、两扫描确认、父层交接以及
暴露状态机的完整递推量。

### 证据驱动的边界收紧

首次 schema 13 完整圈
`results/mco_sn_lptg_v10_formal_lap_20260809_04` 跑出 `79.740 s`，但最小净空只有
`0.041998 m`，低于冻结 v9 的 `0.052607 m`，因此明确判为失败并保留原目录。逐帧
复核表明最低净空发生在第二圈未完成段，距最后一次 SN 残差约 `0.804 s`；当帧已经
回退到父控制，单纯加当前位置或当前暴露硬门不能可靠区分成功/失败闭环。固定同号累计
门又会删除大量正常授权，所以没有采用这种事后拟合规则。

最终只做了一个可解释的最小修复：保留跨帧泄漏偏航暴露创新，同时把已有解析终端
横向包络从 `0.050 m` 收紧到 `0.045 m`。它使越界残差先按连续比例缩小、再接受完整
精确 rollout 检验，而不是制造 `1.2/1.3/1.4 m/s` 硬脉冲或降低净空门。为保持历史
证据可审计，schema 13 仍按 `0.050 m` 解释，新参数单独使用 schema 14。

### 正式 60 秒与两次完整单圈

schema 14 的 60 秒烟测目录为
`results/mco_sn_lptg_v10_formal_60s_20260809_13`：进度 `137.7363 m`，最小净空
`0.055667 m`，碰撞/复位/非有限命令 `0/0/0`；2188 帧 schema14 审计 PASS、零违规。

正式比较基准采用 2026-07-31 同一 MCO、seed 1、120 秒的冻结 v9 独立结果，而不是
历史挑选出的 `79.380 s` 最快圈：

| 方法/批次 | 首圈 (s) | 最小净空 (m) | C/R/非有限 | 相对 v9 圈速 | 相对 v9 净空 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 冻结 v9 配对基准 | 80.240 | 0.052607 | 0/0/0 | - | - |
| SN-LPTG schema14 lap 05 | **79.800** | **0.053758** | **0/0/0** | 快 0.440 s / 0.548% | +0.001151 m |
| SN-LPTG schema14 lap 06 | **79.700** | **0.053073** | **0/0/0** | 快 0.540 s / 0.673% | +0.000466 m |

两次新圈平均 `79.750 s`，均值相对 v9 快 `0.490 s`（`0.611%`）；两次最小净空
均严格不低于 v9，且都完成至少一圈。没有修改仓库固定 `0.43 m` 绝对净空门，因此
benchmark 的 `verdict.md` 仍诚实显示 FAIL；这里的通过只表示满足预先声明的相对 v9
性能/净空门，不能改写为满足绝对安全门。

| 审计指标 | lap 05 | lap 06 |
| --- | ---: | ---: |
| schema14 状态帧 | 5117 | 5224 |
| 控制状态频率 (Hz) | 41.98 | 42.93 |
| 授权且实际执行 | 1090 / 21.30% | 1139 / 21.80% |
| 回退率 | 78.66% | 78.18% |
| 撤销帧 | 29 | 23 |
| 暴露门拒绝帧 | 13 | 5 |
| 全帧计算 P50/P95/P99 (ms) | 2.510 / 5.926 / 10.048 | 2.423 / 5.327 / 7.731 |
| 全帧计算最大值 (ms) | 37.732 | 22.207 |
| 实际授权帧计算最大值 (ms) | 14.201 | 14.231 |
| 实际授权帧 handoff 最大值 (ms) | 47.986 | 43.001 |

全帧最大 handoff 年龄分别为 `75.207 ms` 和 `70.541 ms`；lap 05/06 分别有
`11/7` 帧计算超过 `15 ms`、`97/104` 帧 handoff 超过 `50 ms`，但这些超限帧的
`applied` 全为零。实际授权帧的计算和 handoff 均满足各自门限。两圈 auditor 分别对
5117/5224 条状态完成完整递推重算，结论均为 PASS、零违规；两个 SQLite 包的
`integrity_check` 和 `quick_check` 均为 `ok`。该审计证明记录内数学递推、证据身份
和 fail-closed 生命周期一致，不是物理安全证书。

### 最终源码身份、验证和限制

正式两圈使用相同源码 sidecar，关键 SHA256 为：

- `sn_lptg.py`：
  `62fc98e58b73e018f645fbacf609a8af9241a1f903a3275c370fc3f4c237df83`；
- `sn_lptg_residual_exposure.py`：
  `cb5e7a7870a27460f1b7c89f0fcca12340c8aeae7f56a8e0e1cdae883fea0121`；
- `mapless_rh_sn_lptg_node.py`：
  `04c6c109c88df5f6798dcfaa31fe639983393dd91a066d21dffe91168094ac33`；
- 正式 lap manifest：
  `b56542620e54369a3fd9ea13a522728a587ccb02a2227aa099b2e51c1ba7f03b`。

最终隔离验证为 `220 passed`，v9 投影检查 PASS，六个 ROS 包构建成功，
`git diff --check` 通过。正式证据目录为：

- `results/mco_sn_lptg_v10_formal_60s_20260809_13`；
- `results/mco_sn_lptg_v10_formal_lap_20260809_05`；
- `results/mco_sn_lptg_v10_formal_lap_20260809_06`。

当前可支持的结论是：SN-LPTG 在不读取地图/中心线、不学习残差、不改冻结 v9 速度
监督的条件下，以扫描内公共进度门上的物理通过时间梯度产生小转角残差；在同一固定
MCO 仿真条件下的两次重复闭环中，它同时实现了比配对 v9 更快的首圈和不低于 v9 的
最小净空。

仍必须保留以下限制：

1. `epsilon_B/epsilon_C` 尚未通过同状态反事实数据校准，预测时间下降不能直接等同于
   真实世界时间下降保证；
2. 当前 benchmark 顶层 `seed=1` 没有进入 Gym 扫描随机数发生器；仍需修正实验注入
   后完成第二赛道、真正不同 Gym seed 和多圈统计；
3. SN-LPTG 是同步计算，控制状态频率 `41.98–42.93 Hz`，低于配对 v9 的
   `46.94 Hz`，后续必须做频率配平消融或无语义变化的异步化；
4. 固定 `0.43 m` 绝对净空门仍未满足，不能声明绝对安全或直接部署实车；
5. benchmark 净空 evaluator 使用 `0.50 × 0.29 m` 车辆几何，而 SN rollout 使用
   `0.55 × 0.293 m`；不能把 metrics 净空误称为按后一实车包络测得；
6. 该方法仍是以 v9/LS-MR-RSO 为父策略的局部性能残差，不是全局最短赛车线规划器。

## 2026-08-09 v10：六组固定条件 Battle/SN-LPTG 重复配对

### 实验设计与可复现身份

为避免继续只报告一条最好圈，本轮新增六组 `120 s` Battle Fast2 / SN-LPTG 成对
运行，并按 `Battle→SN、SN→Battle` 交替顺序执行。运行脚本为
`runtime_tools/run_battle_sn_lptg_paired_case.sh`，结果根目录为：

`results/mco_battle_sn_lptg_paired_120s_20260809_01`

重要限定是：当前 benchmark 顶层 `seed` 只写入 provenance，冻结 bridge 仍固定
使用 Gym scan seed `12345`、`start_index=1` 和同一初始位姿。因此六组是同一确定性
环境下、用于观察执行/调度离散性的重复配对，不是六个独立随机种子；AB/BA 交替只能
缓和时间漂移，不能建立统计独立性或泛化结论。

12 个运行使用完全相同的源码/病例/车辆/评估器身份 sidecar，sidecar 文件 SHA256
均为 `028fa2f09f01bbf76c9f7c35d523a16cb8422bc4c44955b31712c6907993413a`。
其中冻结 v9 与下载 Battle SHA256 仍分别为
`28ede3c4665ad6d6122b3755c3f3b6e1f1c3409f1558bf77c8b8fa2437edc6d2` 和
`0e348d4218b8ccf924a65a6fb35a98addd6ce5918926520c3a566fe1cbe0b69c`，没有修改父控制
路径或 Battle 参数。

### 六组逐对结果

这里的最小净空是 evaluator 使用 `0.50 × 0.29 m` 几何和 `0.12 m` lidar offset
在完整 `120 s` 上取得的 run-wide 最小值，不是首圈最小值，也不是 SN 内部
`0.55 × 0.293 m` rollout footprint 的净空。

| Pair | Battle 首圈 (s) | SN 首圈 (s) | SN 快 (s) | Battle 净空 (m) | SN 净空 (m) | 120 s 进度 Battle→SN (m) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| P01 | 85.380 | 79.820 | 5.560 | 0.041619 | 0.059019 | 258.488 → 276.682 |
| P02 | 85.540 | 79.740 | 5.800 | 0.031638 | 0.047363 | 258.572 → 276.831 |
| P03 | 85.380 | 81.160 | 4.220 | 0.024154 | 0.058267 | 258.436 → 273.685 |
| P04 | 85.400 | 79.600 | 5.800 | 0.023941 | 0.055675 | 258.714 → 276.745 |
| P05 | 85.500 | 80.000 | 5.500 | 0.028703 | 0.050259 | 258.498 → 276.319 |
| P06 | 85.360 | 80.920 | 4.440 | 0.039363 | 0.062622 | 258.544 → 274.193 |

| 汇总（均值 ± 样本标准差） | Battle | SN-LPTG | 配对 SN 增益 |
| --- | ---: | ---: | ---: |
| 首圈 (s) | 85.427 ± 0.074 | 80.207 ± 0.663 | 5.220 ± 0.704 s；6/6 更快 |
| 完整 120 s 最小净空 (m) | 0.031570 ± 0.007525 | 0.055534 ± 0.005735 | +0.023965 ± 0.007492 m；6/6 增加 |
| 120 s 最终进度 (m) | 258.542 ± 0.097 | 275.743 ± 1.417 | +17.200 ± 1.371 m；6/6 增加 |

配对圈速提升中位数为 `5.530 s`，IQR 为 `1.035 s`；按每组自身 Battle 归一后的
平均提升为 `6.110%`。全部 12 个运行都完成至少一圈，碰撞/复位/非有限命令均为
`0/0/0`，RTF 约为 `1.000`。但固定 `0.43 m` 绝对净空门仍有 `12/12` 未通过，
因此所有正式 verdict 继续显示 FAIL；以上是相对 Battle 的性能事实，不是绝对安全
通过或统计安全证明。

### 收益来自更高通过速度，不是更短路线

按 ground-truth twist 统计首圈实际速度：

| 实速指标 (m/s) | Battle | SN-LPTG |
| --- | ---: | ---: |
| P10 | 1.8978 ± 0.0017 | 1.8640 ± 0.0118 |
| mean | 1.9737 ± 0.0017 | 2.1084 ± 0.0171 |
| median | 1.9447 ± 0.0001 | 2.1354 ± 0.0007 |
| P90 | 2.2426 ± 0.0020 | 2.4525 ± 0.0035 |
| P99 | 2.6953 ± 0.0002 | 2.9516 ± 0.0133 |

SN 的 P10 反而低约 `0.034 m/s`，但 mean/median/P90/P99 分别更高；中位实速提高
约 `9.81%`。首圈实际物理路径为 Battle `168.547 ± 0.044 m`、SN
`169.019 ± 0.035 m`，SN 反而长 `0.472 ± 0.060 m`。关键 `62–86 m` 复合弯用时
由 `10.369 ± 0.027 s` 降至 `10.147 ± 0.025 s`，路径同时略长 `0.139 m`；
`68–76 m` 由 `3.444 ± 0.010 s` 降至 `3.331 ± 0.018 s`，路径略长 `0.063 m`。
因此本批证据继续支持“更高通过速度的高吞吐局部路线”，不支持“找到了更短的全局
最短线”。

### 授权机制与时延审计

六个 schema14 audit 均为 PASS、零违规。合并 `31,363` 条状态：

- admitted `8,522`（`27.172%`）；
- authorized/applied `7,261`（`23.151%`）；
- fallback `24,078`（`76.772%`）；
- revoked `152`（`0.485%`）；
- 暴露门拒绝中，绝对上限 `12` 帧、同向锁存 `48` 帧。

必须区分全状态时延和真正取得授权的时延。全状态晚到样本允许存在，但只能回退；对
`7,261` 个 authorized+applied 帧重新从 bag 逐帧筛选后的统计为：

| 授权且执行帧 | P50 (ms) | P95 (ms) | P99 (ms) | max (ms) | 门限 |
| --- | ---: | ---: | ---: | ---: | ---: |
| compute | 3.984 | 5.981 | 8.107 | 14.857 | 15 ms |
| handoff age | 23.426 | 28.764 | 31.465 | 42.929 | 50 ms |
| scan age | 12.057 | 13.771 | 15.131 | 27.250 | - |

所有实际执行帧均严格满足计算和 handoff 门；全状态 compute/handoff 最大值分别可到
`22.413/93.828 ms`，这些是包含负证据的回退状态，不能画成被复用的有效证书。

### 平滑度和时序负面证据

SN-LPTG 相对 Battle 的配对指标并不支持“总体走线更丝滑”：

| 配对差中位数 [IQR] | SN − Battle | 解释 |
| --- | ---: | --- |
| 全圈 GT 曲率能量，0.25–2 cyc/m | +0.002615 [0.001305] | 约 +22.63%，6/6 更高 |
| steering 能量，0.5–10 Hz | +0.0001694 [0.0000754] rad² | 约 +36.14%，6/6 更高 |
| steering 能量，2–10 Hz | −0.00000353 [0.00000701] rad² | 约 −7.41%，仅 4/6 降低 |
| steering TV/s | −0.010353 [0.007068] rad/s | 约 −4.74%，6/6 降低 |
| 四直道合并 RMS | +0.170 [0.687] mm | 局部结果不一致 |
| 控制频率 | −6.915 [0.277] Hz | Battle 约 50.01 Hz，SN 约 43.10 Hz |

四条固定直道中只有 S1 的 RMS/P95 配对中位数均改善；S0、S2、S3 多数恶化。直道
误差是相对离线平滑中心线、每段去仿射趋势后的局部 waviness，不是绝对中心线跟踪误差。
全圈曲率带也混合了合理弯道和路线变化；0.5–10 Hz steering 能量会受更快圈速造成
的时间压缩影响。因此当前最准确的表述是“更快且单位时间转角总变差略低”，不能写成
“所有直道或总体几何轨迹都比 Battle 更平滑”。

控制链的代价同样明确：首圈命令频率 Battle `50.009 ± 0.005 Hz`、SN
`43.189 ± 0.223 Hz`；scan header 到 drive bag receipt 的 P50/P95/P99 由约
`13.431/15.605/18.399 ms` 增至 `33.492/45.768/67.422 ms`。该 age 是录包观察到
的端到端年龄，不等同于纯算法 compute latency。这是下一轮异步化/频率配平必须解决
的明确工程短板。

### 论文图、数据和相对 v9 的边界

主论文交付目录为：

`results/mco_battle_sn_lptg_paired_120s_20260809_01/paper_campaign_20260809_04`

包含四组 `400 dpi PNG + vector PDF`：六组配对圈速/净空、跨 run 实速 IQR 与累计
时间优势、代表组 P05 原始 ground-truth 速度着色轨迹、SN 授权生命周期与授权/回退
分离的时延图；并包含逐 run CSV、逐 pair CSV、完整绘图数据 CSV 和带输入/输出
SHA256、12 个 SQLite 双检查的 provenance JSON。代表组按“配对圈速增益最接近中位
数，再以净空增益距离和 pair ID 破平”自动选择 P05，不是挑选最快样本；轨迹没有做
平滑，速度只做 `0.5 m` 空间箱内中位数与跨 run IQR。

独立的平滑度/时序权衡交付位于：

`results/mco_battle_sn_lptg_paired_120s_20260809_01/smoothness_campaign_20260809_01`

其中一页 `PNG + PDF` 同时展示圈速、GT 曲率能量、两个 steering 频带、TV/s、四直道
RMS、有效控制频率和 scan-to-command age；另有 12-run/49-field CSV、summary JSON
和输入/输出 SHA256 provenance。该图把“不等同多 seed”和“不能声称总体更平滑”直接
写入脚注，定向测试为 `7 passed`。

最后，相对 Battle 的圈速/净空/进度是 `6/6` 占优；但若回看冻结 v9 独立基准
`80.240 s / 0.052607 m`，本批 SN 圈速仅 `4/6` 更快、净空仅 `4/6` 不低，同时
满足两门只有 P01/P04，即 `2/6`。因此本批可以支持“同一固定条件下稳定优于 Battle”，
尚不能支持“稳定全面优于冻结 v9”。新增绘图定向测试 `13 passed`，完整 SN-LPTG
投影/审计回归 `220 passed`，runner `bash -n` 与 `git diff --check` 均通过；本轮没有
提交或推送。

## 2026-08-09 三赛道七方法固定条件比较

### 目的、方法身份和实验边界

为检验 MCO 上的结论是否能在零赛道专门调参的条件下迁移，本轮在 MCO、AUT、GBR
三条赛道上各运行七个固定配置方法，每格一次、每次最多 `120 s`，共 `21` 个正式
cell。结果根目录为：

`results/mapless_rh_multitrack_baselines_120s_20260809_01`

冻结调度表 SHA256 为
`ac34d69f1eae9619d4351fbd9f3b1a6b9293877036605cf4020fb6ed77673f4e`。
比较项必须按来源分成三类：

1. 冻结 Battle Fast2 是用户提供、按字节冻结的工程基线；权威文件和冻结副本
   SHA256 都是
   `0e348d4218b8ccf924a65a6fb35a98addd6ce5918926520c3a566fe1cbe0b69c`。
   现有证据不能把它写成已有论文的作者官方实现或已确认许可证的公开算法；
2. BDEvan5-FTG 是锚定上游提交 `c9730789` 的功能适配，不是 Sezer--Gokasan 原作者
   代码的精确复现，也不应写成真正比较所有 gap 长度的 maximum-gap；
3. Kusuma--Kim 2025 RHP-fixed 是依据论文全文完成的独立功能复现，不是作者源码、
   求解器和参数的精确复现；
4. v5、LS-MR-RSO（运行兼容 ID `mapless_rh_continuous_v8`）和 v9 selective-APEX
   都是内部前代/消融；不能称为三个独立外部 baseline；
5. SN-LPTG schema14 是本轮提出方法。

三条赛道都使用 `0.50 × 0.29 m` evaluator 车体、`0.12 m` lidar 前偏、同一固定
起点和固定 Gym scan RNG 配置。所有 manifest 的 `seed=1` 只是 benchmark 标签，
并未注入 Gym；bridge 使用源码默认 `start_index=1`，Gym 使用默认 scan seed
`12345`。三条赛道内七种方法的第一帧 ground-truth pose 和 1080 束扫描逐字一致，
但这仍只是每格一次的单固定条件测试，绝不是 multi-seed、随机鲁棒性或统计显著性
实验。各方法保留自己的固定原生速度和算力配置，所以结果是 as-configured 系统比较，
不是等速度、等算力的纯算法效应。

固定 `0.43 m` 绝对净空门没有降低。地图、中心线和 ground truth 只供 simulator、
离线进度/圈界评价和绘图使用，不进入这些 mapless 控制器。碰撞运行会在观察到碰撞时
提前终止；因此下表“终止/时限进度”是最后有效观察时刻的累计进度，不能把提前碰撞
样本错误叫作完整 `120 s` 进度。

### 21 组原始结果

`PASS/FAIL` 只表示现有 benchmark 合同，不等同于是否完圈。尤其 MCO/GBR RHP 的
合同 PASS 都是 `0 lap` 性能 DNF。

| 赛道 | 方法 | 结果 | 首圈 (s) | 终止/时限进度 (m / 圈长) | 完整运行最小净空 (m) | C/R/非有限 | 合同 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| MCO | Battle Fast2 | 1 圈 | 85.400 | 258.645 / 1.445 | 0.041060 | 0/0/0 | FAIL |
| MCO | Mapless-RH v5 | 1 圈 | 83.480 | 262.513 / 1.467 | 0.111948 | 0/0/0 | FAIL |
| MCO | LS-MR-RSO (v8 ID) | 1 圈 | 79.800 | 276.453 / 1.545 | 0.052594 | 0/0/0 | FAIL |
| MCO | v9 selective-APEX | 1 圈 | **79.580** | 276.471 / 1.545 | 0.060352 | 0/0/0 | FAIL |
| MCO | RHP-fixed | DNF, 0 圈 | - | 73.055 / 0.408 | **0.541966** | 0/0/0 | PASS |
| MCO | BDEvan5-FTG | 碰撞, 0 圈 | - | 70.997 / 0.397 | 0.000000 | 1/0/0 | FAIL |
| MCO | SN-LPTG | 1 圈 | 80.540 | **280.554 / 1.568** | 0.047226 | 0/0/0 | FAIL |
| AUT | SN-LPTG | 2 圈 | 43.340 | 274.227 / 2.887 | 0.054336 | 0/0/0 | FAIL |
| AUT | BDEvan5-FTG | 碰撞, 0 圈 | - | 9.382 / 0.099 | 0.000000 | 1/0/0 | FAIL |
| AUT | RHP-fixed | DNF, 0 圈 | - | 30.464 / 0.321 | 0.397442 | 0/0/0 | FAIL |
| AUT | v9 selective-APEX | 2 圈 | **43.300** | **274.787 / 2.893** | 0.054336 | 0/0/0 | FAIL |
| AUT | LS-MR-RSO (v8 ID) | 2 圈 | 43.360 | 274.209 / 2.887 | 0.034750 | 0/0/0 | FAIL |
| AUT | Mapless-RH v5 | 2 圈 | 46.760 | 262.111 / 2.759 | **0.116842** | 0/0/0 | FAIL |
| AUT | Battle Fast2 | 2 圈 | 46.140 | 256.978 / 2.705 | 0.032024 | 0/0/0 | FAIL |
| GBR | LS-MR-RSO (v8 ID) | 1 圈 | **89.300** | 276.079 / 1.362 | 0.039374 | 0/0/0 | FAIL |
| GBR | Battle Fast2 | 碰撞, 0 圈 | - | 121.427 / 0.599 | 0.000000 | 1/0/0 | FAIL |
| GBR | BDEvan5-FTG | 碰撞, 0 圈 | - | 80.504 / 0.397 | 0.000000 | 1/0/0 | FAIL |
| GBR | RHP-fixed | DNF, 0 圈 | - | 85.754 / 0.423 | **0.523584** | 0/0/0 | PASS |
| GBR | SN-LPTG | 1 圈 | 89.540 | 277.133 / 1.367 | 0.033999 | 0/0/0 | FAIL |
| GBR | Mapless-RH v5 | 1 圈 | 93.340 | 266.139 / 1.313 | 0.116581 | 0/0/0 | FAIL |
| GBR | v9 selective-APEX | 1 圈 | 90.140 | **280.886 / 1.386** | 0.074931 | 0/0/0 | FAIL |

所有 SN、v5、LS-MR-RSO、v9 和 RHP 运行的碰撞/复位/非有限命令均为 `0/0/0`；
Battle 在 GBR 有一次碰撞，BDEvan5-FTG 在三条赛道各有一次碰撞。21 个运行中只有
MCO/GBR RHP 的最小净空超过 `0.43 m`，但二者均未完圈；因此没有任何完圈运行通过
固定绝对净空门。

### SN-LPTG 对来源型对照和内部演进的结论

SN 相对冻结 Battle 的结果为：

| 赛道 | 圈时关系 | 净空差 SN − Battle | 进度差 SN − Battle | 完成关系 |
| --- | ---: | ---: | ---: | --- |
| MCO | 快 4.860 s / 5.691% | +0.006165 m | +21.909 m | 二者完圈 |
| AUT | 快 2.800 s / 6.068% | +0.022312 m | +17.249 m | 二者完圈 |
| GBR | 不计算虚构秒差 | +0.033999 m | +155.706 m | SN 完圈；Battle 碰撞 |

共同完圈的 MCO/AUT 两赛道圈时合计为 SN `123.880 s`、Battle `131.540 s`，SN
少 `7.660 s`（`5.823%`）。GBR 上只能声称完成性占优，不能给 Battle 填入惩罚圈时。
三个 FTG 运行都碰撞；三个 RHP-fixed 运行都 DNF。因此本批支持“SN 在固定原生参数
下比这三个来源型对照具有更强吞吐/完成性”，但不代表公平等速调参后的算法上限。

相对内部前代/消融必须同时报告负证据：

| 参照 | MCO SN 圈时差 / 净空差 | AUT SN 圈时差 / 净空差 | GBR SN 圈时差 / 净空差 |
| --- | ---: | ---: | ---: |
| v5 | -2.940 s / -0.064722 m | -3.420 s / -0.062506 m | -3.800 s / -0.082582 m |
| LS-MR-RSO | +0.740 s / -0.005368 m | -0.020 s / +0.019585 m | +0.240 s / -0.005375 m |
| v9 | +0.960 s / -0.013127 m | +0.040 s / +0.000000 m | -0.600 s / -0.040933 m |

其中圈时差定义为 `t_SN - t_ref`，负值才表示 SN 更快。三赛道圈时和为
LS-MR-RSO `212.460 s`、v9 `213.020 s`、SN `213.420 s`；SN 比 LS-MR-RSO
慢 `0.960 s`，比 v9 慢 `0.400 s`。因此这组新证据明确否定“SN 已全面支配内部
父策略”的强表述。可以支持的更窄结论是：SN 三赛道均完圈、相对 Battle 和 v5
取得明显吞吐收益，并在 GBR 避免了 Battle 的碰撞；但其局部残差授权在 MCO/GBR
没有转化为对 LS-MR-RSO 的更快首圈，也没有稳定保持 v5/v9 的更大净空。

### SN schema14 和证据完整性

| 赛道 | 状态帧 | 授权/执行率 | 回退率 | compute P95 / max (ms) | 已执行帧 handoff P95 / max (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| MCO | 5311 | 23.724% | 76.182% | 5.288 / 17.234 | 28.930 / 46.839 |
| AUT | 5041 | 22.059% | 76.909% | 5.196 / 14.808 | 29.716 / 34.739 |
| GBR | 5254 | 23.144% | 76.761% | 5.238 / 16.785 | 28.857 / 37.727 |

三份 schema14 audit 全部 PASS、零违规。全状态流中允许出现计算超过 `15 ms` 或
handoff 超过 `50 ms` 的晚到负证据，但这些帧不能执行残差；真正授权并执行的所有帧
compute/handoff 最大值分别保持在各自 `15/50 ms` 门内。

campaign 状态文件正好包含 `21 started + 21 finished`，没有 infrastructure hard
stop。21 个 SQLite 共 `602349` 条消息，`integrity_check` 和 `quick_check` 全为
`ok`；21 份 source identity 各自 130 个输入 SHA256 全匹配，selected graph、bag
绑定和 cleanup proof 全部通过，运行结束后无残留 ROS/campaign 进程。三个赛道第一帧
扫描 SHA256 分别为 MCO `4ea2a0a1...c4c8dc`、AUT `15c6d889...b455a`、GBR
`59538878...23892`，每条赛道七方法一致。

论文图和机器可读表由
`runtime_tools/plot_multitrack_baseline_campaign.py` 从只读 SQLite 原始 ground-truth
生成；轨迹不做平滑。正式交付目录为：

`results/mapless_rh_multitrack_baselines_120s_20260809_01/paper_bundle_20260809_03`

目录包含四组 `400 dpi PNG + vector PDF`、21-run CSV 和 summary/provenance JSON；
JSON 对九个派生输出保存 SHA256，并绑定最终 plotter SHA256
`5f5c11c6b8aba618302a7fc89bb9701f260c1d724a794af8fdd2d709df8b646e`。
生成后逐张检查了原始像素图和四份单页矢量 PDF。`paper_bundle_20260809_01` 和
`paper_bundle_20260809_02` 是保留的视觉 QA 负结果：前者存在文字溢出，后者仍有
低对比注释；二者没有覆盖，论文引用应只使用 `_03`。

该批最重要的后续工作不是继续宣称 SN 总体最优，而是做真正不同 Gym seed 的重复、
控制频率/算力配平，并针对 MCO/GBR 中残差授权为何降低首圈表现开展定向消融。本轮
没有降低净空门、没有覆盖任何已有结果，也没有提交或推送。

## 2026-08-10：异步 v12 主动执行的因果消融与有限脉冲否证

为区分 worker/调度开销与残差实际执行的影响，在同一 MCO `scan_seed=12345` 条件下
保留了四个互不覆盖的严格 `60.000000 s` 结果。进度均从同一形式的首个有效状态边界
插值到恰好 60 秒，不使用稍晚到达的 `duration_reached` 样本：

| 运行 | 严格 60 s 进度 (m) | 控制频率 (Hz) | 最小净空 (m) | C/R/非有限 |
| --- | ---: | ---: | ---: | ---: |
| cell14：冻结 LS-MR-RSO/v8 | 138.412791 | 48.2810 | 0.055014 | 0/0/0 |
| cell18：异步 continuous active | 138.270341 | 46.3811 | 0.059236 | 0/0/0 |
| cell19：相同 worker/gate、no-apply | **138.556372** | 45.9308 | 0.058685 | 0/0/0 |
| cell20：one-shot + 下一帧完整 v8 cooldown | 138.119152 | 46.1667 | **0.062446** | 0/0/0 |

cell19 的频率低于 cell18 却更快，说明 cell18 的损失不能解释为“控制更新更多/更少”
这么简单；在这次单 seed 顺序运行中，主动写入候选及其历史 rebind 是净负效应。由于
四次运行不是随机交错重复，cell19 相对 v8 的小幅领先不能写成总体 ATE，也不能把
no-apply 包装成新算法性能收益。

cell20 使用原 schema14 常值候选证书，只改变执行策略：每次双证书授权最多写入一帧，
该帧不得续投，下一帧先完整运行冻结 v8，再以新增且只追加在枚举末尾的
`pulse_cooldown` 清除证书、epoch 加一，并从新 epoch 重新提交。离线 schema14 与
schema15 审计均 `PASS`、零违规；`134/134` 个 applied 帧及其紧邻 cooldown 后继完全
符合状态机，SQLite `integrity_check/quick_check` 都为 `ok`。因此 cell20 的性能失败
不是证书复用、跨帧身份或 cooldown 实现错误。它比 cell18 更平滑、净空也更高，但
仍比冻结 v8 少 `0.293639 m`，所以没有运行单圈。

逐帧局部诊断给出了更直接的结构原因：cell20 的 `134/134` 个候选都满足

\[
|u_c-u_{prev}|>|u_b-u_{prev}|,
\]

即候选都比继承的 v8 base 更远离上一条真实命令。一次 apply 加一次强制回退带来的
额外两边沿 steering TV 中位数为 `8.653 mrad`。schema14 预测增益中位数为
`3.505 ms`，但与 13 个可辨识执行簇的实际局部时间收益没有相关性
（Spearman `rho=-0.11, p=0.72`）。这说明常值候选轨迹的 passage-time 优势不能直接
当作“一帧候选后立即回到动态 v8 base”的执行优势。

离线有限脉冲模型随后修复了默认 `0.05 m` station grid 会漏掉
`0.002--0.064 m` 短脉冲的问题：delay/pulse 两个切换边界必须显式采样，边界横向
速度上限取相邻曲率的保守包络。对 cell20 的 591 个 core-admitted 结果重建后，保持
未放宽的 `2 ms` robust gain 门，得到：

| 候选保持时长 | 通过 2 ms + geometry 的数量 / 591 |
| ---: | ---: |
| 15 / 20 / 25 / 30 / 35 / 40 ms | 2 / 3 / 6 / 7 / 8 / 10 |
| 60 / 80 / 100 / 120 ms | 14 / 15 / 20 / 21 |
| 160 / 200 ms | 75 / 148 |

在实测单帧保持抖动区间 `15--40 ms` 内逐时长都通过的只有 `2/591`；再加不增加命令
总变差的门

\[
|u_c-u_{prev}|+|u_b-u_c|\le |u_b-u_{prev}|+\epsilon
\]

后为 `0/591`。因此当前 one-shot 候选集为空，继续调单个增益阈值、steering sign、
gap index 或赛道区间都会是在这个 seed 上挖规则。`160/200 ms` 的非空结果只能支持
研究“持续认证段/耦合纵横向执行”，不能沿用单帧 pulse 的声明、审计或证书。

当前可复现实证结论是：SN-LPTG 仍是相对 Battle/v5 有效的论文方法和完整消融，但
异步 v12 还没有超过冻结 v8/v9；问题不是简单的参数未调到最优，而是常值预测目标与
实际离散执行策略不一致。下一版若继续，必须重新构造可持续、可审计且与实际保持时间
一致的候选/执行模型，而不是降低 `2 ms` 门、放宽净空或继续增加 one-shot 授权率。
