# Mapless-RH v9：2026-08-04 实车前准备与严格影子测试边界

日期：2026-08-03  
状态：静态准备完成；尚未启动 ROS、雷达、VESC 或电机  
适用工作树：`/home/jetson/slash_ws/.worktrees/mapless-rh-v5-hardware-a5e24be`  
分支/基座：`v5mapless0728` / `6ea605f2f8d8e23dfeafa8cbd7234775c1270fb6`  
当前最快方法：`mapless_rh_local_time_gain_v9`

## 1. 明天可以做什么

明天第一项 v9 实车工作只能是**传感器/算法影子测试**：MID360 和
`pointcloud_to_laserscan` 提供 `/scan_raw`，v9 读取该扫描并把候选命令发布到
隔离话题 `/drive_v9_shadow`。启动脚本不会启动 joystick、guard、
`ackermann_to_vesc`、`vesc_driver`、`vesc_to_odom`、arbiter，也不会发布
`/drive` 或任何电机/舵机命令。

建议物理上同时做到：驱动轮架空、VESC 电机输出断开或使用机械急停、车辆周围
无人。软件隔离不能替代物理隔离。

```bash
cd /home/jetson/slash_ws/.worktrees/mapless-rh-v5-hardware-a5e24be
bash runtime_tools/run_v9_hardware_shadow.sh \
  60 runtime_logs/v9_shadow_20260804_01
```

结果目录必须从未存在；脚本发现已有目录会拒绝覆盖。运行完成后至少保存：

- 原始点云 `/livox/lidar/pointcloud` 和最新 `/scan_raw`；
- 隔离候选 `/drive_v9_shadow`；
- v8 连续门状态和 v9 局部时间增益状态；
- 自适应速度、前向净空、风险余量和候选状态；
- 精确 controller command、运行时参数 dump、源码 SHA256、Git 状态、ROS 图和
  只读 probe verdict。

任何失败目录都会原样保留。脚本退出只终止它自己创建的进程，不删除证据，也不
发送所谓“电机清零”消息，因为本链从未连接电机。

## 2. v9 身份与参数来源

影子脚本从正式 MCO case
`src/slash_sim/vda_rhp_benchmark/config/cases/mco_mapless_rh_local_time_gain_lap.yaml`
机械提取完整 controller argv，再只替换输入、输出、诊断和节点身份。这样不会靠
另一份手工参数表悄悄漂移。启动前会硬核对以下当前最快源码：

| 文件 | SHA256 |
|---|---|
| `mapless_rh_local_time_gain_node.py` | `28ede3c4665ad6d6122b3755c3f3b6e1f1c3409f1558bf77c8b8fa2437edc6d2` |
| `local_time_gain.py` | `8dcfba2d4c170598129b6d72c9b757dcec780cf89772678bf17dc5f7f9986ea0` |
| `corner_route_commitment.py` | `b79a043c7c5cde141e34d1a2be911c735772da7f7443a8056996635fa1d0a05c` |
| `mapless_rh_continuous_node.py` | `6781ab6787bf3b0b7d808272d2f79eb467034f58e3dc7eedef98a22023c47355` |
| `continuous_safety.py` | `6e730a9641856c71f3db1c14a6ff7f28c1853b1b0d12bf07d5404f78c5b3b914` |
| `mapless_rh_highspeed_fresh_node.py` | `3a4cd6a4bee18d340660ef9da010b9dd8faa19e5a1445ce2584868040bc68a5f` |
| `mapless_rh_highspeed_node.py` | `4cfece3b26b100daef88fd29e945b36047c089ca2f70a0bfd6231c40527676be` |
| `battle_fast2_node.py` | `685f38cb3733e1d8b933c74150bdb7e40e82b265f90e5b615288dba17f25fcf6` |

该 v9 源码目前是工作树中的未提交成果，不在
`origin/v5mapless0728@6ea605f...` 内。因此影子脚本使用独立 overlay
`install_v9_hw_20260804`，并在每次结果里同时记录源码哈希与脏工作树状态；不能
只凭分支名声称算法身份。

构建命令（不接触硬件）：

```bash
cd /home/jetson/slash_ws/.worktrees/mapless-rh-v5-hardware-a5e24be
unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH PYTHONPATH
source /opt/ros/foxy/setup.bash
source "$PWD/install_v5_hardware/local_setup.bash"
colcon --log-base log_v9_hw_20260804 build \
  --base-paths src/slash_navigation/roboracer_china_2025 \
  --packages-select roboracer_china_2025 \
  --build-base build_v9_hw_20260804 \
  --install-base install_v9_hw_20260804 \
  --symlink-install
```

这里复用 `install_v5_hardware` 仅作为 Livox、点云转扫描及 ROS 消息依赖的已构建
underlay；启动脚本没有任何 VESC/guard 命令。随后 source 的 v9 overlay 必须把
`roboracer_china_2025` 包前缀覆盖为 `install_v9_hw_20260804`，脚本会硬检查这一点。

## 3. 三条链必须区分

### 3.1 已验证的 v5 架空链

`runtime_tools/run_v5_raised_wheel_guarded.sh` 会启动 VESC、里程计、手柄和 guard，
有 `0.30 m/s` 与 `1.20 m/s` 两档，并依赖 RB（button 5）死手。它只获得过架空
验证，不能直接推导为地面赛道验证。

尤其要注意，`v5_scan_self_filter_node.py` 当前配置把全环 `<=0.45 m` 的回波改成
无穷远，manifest 已明确写为 `RAISED_WHEEL_ONLY`。车辆落地后，这会同时擦除近处
真实障碍，禁止沿用。

另外，现有 v5 guard 检查命令有限性、消息新鲜度、deadman 和速度/转角上限，
但没有独立的障碍距离/TTC 急停。因此 v5 链也没有地面自动驾驶授权。

### 3.2 新增的 v9 shadow 链

`run_v9_hardware_shadow.sh` 不使用上述 `<=0.45 m` 全环滤波，直接记录并读取
`/scan_raw`。车体自反射可能令 v9 进入 emergency/recovery 或给出无意义的候选；
这正是明天要测量的事实，不能为了“看起来会跑”提前删掉负证据。

影子链把 shield odom 输入显式改到不存在的隔离话题。也就是说，它能审计扫描、
算法时序和候选形状，但**不能验证基于真实车速的闭环行为**。

### 3.3 地面赛道链（尚不存在）

当前没有得到授权的 v9 地面执行链。缺口见第 5 节；补齐前禁止把
`/drive_v9_shadow` remap 到 `/drive`，也禁止临时接到 VESC 或绕过隔离。

## 4. 明日 shadow 判据

`shadow_probe.json` 必须为 `PASS`，并逐项人工核对：

1. `/scan_raw`、候选、continuous state、local-time-gain state、adaptive debug 和
   front clearance 均连续；候选/状态中无非有限数；
2. `/drive_v9_shadow` 唯一算法发布者为 `mapless_rh_v9_shadow`，订阅者只能是只读
   probe 与 rosbag；
3. ROS 图中不存在 VESC、guard、ackermann converter/mux、arbiter 或 throttle
   interpolator；
4. `scan_zero_stamp_count`、扫描频率、候选频率、源时间戳年龄 P50/P95 被完整记录；
5. 点云高度窗 `0.05--0.30 m` 是否同时包含车体、地面、轮胎和赛道边界，要用包中
   `/livox/lidar/pointcloud` 离线画图确认；不能只看候选速度；
6. 连续统计 ENTRY/APEX 所需帧数。MID360 转换目前名义 `10 Hz`，六帧 ENTRY 在实车
   上约为 `0.6 s`，与仿真约 `50 Hz` 时的动态意义不同。

代码里的 `local_time_gain_maximum_scan_age_s=0.05` 实际约束的是消息**接收后在进程
内驻留到评估/交接的时间**，不是从雷达采样源时间到控制命令的总年龄。probe 给出
的 source-age 只是观测量；若时钟不同步也不能当成硬证明。

若第一次失败，保留 `_01`，修复后使用 `_02`，绝不能覆盖。建议至少连续三次新的
60 秒 shadow 包均满足判据，再讨论下一阶段。

## 5. 地面试车前必须补齐的缺口

以下工作完成前，明天不要进行 v9 地面驱动：

- 用静态原始点云标定雷达外参、高度窗和**按车体几何/角扇区**限定的自车掩膜；
  禁止使用全环 `<=0.45 m` 删除规则；
- 提供可信共同时间基准，并在控制交接处增加 source-to-command 总年龄硬门；
- 接入经标定的真实速度反馈，重新核对实车约 `0.55 m x 0.293 m` 几何、后轴原点、
  雷达前偏置与最大转角；
- 增加独立于 v9 的障碍/TTC 制动层、通信超时清零、物理急停与遥控 deadman；
- 先完成转向中位/左右极限静态检查和 `0.30 m/s` 架空测试，再在封闭空旷区做低速
  直线/圆弧；
- 对实车约 `10 Hz` 扫描重新验证帧数门、接收驻留年龄、命令频率和 CPU 最坏时延；
- 用全新 rosbag 做离线 replay，确认任何负证据都会撤销残差信用，且没有
  `/drive_v9_shadow -> /drive` 的隐藏订阅路径。

仿真中 v9 的最快圈速或相对 Battle 优势只说明当前仿真批次表现，不能替代上述实车
门禁，也不能为扩大地面速度提供依据。

## 6. 静态验证命令

```bash
cd /home/jetson/slash_ws/.worktrees/mapless-rh-v5-hardware-a5e24be
bash -n runtime_tools/run_v9_hardware_shadow.sh
python3 -m pytest -q runtime_tools/test_v9_hardware_shadow_preflight.py
python3 runtime_tools/v9_hardware_shadow_preflight.py \
  --case src/slash_sim/vda_rhp_benchmark/config/cases/mco_mapless_rh_local_time_gain_lap.yaml \
  --repo-root "$PWD" \
  --overlay "$PWD/install_v9_hw_20260804" \
  --format json
```

这些命令只验证脚本、身份和 overlay，不启动 ROS 节点或硬件。

2026-08-03 本地准备结果：独立 overlay 构建成功（`1 package finished`）；
`bash -n` 通过；`python3 -m pytest -q
runtime_tools/test_v9_hardware_shadow_preflight.py` 为 `4 passed`；overlay 中
`roboracer_china_2025` 前缀与 v9 源文件哈希复核一致。系统未安装 `shellcheck`，
因此没有伪称完成该项；本次未启动任何 ROS 节点或硬件。

最终联合回归把上述 4 项 preflight 与 v9 核心八个测试文件放入同一个明确的
`python3 -m pytest -p no:cacheprovider -q` 调用，结果为
`436 passed in 2.43 seconds`，无 warning、skip 或 xfail。独立 overlay 的实际
preflight 还确认：正式 case SHA-256 为
`f51e6c7ae1e84b4ee5f7f37fee35f4aa5601680c03e1abfffd4827d037d9ed3f`，控制器
输入为 `/scan_raw`、输出为 `/drive_v9_shadow`，命令中不存在精确 `/drive`
话题。`git diff --check` 同时通过；验证过程仍未启动 ROS 节点或硬件。
