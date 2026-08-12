# 实车迁移安全边界

本文是配置合同，不是自动驾驶授权。`./fullracing sim ...` 永远不会打开硬件。

## 目标链路

```text
/livox/lidar/pointcloud (PointCloud2, 10 Hz, xfer_format=4)
  -> pointcloud_to_laserscan
  -> /scan_raw
  -> 单帧 radius=1 角向 min pooling
  -> /scan_control_hw
  -> v9 hardware controller
  -> /drive_v9_shadow
  -> deadman/freshness/front-stop guard
  -> /v5_hw/ackermann_cmd
  -> isolated guarded converter
  -> /v5_hw/commands/motor/speed
     /v5_hw/commands/servo/position
```

禁止创建或 remap 到 `/drive`、`/commands/motor/speed`、`/commands/servo/position` 或旧 `ackermann_drive`。

## 传感器合同

- LiDAR frame：`livox_frame`
- 静态 TF：`base_link -> livox_frame = (0.27, 0, 0.20, 0, 0, 0)`
- 点云高度：`[-0.30, -0.05] m`
- 角度：`[-pi, +pi]`
- angle increment：`0.0043 rad`
- scan time：`0.10 s`
- range：`[0.05, 10.0] m`
- queue：1
- pooling：仅当前帧，radius 1、wraparound；禁止时间历史平滑

linefit 只能订阅 `/livox/lidar/pointcloud` 并发布到 `/fullracing/legacy/...` 可视化命名空间，不得形成控制输入。

## Guard 合同

- 初始 `_armed=false`，禁止 `arm_on_start`
- 总速度上限初始保持 `1.2 m/s`
- 最终转角 `+-0.22 rad`
- 输出频率 50 Hz
- candidate timeout `0.30 s`
- raw scan timeout `0.25 s`
- deadman：手柄 button 7（RB）
- 最终转向 slew `1.20 rad/s`，单步不超过约 `0.030 rad`
- 硬停/释放 `0.40/0.42 m`
- 完整前半平面 `+-pi/2`，至少 20 个有限回波
- frame、时间戳、scan_time、几何覆盖、稀疏度或数值异常全部 fail closed
- RB 松开、超时、NaN/Inf、倒车请求或硬停必须同一控制 tick 输出精确零并锁存 DISARMED

## 分阶段顺序

1. 禁用旧 `mapless-reactive.service` 并确认没有 VESC/controller/Livox 遗留进程。
2. 只启动传感器、scan pool、v9 shadow、joy 和 guard；VESC 保持关闭至少 10 秒。
3. 验证 raw/control scan 新鲜度、前方几何、odom、joy、零命令和 ROS 图。
4. 抬轮环境打开 VESC，仍保持 DISARMED；要求 fault=0、ERPM <=100、电池 >10.5 V。
5. rosbag 必须在 arm 前开始。现场操作者持续按 RB 1.5 秒才可进入 READY/ARM 流程。
6. 松开 RB 立即归零；退出先 disarm，再执行两轮 0.8 秒、50 Hz 零速 burst，最后停止 VESC。
7. 低速封闭场地按 `0.30 -> 0.60 -> 1.20 m/s` 逐级复核，不允许跳级。

旧 `f1tenth_stack bringup_launch.py` 会无条件带起 VESC/转换器，不能被新的 shadow launch include。实车 supervisor 还必须拥有单实例锁、进程冲突检查、传感器先于 VESC 的状态机和停机零速证明；普通 ROS `TimerAction` 不能替代这些边界。
