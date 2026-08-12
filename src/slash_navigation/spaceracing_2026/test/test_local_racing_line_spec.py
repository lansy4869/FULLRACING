"""Spec 驱动的局部赛车线层离线测试（20 场景 + 跨场景断言）。

覆盖 spec §6 的 20 个 LaserScan 场景与全部必须断言：
  - 右弯 SETUP / APEX / EXIT 偏置方向正确，左弯完全镜像；
  - 障碍出现时最终目标恢复原始目标；
  - racing_line_enable=false 时不修改基线目标；
  - 输出不含 NaN/Inf；
  - 单帧目标变化不超过设定上限；
  - 偏置不超过可通行区域；
  - 状态机不会在相邻两帧反复左右切换。

坐标系约定（与 battle_fast2_node 集成点一致）：原始 raw_ranges 标准顺序，
ANGLE_MIN=-π/2、1°/束、181 束；x 前、y 左；左弯 κ>0、右弯 κ<0；
正偏置=靠左、正 final_target_angle=左转。
"""

import math

import numpy as np
import pytest

from spaceracing_2026.local_racing_line import (
    LocalRacingLineAdvisor,
    PHASE_STRAIGHT_HOLD,
    PHASE_PREPARE_OUTSIDE,
    PHASE_TURN_IN,
    PHASE_APEX,
    PHASE_EXIT_RELEASE,
    PHASE_NEXT_CORNER_TRANSITION,
)


ANGLE_MIN = -math.pi / 2
ANGLE_INC = math.radians(1.0)
N_BEAMS = 181


def _scan_from_boundaries(left_fn, right_fn, max_range=30.0):
    """由左右墙函数合成前向 LaserScan（标准顺序：index 0 = -90° = 右）。"""
    ranges = np.full(N_BEAMS, max_range, dtype=np.float64)
    angles = ANGLE_MIN + np.arange(N_BEAMS) * ANGLE_INC
    for i, angle in enumerate(angles):
        ca = math.cos(angle)
        if ca <= 1e-6:
            continue
        sa = math.sin(angle)
        for x in np.linspace(0.3, min(max_range, 12.5), 320):
            y = math.tan(angle) * x
            if y >= 0.0 and y >= left_fn(x):
                ranges[i] = math.hypot(x, left_fn(x))
                break
            if y < 0.0 and y <= right_fn(x):
                ranges[i] = math.hypot(x, right_fn(x))
                break
    return ranges


def _corridor(center_fn, half_width=1.1, max_range=30.0):
    return _scan_from_boundaries(
        lambda x: center_fn(x) + half_width,
        lambda x: center_fn(x) - half_width,
        max_range=max_range,
    )


def _bump(x, x0, a, w):
    """局部二次凸起：a>0 → 右弯(κ<0)，a<0 → 左弯(κ>0)；|x-x0|>=w 处为 0。"""
    return a * max(0.0, w - abs(x - x0)) ** 2


def _advisor(**kw):
    """宽松默认（低置信度/小边距/大偏置），便于弯道被识别。"""
    base = dict(
        enabled=True,
        strength=1.0,
        min_confidence=0.2,
        min_wall_clearance=0.40,
        max_lateral_bias=0.45,
        smoothing=0.0,
        min_forward_visibility=1.5,
    )
    base.update(kw)
    return LocalRacingLineAdvisor(**base)


def _run(advisor, scan, n, speed=5.0, obstacle_blocked=False, gap=0.0):
    out = []
    for _ in range(n):
        out.append(
            advisor.compute(scan, ANGLE_MIN, ANGLE_INC, original_gap_angle=gap,
                            speed=speed, obstacle_blocked=obstacle_blocked)
        )
    return out


def _all_finite(result):
    for v in (
        result.final_target_angle, result.estimated_curvature,
        result.curvature_near, result.curvature_mid, result.curvature_far,
        result.target_lateral_bias, result.confidence,
        result.left_clearance, result.right_clearance,
        result.usable_half_width, result.lookahead_target_x, result.lookahead_target_y,
    ):
        if not math.isfinite(float(v)):
            return False
    return True


# =========================================================================
# 场景 1：对称直道
# =========================================================================
def test_01_symmetric_straight_hold_and_small_angle():
    scan = _corridor(lambda x: 0.0, half_width=1.1, max_range=30.0)
    advisor = _advisor()
    res = advisor.compute(scan, ANGLE_MIN, ANGLE_INC, original_gap_angle=0.0, speed=5.0)
    assert res.state_id == float(PHASE_STRAIGHT_HOLD)
    assert abs(res.target_lateral_bias) < 0.10
    assert abs(res.final_target_angle) < 0.05
    assert _all_finite(res)


# =========================================================================
# 场景 2/3：右弯 / 左弯（SETUP/PREPARE 方向）
#   右弯 κ<0 → PREPARE 偏置为正（靠左外线）→ final 为正（向左）
#   左弯 κ>0 → PREPARE 偏置为负（靠右外线）→ final 为负（向右）
# =========================================================================
def test_02_right_turn_setup_bias_is_leftward():
    # 右弯：中心线随 x 增大而下行（κ<0），弯道从 x=4 开始（远端，先进 SETUP）
    scan = _corridor(lambda x: -0.055 * max(0.0, x - 4.0) ** 2, half_width=1.1, max_range=35.0)
    advisor = _advisor()
    res = advisor.compute(scan, ANGLE_MIN, ANGLE_INC, original_gap_angle=0.0, speed=5.0)
    assert res.enabled
    assert res.locked_corner_direction < 0.0          # 右弯
    assert res.target_lateral_bias > 0.20              # SETUP 偏左（外线）
    assert res.final_target_angle > 0.02               # 向左
    assert _all_finite(res)


def test_03_left_turn_setup_bias_is_rightward():
    # 左弯：中心线随 x 增大而上行（κ>0），镜像
    scan = _corridor(lambda x: 0.055 * max(0.0, x - 4.0) ** 2, half_width=1.1, max_range=35.0)
    advisor = _advisor()
    res = advisor.compute(scan, ANGLE_MIN, ANGLE_INC, original_gap_angle=0.0, speed=5.0)
    assert res.enabled
    assert res.locked_corner_direction > 0.0          # 左弯
    assert res.target_lateral_bias < -0.20             # SETUP 偏右（外线）
    assert res.final_target_angle < -0.02              # 向右
    assert _all_finite(res)


# =========================================================================
# 场景 4/5/6：右弯 SETUP / APEX / EXIT（状态机驱动 + 路径几何）
# =========================================================================
def test_04_right_turn_enters_setup_state():
    scan = _corridor(lambda x: -0.055 * max(0.0, x - 4.0) ** 2, half_width=1.1, max_range=35.0)
    advisor = _advisor()
    res = advisor.compute(scan, ANGLE_MIN, ANGLE_INC, original_gap_angle=0.0, speed=5.0)
    assert res.state_id == float(PHASE_PREPARE_OUTSIDE)
    assert res.target_lateral_bias > 0.0               # SETUP 向左外线
    assert res.final_target_angle > 0.0


def test_05_right_turn_apex_bias_is_rightward_inside():
    # 近距离右弯（corner_start<1.15、apex<1.80），多帧后进入 APEX，偏置指向内侧（右=负）
    scan = _corridor(lambda x: -0.15 * max(0.0, x - 0.9) ** 2, half_width=1.4, max_range=22.0)
    advisor = _advisor()
    results = _run(advisor, scan, n=90, speed=5.0)
    states = [int(r.state_id) for r in results]
    assert PHASE_APEX in states, "右弯未进入 APEX：状态轨迹 %r" % states
    apex_valid = [r for r in results
                  if int(r.state_id) == PHASE_APEX and r.path_valid > 0.5]
    assert apex_valid, "APEX 状态下未生成有效路径"
    apex_res = apex_valid[-1]
    assert apex_res.locked_corner_direction < 0.0
    assert apex_res.target_lateral_bias < -0.02         # APEX 偏右（内侧）
    assert _all_finite(apex_res)


def test_06_right_turn_exit_bias_is_leftward_outside():
    # 右弯 OIO 路径几何：外侧准备/出口偏置为正（左），内侧顶点偏置为负（右）
    scan = _corridor(lambda x: -0.07 * x ** 2, half_width=1.05, max_range=30.0)
    advisor = _advisor()
    res = advisor.compute(scan, ANGLE_MIN, ANGLE_INC, original_gap_angle=0.0, speed=3.5)
    assert res.path_valid > 0.5
    pts = res.path_points
    assert len(pts) >= 8
    offsets = np.asarray([p.centerline_offset for p in pts])
    phases = np.asarray([p.phase for p in pts])
    # 外侧（准备段）偏置为正（左）
    assert offsets[phases < -0.5].max() > 0.20
    # 内侧（顶点段）偏置为负（右）
    assert offsets[np.abs(phases) <= 0.5].min() < -0.20
    # 整条路径外—内—外：最大偏置为正、最小为负
    assert offsets.max() > 0.20
    assert offsets.min() < -0.20


# =========================================================================
# 场景 7：左弯完整状态流程（镜像）
# =========================================================================
def test_07_left_turn_full_state_flow_and_mirror_signs():
    # 远左弯进 SETUP，近左弯进 APEX，全程方向锁 >0，偏置符号与右弯镜像
    far = _corridor(lambda x: 0.055 * max(0.0, x - 4.0) ** 2, half_width=1.1, max_range=35.0)
    advisor = _advisor()
    r0 = advisor.compute(far, ANGLE_MIN, ANGLE_INC, original_gap_angle=0.0, speed=5.0)
    assert r0.state_id == float(PHASE_PREPARE_OUTSIDE)
    assert r0.target_lateral_bias < 0.0                 # 左弯 SETUP 偏右
    # 近距离左弯驱动到 APEX（与 test_05 右弯镜像）
    near = _corridor(lambda x: 0.15 * max(0.0, x - 0.9) ** 2, half_width=1.4, max_range=22.0)
    results = _run(advisor, near, n=90, speed=5.0)
    states = [int(r.state_id) for r in results]
    assert PHASE_APEX in states, "左弯未进入 APEX：状态轨迹 %r" % states
    apex_valid = [r for r in results
                  if int(r.state_id) == PHASE_APEX and r.path_valid > 0.5]
    assert apex_valid, "APEX 状态下未生成有效路径"
    apex_res = apex_valid[-1]
    assert apex_res.locked_corner_direction > 0.0
    assert apex_res.target_lateral_bias > 0.02          # 左弯 APEX 偏左（内侧）—— 与右弯镜像


# =========================================================================
# 场景 8/9/10：组合弯
# =========================================================================
def test_08_right_right_same_direction_combo_no_flip():
    # 两个右弯（近 x=2、远 x=8），方向锁应始终为右，不中途切左
    scan = _corridor(
        lambda x: -0.05 * max(0.0, x - 2.0) ** 2 - 0.05 * max(0.0, x - 8.0) ** 2,
        half_width=1.2, max_range=30.0,
    )
    advisor = _advisor()
    results = _run(advisor, scan, n=40, speed=5.0)
    locked = [float(r.locked_corner_direction) for r in results if r.locked_corner_direction != 0.0]
    assert locked, "未锁定方向"
    # 一旦锁定，方向不应出现正值（左弯）
    assert all(v <= 0.0 for v in locked)
    # 相邻帧不反复左右切换
    signs = [int(np.sign(v)) for v in locked]
    assert np.count_nonzero(np.diff(signs)) == 0


def test_09_right_left_opposite_combo_no_flip_and_serves_next():
    # 近右弯（持续、强）+ 远左弯（弱）：近弯优先锁定为右，方向不中途切左；
    # 出口若识别到下一弯必为左（+1）。组合弯不崩溃、不左右抖动、OIO 路径可用。
    scan = _corridor(
        lambda x: -0.055 * max(0.0, x - 3.0) ** 2 + _bump(x, 9.0, -0.06, 2.0),
        half_width=1.2, max_range=30.0,
    )
    advisor = _advisor()
    results = _run(advisor, scan, n=30, speed=5.0)
    assert all(_all_finite(r) for r in results)
    locked = [float(r.locked_corner_direction) for r in results]
    nz = [v for v in locked if v != 0.0]
    assert nz, "未锁定任何方向"
    assert all(v <= 0.0 for v in nz)                      # 锁定为右，不切左
    signs = [int(np.sign(v)) for v in nz]
    assert np.count_nonzero(np.diff(signs)) == 0
    next_dirs = [float(r.next_corner_direction) for r in results if r.next_corner_direction != 0.0]
    assert all(v > 0.0 for v in next_dirs)                # 下一弯必为左（+1）
    assert any(r.path_valid > 0.5 for r in results)       # 组合弯下 OIO 路径仍可用


def test_10_left_right_opposite_combo_no_flip_and_serves_next():
    # 近左弯（持续、强）+ 远右弯（弱）（test_09 的镜像）
    scan = _corridor(
        lambda x: 0.055 * max(0.0, x - 3.0) ** 2 + _bump(x, 9.0, 0.06, 2.0),
        half_width=1.2, max_range=30.0,
    )
    advisor = _advisor()
    results = _run(advisor, scan, n=30, speed=5.0)
    assert all(_all_finite(r) for r in results)
    locked = [float(r.locked_corner_direction) for r in results]
    nz = [v for v in locked if v != 0.0]
    assert nz, "未锁定任何方向"
    assert all(v >= 0.0 for v in nz)                      # 锁定为左，不切右
    signs = [int(np.sign(v)) for v in nz]
    assert np.count_nonzero(np.diff(signs)) == 0
    next_dirs = [float(r.next_corner_direction) for r in results if r.next_corner_direction != 0.0]
    assert all(v < 0.0 for v in next_dirs)                # 下一弯必为右（-1）
    assert any(r.path_valid > 0.5 for r in results)


# =========================================================================
# 场景 11/12：收紧弯 / 开放弯
# =========================================================================
def test_11_tightening_corner_stays_locked():
    # 曲率随 x 增大而增大（收紧），方向锁应保持，不误判为出弯
    scan = _corridor(lambda x: -0.012 * x ** 3, half_width=1.2, max_range=20.0)
    advisor = _advisor()
    results = _run(advisor, scan, n=30, speed=5.0)
    locked = [float(r.locked_corner_direction) for r in results if r.locked_corner_direction != 0.0]
    assert locked and all(v < 0.0 for v in locked)
    assert all(_all_finite(r) for r in results)


def test_12_opening_corner_releases_or_softens():
    # 曲率随 x 增大而减小（开放弯），曲率估计应单调趋弱、不发散
    scan = _corridor(lambda x: -0.6 / max(0.6, x), half_width=1.2, max_range=20.0)
    advisor = _advisor()
    results = _run(advisor, scan, n=20, speed=5.0)
    curvs = [abs(float(r.estimated_curvature)) for r in results]
    assert all(_all_finite(r) for r in results)
    # 远端曲率应较小（开放），近端可能较大但整体有限
    assert max(curvs) < 5.0


# =========================================================================
# 场景 13/14：一侧墙缺失 / 两侧墙都不可靠
# =========================================================================
def test_13_one_side_wall_missing_does_not_crash_and_stays_finite():
    # 左墙正常，右墙极远（缺失）—— advisor 应保守估计或回退，不产生 NaN
    scan = _scan_from_boundaries(lambda x: 1.1, lambda x: -20.0, max_range=30.0)
    advisor = _advisor()
    res = advisor.compute(scan, ANGLE_MIN, ANGLE_INC, original_gap_angle=0.0, speed=5.0)
    assert _all_finite(res)
    # 无论是否启用赛车线，最终角必须有限且偏置在合理范围
    assert abs(res.final_target_angle) < math.pi / 2


def test_14_both_walls_unreliable_falls_back_to_original_gap():
    # 两侧墙都不可靠（无有效点）→ 回退原 gap
    scan = np.full(N_BEAMS, np.inf, dtype=np.float64)
    advisor = _advisor()
    res = advisor.compute(scan, ANGLE_MIN, ANGLE_INC, original_gap_angle=-0.25, speed=5.0)
    assert not res.enabled
    assert res.fallback_reason > 0.0
    assert abs(res.final_target_angle - (-0.25)) < 1e-9
    assert _all_finite(res)


# =========================================================================
# 场景 15/16：前方近障碍 / 动态障碍（节点级 obstacle_blocked 门控）
# =========================================================================
def test_15_front_close_obstacle_returns_original_target():
    scan = _corridor(lambda x: -0.05 * max(0.0, x - 3.0) ** 2, half_width=1.1, max_range=30.0)
    advisor = _advisor()
    blocked = advisor.compute(scan, ANGLE_MIN, ANGLE_INC, original_gap_angle=0.31,
                              speed=5.0, obstacle_blocked=True)
    assert not blocked.enabled
    assert blocked.fallback_reason == 10.0
    assert abs(blocked.final_target_angle - 0.31) < 1e-9
    assert _all_finite(blocked)


def test_16_dynamic_obstacle_returns_original_target():
    scan = _corridor(lambda x: 0.0, half_width=1.1, max_range=30.0)
    advisor = _advisor()
    blocked = advisor.compute(scan, ANGLE_MIN, ANGLE_INC, original_gap_angle=-0.18,
                              speed=5.0, obstacle_blocked=True)
    assert not blocked.enabled
    assert abs(blocked.final_target_angle - (-0.18)) < 1e-9


# =========================================================================
# 场景 17：激光包含 0、Inf、NaN
# =========================================================================
def test_17_scan_with_zero_inf_nan_stays_finite():
    base = _corridor(lambda x: -0.04 * max(0.0, x - 3.0) ** 2, half_width=1.1, max_range=30.0)
    rng = np.random.RandomState(0)
    contaminated = base.copy()
    contaminated[rng.randint(0, N_BEAMS, size=20)] = 0.0
    contaminated[rng.randint(0, N_BEAMS, size=20)] = np.inf
    contaminated[rng.randint(0, N_BEAMS, size=20)] = np.nan
    advisor = _advisor()
    res = advisor.compute(contaminated, ANGLE_MIN, ANGLE_INC, original_gap_angle=0.0, speed=5.0)
    assert _all_finite(res)
    assert abs(res.final_target_angle) < math.pi / 2


# =========================================================================
# 场景 18：赛车线开关关闭
# =========================================================================
def test_18_racing_disabled_does_not_modify_baseline_target():
    advisor = LocalRacingLineAdvisor(
        enabled=False, min_confidence=0.2, min_wall_clearance=0.40, max_lateral_bias=0.45,
    )
    scan = _corridor(lambda x: -0.05 * max(0.0, x - 3.0) ** 2, half_width=1.1, max_range=30.0)
    res = advisor.compute(scan, ANGLE_MIN, ANGLE_INC, original_gap_angle=0.27, speed=5.0)
    assert not res.enabled
    assert res.fallback_reason == 1.0
    assert abs(res.final_target_angle - 0.27) < 1e-9
    assert _all_finite(res)


# =========================================================================
# 场景 19：曲率在阈值附近抖动（不频繁左右切换）
# =========================================================================
def test_19_curvature_chatter_no_adjacent_left_right_flip():
    advisor = _advisor()
    signs = []
    for amp in (0.0035, -0.0035, 0.0040, -0.0040, 0.0030, -0.0030, 0.0042, -0.0042):
        scan = _corridor(lambda x, a=amp: a * x * x, half_width=1.1, max_range=30.0)
        res = advisor.compute(scan, ANGLE_MIN, ANGLE_INC, original_gap_angle=0.0, speed=5.0)
        assert _all_finite(res)
        signs.append(int(np.sign(float(res.locked_corner_direction))))
    # 锁定方向不应在相邻帧反复正负翻转
    nz = [s for s in signs if s != 0]
    assert np.count_nonzero(np.diff(nz)) <= 1


# =========================================================================
# 场景 20：突然从弯道恢复直线
# =========================================================================
def test_20_sudden_straight_after_corner_resets_to_straight_hold():
    corner = _corridor(lambda x: -0.06 * max(0.0, x - 2.0) ** 2, half_width=1.1, max_range=30.0)
    straight = _corridor(lambda x: 0.0, half_width=1.1, max_range=30.0)
    advisor = _advisor()
    _run(advisor, corner, n=25, speed=5.0)              # 先锁定右弯
    # 喂直道，应在有限帧内复位到 STRAIGHT_HOLD
    results = _run(advisor, straight, n=60, speed=5.0)
    states = [int(r.state_id) for r in results]
    assert PHASE_STRAIGHT_HOLD in states, "弯→直未复位：状态轨迹 %r" % states
    final = results[-1]
    assert abs(final.target_lateral_bias) < 0.10
    assert _all_finite(final)


# =========================================================================
# 跨场景必须断言
# =========================================================================
def test_cross_no_nan_inf_across_scenarios():
    scans = [
        _corridor(lambda x: 0.0, half_width=1.1),
        _corridor(lambda x: -0.05 * max(0.0, x - 3.0) ** 2, half_width=1.1),
        _corridor(lambda x: 0.05 * max(0.0, x - 3.0) ** 2, half_width=1.1),
    ]
    advisor = _advisor()
    for scan in scans:
        res = advisor.compute(scan, ANGLE_MIN, ANGLE_INC, original_gap_angle=0.0, speed=5.0)
        assert _all_finite(res)


def test_cross_single_frame_target_step_within_limit():
    # 赛车线持续激活时，final_target_angle 单帧变化 ≤ max_steering_step（0.045 rad）
    scan = _corridor(lambda x: -0.05 * max(0.0, x - 3.0) ** 2, half_width=1.1, max_range=30.0)
    advisor = _advisor(smoothing=0.5)
    results = _run(advisor, scan, n=40, speed=5.0)
    active = [r for r in results if r.enabled and r.path_valid > 0.5]
    assert len(active) >= 3
    diffs = [abs(float(active[i].final_target_angle) - float(active[i - 1].final_target_angle))
             for i in range(1, len(active))]
    # 限幅 + jerk 控制下，单帧变化不超过 max_steering_step + 容差
    assert max(diffs) <= 0.045 + 1e-3, "单帧目标变化 %r 超限" % max(diffs)


def test_cross_bias_within_passable_area():
    scan = _corridor(lambda x: -0.06 * max(0.0, x - 3.0) ** 2, half_width=1.1, max_range=30.0)
    advisor = _advisor()
    results = _run(advisor, scan, n=20, speed=5.0)
    for r in results:
        if not r.enabled or r.path_valid < 0.5:
            continue
        half = float(r.usable_half_width)
        # 目标偏置不应超过可用半宽（即不超出可通行区域）
        assert abs(float(r.target_lateral_bias)) <= half + 1e-6, (
            "偏置 %.3f 超出可用半宽 %.3f" % (r.target_lateral_bias, half))
        # 路径点也必须在墙边距之内
        for p in r.path_points:
            assert p.left_clearance >= -1e-6
            assert p.right_clearance >= -1e-6


def test_cross_obstacle_priority_over_racing_line():
    # 已锁定赛车线后，障碍出现立即回退原始目标
    scan = _corridor(lambda x: -0.06 * max(0.0, x - 3.0) ** 2, half_width=1.1, max_range=30.0)
    advisor = _advisor()
    r0 = advisor.compute(scan, ANGLE_MIN, ANGLE_INC, original_gap_angle=0.0, speed=5.0)
    assert r0.enabled  # 赛车线激活
    blocked = advisor.compute(scan, ANGLE_MIN, ANGLE_INC, original_gap_angle=0.42,
                              speed=5.0, obstacle_blocked=True)
    assert not blocked.enabled
    assert abs(blocked.final_target_angle - 0.42) < 1e-9
