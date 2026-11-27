"""区间换号分析的几何核心。

思路（不逐点采样）：
在同一测量坐标系下，对色板 p_i 的“最近板归属区域”有
    ||x - p_i||^2 <= ||x - p_k||^2  (对所有 k != i)
展开平方项后 ||x||^2 消去，得到关于 x 的线性半空间约束：
    2 (p_k - p_i) . x <= ||p_k||^2 - ||p_i||^2
闭区间盒子本身也是线性约束。因此“盒子内是否存在一点，其旧归属为 i、
试换后归属为 j”是一个 3 维线性规划可行域问题，用 scipy.optimize.linprog
（HiGHS）精确判定；可行时取 LP 解作为复核坐标，并按欧氏距离 + 编号小者
平局规则重算最近板进行复核。
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class TransitionSpec:
    old_board_id: int
    new_board_id: int
    old_color_code: str
    new_color_code: str
    witness: List[float]
    verified: bool


@dataclass
class LpCounter:
    """统计线性规划（linprog）实际调用次数，用于对照缓存命中效果。"""

    calls: int = 0

    def tick(self) -> None:
        self.calls += 1


def nearest_board(point: np.ndarray, coords: np.ndarray) -> int:
    """按欧氏距离返回最近板的下标；同距取编号（下标按 board_id 升序）较小者。"""
    d2 = np.sum((coords - point) ** 2, axis=1)
    # np.argmin 已返回首个最小值；调用方保证 coords 按 board_id 升序。
    return int(np.argmin(d2))


def _assignment_constraints(
    target: np.ndarray, coords: np.ndarray, target_idx: int
) -> Tuple[np.ndarray, np.ndarray]:
    """归属区域约束：对所有 k != target，2 (p_k - p_t). x <= ||p_k||^2 - ||p_t||^2。"""
    rows: List[np.ndarray] = []
    rhs: List[float] = []
    for k in range(coords.shape[0]):
        if k == target_idx:
            continue
        rows.append(2.0 * (coords[k] - target))
        rhs.append(float(np.sum(coords[k] ** 2) - np.sum(target**2)))
    if not rows:
        return np.empty((0, 3)), np.empty(0)
    return np.asarray(rows, dtype=float), np.asarray(rhs, dtype=float)


def _box_constraints(box: List[List[float]]) -> Tuple[np.ndarray, np.ndarray]:
    # lo <= x <= hi 统一写成 A x <= b
    rows: List[np.ndarray] = []
    rhs: List[float] = []
    for axis, (lo, hi) in enumerate(box):
        row_hi = np.zeros(3)
        row_hi[axis] = 1.0
        rows.append(row_hi)
        rhs.append(hi)
        row_lo = np.zeros(3)
        row_lo[axis] = -1.0
        rows.append(row_lo)
        rhs.append(-lo)
    return np.asarray(rows, dtype=float), np.asarray(rhs, dtype=float)


def _lp(
    aub: np.ndarray,
    bub: np.ndarray,
    box: List[List[float]],
    counter: Optional[LpCounter],
):
    if counter is not None:
        counter.tick()
    return linprog(
        c=np.zeros(3),
        A_ub=aub,
        b_ub=bub,
        bounds=[(lo, hi) for lo, hi in box],
        method="highs",
    )


def _feasible(
    aub: np.ndarray,
    bub: np.ndarray,
    box: List[List[float]],
    counter: Optional[LpCounter] = None,
) -> Optional[np.ndarray]:
    """求线性规划可行点；不可行返回 None。"""
    if aub.size == 0:
        a_box, b_box = _box_constraints(box)
        aub, bub = a_box, b_box
    else:
        a_box, b_box = _box_constraints(box)
        aub = np.vstack([aub, a_box])
        bub = np.concatenate([bub, b_box])
    res = _lp(aub=aub, bub=bub, box=box, counter=counter)
    if res.status == 0 and res.x is not None:
        return res.x
    if res.status == 2:
        return None
    # 其它状态（数值问题等）保守当作不可行并向上抛出标记
    raise RuntimeError(f"linprog 异常状态 {res.status}: {res.message}")


def _strict_feasible_voronoi(
    a_vor: np.ndarray,
    b_vor: np.ndarray,
    box: List[List[float]],
    tol: float = 1e-9,
    counter: Optional[LpCounter] = None,
) -> Optional[np.ndarray]:
    """求归属约束的严格内点。

    每条归属半空间 A_r x <= b_r 收紧为 A_r x <= b_r - eps_r，其中
    eps_r = tol * max(1, |b_r|) 按约束自身尺度归一；盒子约束保持闭区间
    不变。返回的点对每个归属约束都有严格正余量，从而绕开等距平局面，
    与“同距取编号较小者”的规则保持一致；严格不可行说明该归属组合只能
    出现在平局面上，按规则实际不可能发生。
    """
    if a_vor.size == 0:
        # 单块板的退化情形：取盒子任一点即可
        return np.array([0.5 * (lo + hi) for lo, hi in box], dtype=float)
    eps_r = tol * np.maximum(1.0, np.abs(b_vor))
    a_box, b_box = _box_constraints(box)
    aub = np.vstack([a_vor, a_box])
    bub = np.concatenate([b_vor - eps_r, b_box])
    res = _lp(aub=aub, bub=bub, box=box, counter=counter)
    if res.status == 0 and res.x is not None:
        return res.x
    if res.status == 2:
        return None
    raise RuntimeError(f"严格可行 LP 异常状态 {res.status}: {res.message}")


@dataclass(frozen=True)
class PairCheck:
    """一对 (旧板 i, 新板 j) 在某个盒子内的判定结果。

    feasible=False 表示该组合在盒内没有严格内点（实际不可能发生）。
    可行时 witness 为复核坐标；color_changed 表示这一对是否构成色号变化。
    """

    feasible: bool
    color_changed: bool
    old_board_id: int
    new_board_id: int
    old_color_code: str
    new_color_code: str
    witness: Optional[List[float]] = None
    proven_infeasible: bool = False


def _centralize(
    point: np.ndarray,
    a_vor: np.ndarray,
    b_vor: np.ndarray,
    box: List[List[float]],
    tol: float = 1e-9,
) -> np.ndarray:
    """把严格内点尽量移向盒子中心（不额外调用线性规划）。

    复核坐标越靠近区间内部，后续收窄区间时越可能仍然落在新区间里，
    从而直接复用。移动量按每条严格约束的剩余余量解析求出，保持所有
    归属约束仍有严格正余量；超出盒子的部分截断在盒内。
    """
    center = np.array([0.5 * (lo + hi) for lo, hi in box], dtype=float)
    direction = center - point
    if not np.any(direction):
        return point
    t = 1.0
    if a_vor.size:
        eps = tol * np.maximum(1.0, np.abs(b_vor))
        slack = (b_vor - eps) - a_vor @ point
        ad = a_vor @ direction
        increasing = ad > 0
        if np.any(increasing):
            t = min(t, float(np.min(slack[increasing] / ad[increasing])))
    for k in range(3):
        if direction[k] > 0:
            t = min(t, (box[k][1] - point[k]) / direction[k])
        elif direction[k] < 0:
            t = min(t, (box[k][0] - point[k]) / direction[k])
    t = max(0.0, min(1.0, t))
    if t <= 0:
        return point
    return point + t * direction


def check_pair(
    i: int,
    j: int,
    box: List[List[float]],
    old_coords: np.ndarray,
    old_ids: List[int],
    old_codes: List[str],
    new_coords: np.ndarray,
    new_ids: List[int],
    new_codes: List[str],
    counter: Optional[LpCounter] = None,
) -> PairCheck:
    """判定盒内是否存在旧归属 i、新归属 j 的点，并给出区间内复核坐标。"""
    color_changed = old_codes[i] != new_codes[j]
    base = PairCheck(
        feasible=False,
        color_changed=color_changed,
        old_board_id=old_ids[i],
        new_board_id=new_ids[j],
        old_color_code=old_codes[i],
        new_color_code=new_codes[j],
    )
    if i == j and not color_changed:
        return base  # 同板且色号未变，不构成换号

    box_a, box_b = _box_constraints(box)
    a_old, b_old = _assignment_constraints(old_coords[i], old_coords, i)
    a_new, b_new = _assignment_constraints(new_coords[j], new_coords, j)
    a_vor = np.vstack([x for x in (a_old, a_new) if x.size])
    b_vor = np.concatenate([x for x in (b_old, b_new) if x.size])

    # 先求普通可行点快速排除空区域，再求严格内点处理等距平局
    aub = np.vstack([a_vor, box_a]) if a_vor.size else box_a
    bub = np.concatenate([b_vor, box_b]) if b_vor.size else box_b
    if _feasible(aub, bub, box, counter) is None:
        # 线性规划证明盒内无解：该组合在任何更小的盒内也无解
        return replace(base, proven_infeasible=True)

    point = _strict_feasible_voronoi(a_vor, b_vor, box, counter=counter)
    if point is None:
        # 仅在等距平局面上“可行”，与编号小者平局规则矛盾，实际不发生；
        # 可行域无内点，更小的盒同样无内点，可视为已证明
        return replace(base, proven_infeasible=True)

    old_pick = nearest_board(point, old_coords)
    new_pick = nearest_board(point, new_coords)
    if not (old_pick == i and new_pick == j):
        # 数值边界上的偶发偏差，保守跳过该组合；未证明不可行，不标记
        return base

    raw_witness = [
        float(min(max(point[k], box[k][0]), box[k][1])) for k in range(3)
    ]
    centered = _centralize(point, a_vor, b_vor, box)
    witness = [float(min(max(centered[k], box[k][0]), box[k][1])) for k in range(3)]
    if (
        nearest_board(np.asarray(witness), old_coords) != i
        or nearest_board(np.asarray(witness), new_coords) != j
    ):
        # 居中后落到平局面：退回未居中的内点
        witness = raw_witness
    return PairCheck(
        feasible=True,
        color_changed=color_changed,
        old_board_id=old_ids[i],
        new_board_id=new_ids[j],
        old_color_code=old_codes[i],
        new_color_code=new_codes[j],
        witness=witness,
    )


def analyze_box(
    box: List[List[float]],
    old_coords: np.ndarray,
    old_ids: List[int],
    old_codes: List[str],
    new_coords: np.ndarray,
    new_ids: List[int],
    new_codes: List[str],
    counter: Optional[LpCounter] = None,
) -> List[TransitionSpec]:
    """枚举闭区间内所有可能的 (旧板 -> 新板) 归属变化，仅保留色号不同的变化。

    coords/ids/codes 的下标一一对应，且 ids 已按 board_id 升序排列。
    """
    seen: Dict[Tuple[str, str], TransitionSpec] = {}
    n = old_coords.shape[0]

    for i in range(n):
        for j in range(n):
            check = check_pair(
                i,
                j,
                box,
                old_coords,
                old_ids,
                old_codes,
                new_coords,
                new_ids,
                new_codes,
                counter,
            )
            if not (check.feasible and check.color_changed):
                continue
            key = (check.old_color_code, check.new_color_code)
            if key not in seen:
                seen[key] = TransitionSpec(
                    old_board_id=check.old_board_id,
                    new_board_id=check.new_board_id,
                    old_color_code=check.old_color_code,
                    new_color_code=check.new_color_code,
                    witness=list(check.witness or []),
                    verified=True,
                )

    return list(seen.values())
