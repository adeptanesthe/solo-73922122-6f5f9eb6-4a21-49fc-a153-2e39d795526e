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

from dataclasses import dataclass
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


def _feasible(
    aub: np.ndarray, bub: np.ndarray, box: List[List[float]]
) -> Optional[np.ndarray]:
    """求线性规划可行点；不可行返回 None。"""
    if aub.size == 0:
        a_box, b_box = _box_constraints(box)
        aub, bub = a_box, b_box
    else:
        a_box, b_box = _box_constraints(box)
        aub = np.vstack([aub, a_box])
        bub = np.concatenate([bub, b_box])
    res = linprog(
        c=np.zeros(3),
        A_ub=aub,
        b_ub=bub,
        bounds=[(lo, hi) for lo, hi in box],
        method="highs",
    )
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
    res = linprog(
        c=np.zeros(3),
        A_ub=aub,
        b_ub=bub,
        bounds=[(lo, hi) for lo, hi in box],
        method="highs",
    )
    if res.status == 0 and res.x is not None:
        return res.x
    if res.status == 2:
        return None
    raise RuntimeError(f"严格可行 LP 异常状态 {res.status}: {res.message}")


def analyze_box(
    box: List[List[float]],
    old_coords: np.ndarray,
    old_ids: List[int],
    old_codes: List[str],
    new_coords: np.ndarray,
    new_ids: List[int],
    new_codes: List[str],
) -> List[TransitionSpec]:
    """枚举闭区间内所有可能的 (旧板 -> 新板) 归属变化，仅保留色号不同的变化。

    coords/ids/codes 的下标一一对应，且 ids 已按 board_id 升序排列。
    """
    box_a, box_b = _box_constraints(box)

    seen: Dict[Tuple[str, str], TransitionSpec] = {}
    n = old_coords.shape[0]

    old_regions = [
        _assignment_constraints(old_coords[i], old_coords, i) for i in range(n)
    ]
    new_regions = [
        _assignment_constraints(new_coords[j], new_coords, j) for j in range(n)
    ]

    for i in range(n):
        a_old, b_old = old_regions[i]
        for j in range(n):
            if i == j and old_codes[i] == new_codes[j]:
                continue  # 同板且色号未变，不构成换号
            a_new, b_new = new_regions[j]
            a_vor = np.vstack([x for x in (a_old, a_new) if x.size])
            b_vor = np.concatenate([x for x in (b_old, b_new) if x.size])

            # 先求普通可行点快速排除空区域，再求严格内点处理等距平局
            aub = np.vstack([a_vor, box_a]) if a_vor.size else box_a
            bub = (
                np.concatenate([b_vor, box_b]) if b_vor.size else box_b
            )
            if _feasible(aub, bub, box) is None:
                continue

            point = _strict_feasible_voronoi(a_vor, b_vor, box)
            if point is None:
                # 仅在等距平局面上“可行”，与编号小者平局规则矛盾，实际不发生
                continue

            old_pick = nearest_board(point, old_coords)
            new_pick = nearest_board(point, new_coords)
            if not (old_pick == i and new_pick == j):
                # 数值边界上的偶发偏差，保守跳过该组合
                continue

            if old_codes[i] == new_codes[j]:
                continue  # 板变了但色号相同，不属于色号变化

            key = (old_codes[i], new_codes[j])
            if key not in seen:
                # 夹回盒子，消除求解器数值漂移
                witness = [
                    float(min(max(point[k], box[k][0]), box[k][1])) for k in range(3)
                ]
                seen[key] = TransitionSpec(
                    old_board_id=old_ids[i],
                    new_board_id=new_ids[j],
                    old_color_code=old_codes[i],
                    new_color_code=new_codes[j],
                    witness=witness,
                    verified=True,
                )

    return list(seen.values())
