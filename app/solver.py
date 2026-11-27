"""试换求解：完整求解 + 基于上一次试算的区间收窄增量复用。

收窄场景的单调性依据：
- 盒子只会变小，旧盒内“不可行”的组合在新盒内更不可行，可直接跳过；
- 旧盒内可行且复核坐标仍落在新盒内时，坐标对同一板库、同一试换参数依然
  有效，可直接复用；
- 只有旧复核坐标落在新盒外的色号对，才需要在新盒上重新做线性规划。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .geometry import (
    LpCounter,
    PairCheck,
    TransitionSpec,
    check_pair,
    nearest_board,
)

BoardSpec = Tuple[int, str, Tuple[float, float, float]]
Box = Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]


@dataclass
class SampleAnalysis:
    """一件色样在某次试算中的完整判定记录，供后续收窄复用。"""

    box: Box
    # 键为 (old_board_id, new_board_id)，覆盖板库所有有序板对
    checks: Dict[Tuple[int, int], PairCheck] = field(default_factory=dict)


@dataclass
class SolveResult:
    transitions: List[TransitionSpec]
    analyses: Dict[str, SampleAnalysis]
    lp_calls: int
    reused_witnesses: int = 0
    skipped_pairs: int = 0


def _as_box(box: Sequence[Sequence[float]]) -> Box:
    return tuple((float(axis[0]), float(axis[1])) for axis in box)


def _in_box(point: Sequence[float], box: Box) -> bool:
    return all(box[k][0] <= point[k] <= box[k][1] for k in range(3))


def box_contained(inner: Sequence[Sequence[float]], outer: Sequence[Sequence[float]]) -> bool:
    """inner 是否完全包含于 outer（逐轴闭区间比较）。"""
    return all(
        float(inner[k][0]) >= float(outer[k][0])
        and float(inner[k][1]) <= float(outer[k][1])
        for k in range(3)
    )


def _base_check(
    i: int,
    j: int,
    old_ids: Sequence[int],
    old_codes: Sequence[str],
    new_ids: Sequence[int],
    new_codes: Sequence[str],
    feasible: bool = False,
) -> PairCheck:
    return PairCheck(
        feasible=feasible,
        color_changed=old_codes[i] != new_codes[j],
        old_board_id=old_ids[i],
        new_board_id=new_ids[j],
        old_color_code=old_codes[i],
        new_color_code=new_codes[j],
    )


def _to_spec(check: PairCheck) -> TransitionSpec:
    assert check.witness is not None
    return TransitionSpec(
        old_board_id=check.old_board_id,
        new_board_id=check.new_board_id,
        old_color_code=check.old_color_code,
        new_color_code=check.new_color_code,
        witness=list(check.witness),
        verified=True,
    )


def _witness_matches(
    witness: Sequence[float],
    i: int,
    j: int,
    old_coords: np.ndarray,
    new_coords: np.ndarray,
) -> bool:
    point = np.asarray(witness, dtype=float)
    return nearest_board(point, old_coords) == i and nearest_board(point, new_coords) == j


def _analyze_full(
    box: Box,
    old_coords: np.ndarray,
    old_ids: List[int],
    old_codes: List[str],
    new_coords: np.ndarray,
    new_ids: List[int],
    new_codes: List[str],
    counter: LpCounter,
) -> Tuple[List[TransitionSpec], Dict[Tuple[int, int], PairCheck]]:
    """按现有规则完整求解一件色样。"""
    n = len(old_ids)
    checks: Dict[Tuple[int, int], PairCheck] = {}
    specs: List[TransitionSpec] = []
    for i in range(n):
        for j in range(n):
            check = check_pair(
                i,
                j,
                list(map(list, box)),
                old_coords,
                old_ids,
                old_codes,
                new_coords,
                new_ids,
                new_codes,
                counter,
            )
            checks[(old_ids[i], new_ids[j])] = check
            if check.feasible and check.color_changed:
                specs.append(_to_spec(check))
    return specs, checks


def _analyze_incremental(
    box: Box,
    prior: SampleAnalysis,
    old_coords: np.ndarray,
    old_ids: List[int],
    old_codes: List[str],
    new_coords: np.ndarray,
    new_ids: List[int],
    new_codes: List[str],
    counter: LpCounter,
) -> Tuple[List[TransitionSpec], Dict[Tuple[int, int], PairCheck], int, int]:
    """在“新盒包含于旧盒”的前提下复用旧判定。

    返回 (换号列表, 判定记录, 复用复核坐标数, 跳过板对数)。
    """
    n = len(old_ids)
    checks: Dict[Tuple[int, int], PairCheck] = {}
    specs: List[TransitionSpec] = []
    reused = 0
    skipped = 0

    for i in range(n):
        for j in range(n):
            key = (old_ids[i], new_ids[j])
            color_changed = old_codes[i] != new_codes[j]
            if i == j and not color_changed:
                checks[key] = _base_check(i, j, old_ids, old_codes, new_ids, new_codes)
                continue

            prior_check = prior.checks.get(key)
            if prior_check is None:
                # 缺少旧记录（理论上收窄比较时不会发生）：按完整规则补算
                check = check_pair(
                    i,
                    j,
                    list(map(list, box)),
                    old_coords,
                    old_ids,
                    old_codes,
                    new_coords,
                    new_ids,
                    new_codes,
                    counter,
                )
                checks[key] = check
                if check.feasible and check.color_changed:
                    specs.append(_to_spec(check))
                continue

            if not prior_check.feasible and prior_check.proven_infeasible:
                # 旧盒内已证明不可行：新盒更小，必然仍不可行，直接跳过
                checks[key] = prior_check
                skipped += 1
                continue

            if (
                prior_check.feasible
                and prior_check.witness is not None
                and _in_box(prior_check.witness, box)
                and _witness_matches(
                    prior_check.witness, i, j, old_coords, new_coords
                )
            ):
                # 复核坐标仍在新区间内，直接沿用
                checks[key] = prior_check
                if color_changed:
                    reused += 1
                    specs.append(_to_spec(prior_check))
                else:
                    skipped += 1
                continue

            if not color_changed:
                # 失去复核坐标但不构成色号变化：无需重新做线性规划
                checks[key] = _base_check(
                    i, j, old_ids, old_codes, new_ids, new_codes, feasible=True
                )
                skipped += 1
                continue

            check = check_pair(
                i,
                j,
                list(map(list, box)),
                old_coords,
                old_ids,
                old_codes,
                new_coords,
                new_ids,
                new_codes,
                counter,
            )
            checks[key] = check
            if check.feasible and check.color_changed:
                specs.append(_to_spec(check))

    return specs, checks, reused, skipped


def solve_samples(
    boards: Sequence[BoardSpec],
    samples: Mapping[str, Sequence[Sequence[float]]],
    board_id: int,
    new_lab: Sequence[float],
    new_color_code: Optional[str],
    prior_analyses: Optional[Mapping[str, SampleAnalysis]] = None,
) -> SolveResult:
    """求解试换；prior_analyses 非空时对收窄的色样走增量复用。"""
    ordered = sorted(boards, key=lambda b: b[0])
    old_ids = [b[0] for b in ordered]
    old_codes = [b[1] for b in ordered]
    old_coords = np.asarray([b[2] for b in ordered], dtype=float)

    target = old_ids.index(board_id)
    new_coords = old_coords.copy()
    new_coords[target] = np.asarray(new_lab, dtype=float)
    new_ids = list(old_ids)
    new_codes = list(old_codes)
    new_codes[target] = (
        new_color_code if new_color_code is not None else old_codes[target]
    )

    counter = LpCounter()
    analyses: Dict[str, SampleAnalysis] = {}
    collected: List[TransitionSpec] = []
    reused_total = 0
    skipped_total = 0

    for sample_id, raw_box in samples.items():
        box = _as_box(raw_box)
        prior = prior_analyses.get(sample_id) if prior_analyses else None
        if prior is not None and box_contained(box, prior.box):
            specs, checks, reused, skipped = _analyze_incremental(
                box,
                prior,
                old_coords,
                old_ids,
                old_codes,
                new_coords,
                new_ids,
                new_codes,
                counter,
            )
            reused_total += reused
            skipped_total += skipped
        else:
            # 新区间未被旧区间包含（或新色样）：完整求解
            specs, checks = _analyze_full(
                box,
                old_coords,
                old_ids,
                old_codes,
                new_coords,
                new_ids,
                new_codes,
                counter,
            )
        analyses[sample_id] = SampleAnalysis(box=box, checks=checks)
        # 复核坐标必须落在该色样当前区间内
        for spec in specs:
            if _in_box(spec.witness, box):
                collected.append(spec)

    # 跨色样去重：同一 (旧色号, 新色号) 只保留一个落在当前区间内的复核坐标
    dedup: Dict[Tuple[str, str], TransitionSpec] = {}
    for spec in collected:
        key = (spec.old_color_code, spec.new_color_code)
        if key not in dedup:
            dedup[key] = spec
    transitions = sorted(
        dedup.values(), key=lambda t: (t.old_color_code, t.new_color_code)
    )

    return SolveResult(
        transitions=transitions,
        analyses=analyses,
        lp_calls=counter.calls,
        reused_witnesses=reused_total,
        skipped_pairs=skipped_total,
    )
