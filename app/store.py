"""进程内状态与试换/确认业务逻辑（带版本号，更新即作废旧试算）。"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .geometry import TransitionSpec, analyze_box


@dataclass
class Board:
    board_id: int
    color_code: str
    lab: List[float]


@dataclass
class Sample:
    sample_id: str
    box: List[List[float]]  # [[Llo,Lhi],[alo,ahi],[blo,bhi]]


@dataclass
class Trial:
    trial_id: int
    board_id: int
    new_lab: List[float]
    new_color_code: str
    transitions: List[TransitionSpec]
    can_confirm: bool
    created_after_revision: int
    status: str = "active"  # active / confirmed(=applied) / discarded


class Store:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._boards: Dict[int, Board] = {}
        self._samples: Dict[str, Sample] = {}
        self._trials: Dict[int, Trial] = {}
        self._revision = 0
        self._next_trial_id = 1

    # ---------- 基础查询 ----------
    @property
    def revision(self) -> int:
        return self._revision

    def list_boards(self) -> List[Board]:
        with self._lock:
            return [self._boards[k] for k in sorted(self._boards)]

    def list_samples(self) -> List[Sample]:
        with self._lock:
            return list(self._samples.values())

    def get_trial(self, trial_id: int) -> Optional[Trial]:
        with self._lock:
            return self._trials.get(trial_id)

    def list_trials(self) -> List[Trial]:
        with self._lock:
            return [self._trials[k] for k in sorted(self._trials)]

    # ---------- 板库 / 区间登记（更新即作废旧试算） ----------
    def replace_boards(self, boards: List[Board]) -> None:
        with self._lock:
            self._boards = {b.board_id: b for b in boards}
            self._bump_revision_locked()

    def upsert_board(self, board: Board) -> None:
        with self._lock:
            self._boards[board.board_id] = board
            self._bump_revision_locked()

    def delete_board(self, board_id: int) -> bool:
        with self._lock:
            if board_id not in self._boards:
                return False
            del self._boards[board_id]
            self._bump_revision_locked()
            return True

    def replace_samples(self, samples: List[Sample]) -> None:
        with self._lock:
            self._samples = {s.sample_id: s for s in samples}
            self._bump_revision_locked()

    def upsert_sample(self, sample: Sample) -> None:
        with self._lock:
            self._samples[sample.sample_id] = sample
            self._bump_revision_locked()

    def delete_sample(self, sample_id: str) -> bool:
        with self._lock:
            if sample_id not in self._samples:
                return False
            del self._samples[sample_id]
            self._bump_revision_locked()
            return True

    def _bump_revision_locked(self) -> None:
        self._revision += 1
        for t in self._trials.values():
            if t.status == "active":
                t.status = "discarded"

    # ---------- 试换 ----------
    def create_trial(
        self, board_id: int, new_lab: List[float], new_color_code: Optional[str]
    ) -> Trial:
        with self._lock:
            if not 2 <= len(self._boards) <= 16:
                raise ValueError(
                    f"当前板库有 {len(self._boards)} 块板，要求在 2~16 块之间"
                )
            if board_id not in self._boards:
                raise KeyError(f"板库中不存在编号 {board_id} 的色板")
            if not self._samples:
                raise ValueError("尚未登记任何在用色样区间，无法评估试换")

            ordered_ids = sorted(self._boards)
            old_coords = np.array(
                [self._boards[i].lab for i in ordered_ids], dtype=float
            )
            old_codes = [self._boards[i].color_code for i in ordered_ids]

            new_boards = {
                i: Board(
                    board_id=i,
                    color_code=(
                        new_color_code
                        if new_color_code is not None
                        else self._boards[i].color_code
                    ),
                    lab=list(new_lab) if i == board_id else list(self._boards[i].lab),
                )
                for i in ordered_ids
            }
            new_coords = np.array(
                [new_boards[i].lab for i in ordered_ids], dtype=float
            )
            new_codes = [new_boards[i].color_code for i in ordered_ids]

            all_transitions: List[TransitionSpec] = []
            for sample in self._samples.values():
                all_transitions.extend(
                    analyze_box(
                        sample.box,
                        old_coords,
                        ordered_ids,
                        old_codes,
                        new_coords,
                        ordered_ids,
                        new_codes,
                    )
                )

            # 跨色样去重：同一 (旧色号, 新色号) 只保留一个复核坐标
            dedup: Dict[tuple, TransitionSpec] = {}
            for tr in all_transitions:
                key = (tr.old_color_code, tr.new_color_code)
                if key not in dedup:
                    dedup[key] = tr
            transitions = sorted(
                dedup.values(), key=lambda t: (t.old_color_code, t.new_color_code)
            )

            trial = Trial(
                trial_id=self._next_trial_id,
                board_id=board_id,
                new_lab=list(new_lab),
                new_color_code=new_boards[board_id].color_code,
                transitions=transitions,
                can_confirm=not transitions,
                created_after_revision=self._revision,
            )
            self._next_trial_id += 1
            self._trials[trial.trial_id] = trial
            return trial

    # ---------- 确认 ----------
    def confirm_trial(self, trial_id: int) -> Trial:
        with self._lock:
            trial = self._trials.get(trial_id)
            if trial is None:
                raise KeyError(f"试算 {trial_id} 不存在")
            if trial.status != "active":
                raise ValueError(
                    f"试算 {trial_id} 已失效（status={trial.status}）："
                    "区间或板库更新后旧试算作废，请重新试换"
                )
            if trial.created_after_revision != self._revision:
                trial.status = "discarded"
                raise ValueError(
                    f"试算 {trial_id} 基于旧版本 r{trial.created_after_revision}，"
                    f"当前为 r{self._revision}，旧试算已作废"
                )
            if not trial.can_confirm:
                # 确认失败：沿用现用板库，不做任何修改
                raise ValueError(
                    "确认失败：区间内存在色号变化，系统继续沿用现用板库"
                )

            board = self._boards[trial.board_id]
            board.lab = list(trial.new_lab)
            board.color_code = trial.new_color_code
            trial.status = "applied"
            self._bump_revision_locked()
            # applied 的试算保持 applied 标记，不被 bump 改回 discarded
            trial.status = "applied"
            return trial
