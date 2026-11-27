"""进程内状态与试换/确认业务逻辑（带版本号，更新即作废旧试算）。"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .geometry import TransitionSpec
from .solver import SampleAnalysis, solve_samples

BoardSignature = Tuple[Tuple[int, str, Tuple[float, float, float]], ...]


class RetryRequired(Exception):
    """求解期间板库或色样被更新：本次试算不登记，需要重试。"""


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
    board_signature: BoardSignature = ()
    analyses: Dict[str, SampleAnalysis] = field(default_factory=dict)
    lp_calls: int = 0
    reference_trial_id: Optional[int] = None
    reused_witnesses: int = 0
    skipped_pairs: int = 0


def _signature(boards: List[Board]) -> BoardSignature:
    return tuple(
        (b.board_id, b.color_code, (float(b.lab[0]), float(b.lab[1]), float(b.lab[2])))
        for b in boards
    )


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
        # 快照在锁内完成，线性规划在锁外执行：求解期间允许登记板库/色样，
        # 但一旦登记推进了版本号，本次求解结果就不再登记，需调用方重试。
        with self._lock:
            if not 2 <= len(self._boards) <= 16:
                raise ValueError(
                    f"当前板库有 {len(self._boards)} 块板，要求在 2~16 块之间"
                )
            if board_id not in self._boards:
                raise KeyError(f"板库中不存在编号 {board_id} 的色板")
            if not self._samples:
                raise ValueError("尚未登记任何在用色样区间，无法评估试换")

            boards = [
                Board(b.board_id, b.color_code, list(b.lab))
                for b in self.list_boards()
            ]
            samples = {
                s.sample_id: [list(axis) for axis in s.box]
                for s in self._samples.values()
            }
            revision = self._revision
            signature = _signature(boards)
            reference = self._latest_reference_locked(
                board_id, new_lab, new_color_code, signature
            )
            prior_analyses = dict(reference.analyses) if reference else None
            reference_id = reference.trial_id if reference else None

        effective_code = (
            new_color_code
            if new_color_code is not None
            else next(b.color_code for b in boards if b.board_id == board_id)
        )
        result = solve_samples(
            [(b.board_id, b.color_code, tuple(b.lab)) for b in boards],
            samples,
            board_id,
            new_lab,
            effective_code,
            prior_analyses,
        )

        with self._lock:
            if self._revision != revision:
                raise RetryRequired(
                    "求解期间板库或色样有更新，本次试算未登记，请重试"
                )
            trial = Trial(
                trial_id=self._next_trial_id,
                board_id=board_id,
                new_lab=list(new_lab),
                new_color_code=effective_code,
                transitions=result.transitions,
                can_confirm=not result.transitions,
                created_after_revision=self._revision,
                board_signature=signature,
                analyses=result.analyses,
                lp_calls=result.lp_calls,
                reference_trial_id=reference_id,
                reused_witnesses=result.reused_witnesses,
                skipped_pairs=result.skipped_pairs,
            )
            self._next_trial_id += 1
            self._trials[trial.trial_id] = trial
            return trial

    def _latest_reference_locked(
        self,
        board_id: int,
        new_lab: List[float],
        new_color_code: Optional[str],
        signature: BoardSignature,
    ) -> Optional[Trial]:
        """按下述规则找参照试算；不满足则返回 None（本次完整求解）。

        1. 参照必须是最近一次成功登记的试算（登记之后若又有试算，它就不再
           “最近”，也不作参照），允许它已被后续登记标记为 discarded；
        2. 板库必须与当时完全一致（编号、色号、坐标）；
        3. 试换参数必须一致（同一块板、同一新坐标、同一新色号）。
        满足时其逐件判定记录仍成立，可用于色样区间收窄后的增量复用。
        """
        if not self._trials:
            return None
        last = self._trials[max(self._trials)]
        if last.board_signature != signature:
            return None
        if last.board_id != board_id:
            return None
        if [float(x) for x in last.new_lab] != [float(x) for x in new_lab]:
            return None
        effective = (
            new_color_code
            if new_color_code is not None
            else self._boards[board_id].color_code
        )
        if last.new_color_code != effective:
            return None
        return last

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
