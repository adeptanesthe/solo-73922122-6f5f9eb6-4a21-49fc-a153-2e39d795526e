"""Pydantic models for the glaze color-board replacement API."""
from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class BoardIn(BaseModel):
    """一块参考色板的登记信息。"""

    board_id: int = Field(..., ge=1, description="色板编号（正整数，同距时编号小者胜）")
    color_code: str = Field(..., min_length=1, description="色号")
    lab: List[float] = Field(
        ...,
        min_length=3,
        max_length=3,
        description="Lab 坐标 [L, a, b]，与色样区间同一测量坐标系",
    )

    @field_validator("color_code")
    @classmethod
    def _strip_code(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("color_code 不能为空")
        return v

    @field_validator("lab")
    @classmethod
    def _finite(cls, v: List[float]) -> List[float]:
        if any(not (x == x) or x in (float("inf"), float("-inf")) for x in v):
            raise ValueError("lab 必须是有限数值")
        return v


class SampleIntervalIn(BaseModel):
    """一件在用色样的 Lab 三轴闭区间。"""

    sample_id: str = Field(..., min_length=1, description="在用色样编号")
    L: List[float] = Field(..., min_length=2, max_length=2, description="L 轴闭区间 [下界, 上界]")
    a: List[float] = Field(..., min_length=2, max_length=2, description="a 轴闭区间 [下界, 上界]")
    b: List[float] = Field(..., min_length=2, max_length=2, description="b 轴闭区间 [下界, 上界]")

    @model_validator(mode="after")
    def _check_bounds(self) -> "SampleIntervalIn":
        for axis in ("L", "a", "b"):
            lo, hi = getattr(self, axis)
            if not (lo == lo and hi == hi and lo not in (float("inf"), float("-inf"))):
                raise ValueError(f"{axis} 轴区间必须是有限数值")
            if lo > hi:
                raise ValueError(f"{axis} 轴区间下界不得大于上界")
        self.sample_id = self.sample_id.strip()
        if not self.sample_id:
            raise ValueError("sample_id 不能为空")
        return self

    def as_box(self) -> List[List[float]]:
        return [self.L, self.a, self.b]


class TrialRequest(BaseModel):
    """试换请求：只改一块板的坐标。"""

    board_id: int = Field(..., ge=1, description="被更换的色板编号")
    new_lab: List[float] = Field(
        ..., min_length=3, max_length=3, description="更换后的新 Lab 坐标"
    )
    new_color_code: Optional[str] = Field(
        default=None,
        description="新色号；不填则沿用原板色号。换板仅改坐标，色号一般保持不变",
    )

    @field_validator("new_lab")
    @classmethod
    def _finite(cls, v: List[float]) -> List[float]:
        if any(not (x == x) or x in (float("inf"), float("-inf")) for x in v):
            raise ValueError("new_lab 必须是有限数值")
        return v


class Transition(BaseModel):
    """一次可能发生的旧色号 -> 新色号变化，附复核坐标。"""

    old_color_code: str
    new_color_code: str
    old_board_id: int
    new_board_id: int
    witness: List[float] = Field(..., description="区间内的一个复核坐标（Lab）")
    verified: bool = Field(
        ..., description="复核坐标按欧氏距离重算的最近板是否分别等于旧板/新板"
    )


class TrialResult(BaseModel):
    trial_id: int
    board_id: int
    new_lab: List[float]
    new_color_code: str
    transitions: List[Transition]
    can_confirm: bool = Field(..., description="整个闭区间都不会换号才为 true")
    status: str = Field(..., description="active / confirmed / applied / discarded")
    created_after_revision: int
    reference_trial_id: Optional[int] = Field(
        None,
        description="本次试算参照的最近一次成功登记试算；无参照时为 null（完整求解）",
    )
    lp_calls: int = Field(..., description="本次求解实际调用线性规划的次数")
    reused_witnesses: int = Field(
        0, description="直接沿用上次复核坐标的色号变化板对数（仅区间收窄时）"
    )
    skipped_pairs: int = Field(
        0,
        description="依据上次试算直接跳过、未调用线性规划的板对数（仅区间收窄时）",
    )


class ConfirmResponse(BaseModel):
    trial_id: int
    applied: bool
    can_confirm: bool
    message: str
    active_board_revision: int
