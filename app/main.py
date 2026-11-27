"""釉面质检标准色板换板 API（FastAPI）。"""
from __future__ import annotations

from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from .models import (
    BoardIn,
    ConfirmResponse,
    SampleIntervalIn,
    Transition,
    TrialRequest,
    TrialResult,
)
from .store import Board, RetryRequired, Sample, Store

app = FastAPI(
    title="釉面质检标准色板换板 API",
    version="1.1.0",
    description=(
        "登记 2~16 块参考色板与在用色样 Lab 闭区间；试换只改一块板坐标，"
        "用线性规划枚举区间内所有可能的色号变化（不逐点采样）；"
        "整个区间都不会换号才可确认换板。"
    ),
)
store = Store()


def _board_out(b: Board) -> dict:
    return {"board_id": b.board_id, "color_code": b.color_code, "lab": b.lab}


def _sample_out(s: Sample) -> dict:
    return {"sample_id": s.sample_id, "L": s.box[0], "a": s.box[1], "b": s.box[2]}


def _trial_out(t) -> TrialResult:
    return TrialResult(
        trial_id=t.trial_id,
        board_id=t.board_id,
        new_lab=t.new_lab,
        new_color_code=t.new_color_code,
        transitions=[
            Transition(
                old_color_code=tr.old_color_code,
                new_color_code=tr.new_color_code,
                old_board_id=tr.old_board_id,
                new_board_id=tr.new_board_id,
                witness=tr.witness,
                verified=tr.verified,
            )
            for tr in t.transitions
        ],
        can_confirm=t.can_confirm,
        status=t.status,
        created_after_revision=t.created_after_revision,
        reference_trial_id=t.reference_trial_id,
        lp_calls=t.lp_calls,
        reused_witnesses=t.reused_witnesses,
        skipped_pairs=t.skipped_pairs,
    )


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "revision": store.revision}


# ---------- 色板管理 ----------
@app.get("/boards", response_model=List[dict])
def list_boards() -> List[dict]:
    return [_board_out(b) for b in store.list_boards()]


@app.put("/boards", response_model=List[dict])
def replace_all_boards(payload: List[BoardIn]) -> List[dict]:
    """整库登记/替换色板（2~16 块，编号唯一）。更新后旧试算全部作废。"""
    if not 2 <= len(payload) <= 16:
        raise HTTPException(422, "参考色板数量必须在 2~16 块之间")
    ids = [p.board_id for p in payload]
    if len(set(ids)) != len(ids):
        raise HTTPException(422, "色板编号不得重复")
    boards = [Board(p.board_id, p.color_code, list(p.lab)) for p in payload]
    store.replace_boards(boards)
    return [_board_out(b) for b in store.list_boards()]


@app.post("/boards", response_model=dict, status_code=201)
def upsert_board(payload: BoardIn) -> dict:
    """新增或更新单块色板。更新后旧试算全部作废。"""
    existing = {b.board_id for b in store.list_boards()}
    if payload.board_id not in existing and len(existing) >= 16:
        raise HTTPException(422, "参考色板最多 16 块")
    store.upsert_board(Board(payload.board_id, payload.color_code, list(payload.lab)))
    board = next(b for b in store.list_boards() if b.board_id == payload.board_id)
    return _board_out(board)


@app.delete("/boards/{board_id}", status_code=204)
def delete_board(board_id: int) -> JSONResponse:
    existing = {b.board_id for b in store.list_boards()}
    if board_id not in existing:
        raise HTTPException(404, f"色板 {board_id} 不存在")
    if len(existing) <= 2:
        raise HTTPException(422, "至少保留 2 块参考色板")
    store.delete_board(board_id)
    return JSONResponse(status_code=204, content=None)


# ---------- 色样区间管理 ----------
@app.get("/samples", response_model=List[dict])
def list_samples() -> List[dict]:
    return [_sample_out(s) for s in store.list_samples()]


@app.put("/samples", response_model=List[dict])
def replace_all_samples(payload: List[SampleIntervalIn]) -> List[dict]:
    ids = [p.sample_id for p in payload]
    if len(set(ids)) != len(ids):
        raise HTTPException(422, "色样编号不得重复")
    samples = [Sample(p.sample_id, p.as_box()) for p in payload]
    # 先整体替换再保证状态一致：直接走底层批量
    store.replace_samples(samples)
    return [_sample_out(s) for s in store.list_samples()]


@app.post("/samples", response_model=dict, status_code=201)
def upsert_sample(payload: SampleIntervalIn) -> dict:
    store.upsert_sample(Sample(payload.sample_id, payload.as_box()))
    return _sample_out(
        next(s for s in store.list_samples() if s.sample_id == payload.sample_id)
    )


@app.delete("/samples/{sample_id}", status_code=204)
def delete_sample(sample_id: str) -> JSONResponse:
    if not store.delete_sample(sample_id):
        raise HTTPException(404, f"色样 {sample_id} 不存在")
    return JSONResponse(status_code=204, content=None)


# ---------- 试换 / 确认 ----------
@app.post("/trials", response_model=TrialResult, status_code=201)
def create_trial(payload: TrialRequest) -> TrialResult:
    try:
        trial = store.create_trial(
            payload.board_id, list(payload.new_lab), payload.new_color_code
        )
    except KeyError as e:
        raise HTTPException(404, str(e).strip("'"))
    except RetryRequired as e:
        raise HTTPException(409, str(e))
    except ValueError as e:
        raise HTTPException(422, str(e))
    return _trial_out(trial)


@app.get("/trials", response_model=List[TrialResult])
def list_trials() -> List[TrialResult]:
    return [_trial_out(t) for t in store.list_trials()]


@app.get("/trials/{trial_id}", response_model=TrialResult)
def get_trial(trial_id: int) -> TrialResult:
    t = store.get_trial(trial_id)
    if t is None:
        raise HTTPException(404, f"试算 {trial_id} 不存在")
    return _trial_out(t)


@app.post("/trials/{trial_id}/confirm", response_model=ConfirmResponse)
def confirm_trial(trial_id: int) -> ConfirmResponse:
    try:
        t = store.confirm_trial(trial_id)
    except KeyError as e:
        raise HTTPException(404, str(e).strip("'"))
    except ValueError as e:
        stale = store.get_trial(trial_id)
        return ConfirmResponse(
            trial_id=trial_id,
            applied=False,
            can_confirm=bool(stale and stale.can_confirm),
            message=str(e),
            active_board_revision=store.revision,
        )
    return ConfirmResponse(
        trial_id=trial_id,
        applied=True,
        can_confirm=True,
        message=f"换板已生效：板 {t.board_id} 坐标更新为 {t.new_lab}",
        active_board_revision=store.revision,
    )
