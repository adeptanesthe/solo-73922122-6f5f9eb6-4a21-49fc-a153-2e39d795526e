"""增量试算（区间收窄复用上次试算）的端到端与一致性测试。"""
import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.main as main_mod
from app.main import app
from app.solver import solve_samples
from app.store import Sample, Store

BOARDS = [
    {"board_id": 1, "color_code": "GLAZE-A1", "lab": [50.0, 26.0, 19.0]},
    {"board_id": 2, "color_code": "GLAZE-B2", "lab": [55.0, -8.0, 31.0]},
    {"board_id": 3, "color_code": "GLAZE-C3", "lab": [42.0, 12.0, -24.0]},
    {"board_id": 4, "color_code": "GLAZE-D4", "lab": [63.0, 34.0, 6.0]},
]
WIDE = [
    {"sample_id": "S-001", "L": [42.0, 60.0], "a": [18.0, 38.0], "b": [0.0, 30.0]},
    {"sample_id": "S-002", "L": [44.0, 58.0], "a": [16.0, 34.0], "b": [2.0, 26.0]},
]
# 两件色样都收窄，且宽区间下唯一的复核坐标仍落在收窄后的盒内
NARROW = [
    {"sample_id": "S-001", "L": [44.0, 58.0], "a": [18.0, 32.0], "b": [0.0, 20.0]},
    {"sample_id": "S-002", "L": [49.0, 55.0], "a": [20.0, 31.0], "b": [4.0, 18.0]},
]
TRIAL = {"board_id": 1, "new_lab": [52.0, 27.0, 18.0]}


@pytest.fixture()
def client():
    main_mod.store = Store()
    with TestClient(app) as c:
        assert c.put("/boards", json=BOARDS).status_code == 200
        assert c.put("/samples", json=WIDE).status_code == 200
        yield c


def _narrow(client, samples=None):
    r = client.put("/samples", json=samples or NARROW)
    assert r.status_code == 200


def _full_solve_reference(client, trial=TRIAL):
    """绕过缓存，用纯完整求解得到对照结果。"""
    store = main_mod.store
    boards = [(b.board_id, b.color_code, tuple(b.lab)) for b in store.list_boards()]
    samples = {s.sample_id: [list(a) for a in s.box] for s in store.list_samples()}
    return solve_samples(boards, samples, trial["board_id"], trial["new_lab"], None)


def test_narrowing_reuses_last_trial_and_cuts_lp_calls(client):
    wide = client.post("/trials", json=TRIAL).json()
    assert wide["reference_trial_id"] is None
    assert wide["transitions"], "宽区间下应出现换号"
    wide_calls = wide["lp_calls"]
    assert wide_calls > 0

    _narrow(client)

    narrow = client.post("/trials", json=TRIAL).json()
    assert narrow["reference_trial_id"] == wide["trial_id"]
    assert narrow["lp_calls"] < wide_calls
    assert narrow["reused_witnesses"] > 0
    assert narrow["skipped_pairs"] > 0

    # 与不做复用的完整求解结果一致
    ref = _full_solve_reference(client)
    got = {
        (t["old_color_code"], t["new_color_code"], t["old_board_id"], t["new_board_id"])
        for t in narrow["transitions"]
    }
    expected = {
        (t.old_color_code, t.new_color_code, t.old_board_id, t.new_board_id)
        for t in ref.transitions
    }
    assert got == expected

    # 复核坐标必须落在当前（收窄后）区间内，并真实复核通过
    store = main_mod.store
    boxes = {s.sample_id: s.box for s in store.list_samples()}
    old = np.array([b.lab for b in store.list_boards()])
    new = old.copy()
    new[0] = TRIAL["new_lab"]
    for t in narrow["transitions"]:
        w = np.array(t["witness"])
        assert any(
            all(b[k][0] <= w[k] <= b[k][1] for k in range(3)) for b in boxes.values()
        )
        assert np.argmin(np.sum((old - w) ** 2, axis=1)) == t["old_board_id"] - 1
        assert np.argmin(np.sum((new - w) ** 2, axis=1)) == t["new_board_id"] - 1
        assert t["verified"] is True


def test_narrowing_keeps_same_color_pairs_deduped(client):
    wide = client.post("/trials", json=TRIAL).json()
    _narrow(client)
    narrow = client.post("/trials", json=TRIAL).json()
    keys = [(t["old_color_code"], t["new_color_code"]) for t in narrow["transitions"]]
    assert len(keys) == len(set(keys))
    # 宽区间出现的色号对在收窄后只会变少或不变
    assert set(keys).issubset(
        {(t["old_color_code"], t["new_color_code"]) for t in wide["transitions"]}
    )


def test_no_reference_when_board_library_changed(client):
    client.post("/trials", json=TRIAL).json()
    # 改动另一块板 -> 板库变化，试换参数虽同也不能复用
    client.post(
        "/boards",
        json={"board_id": 4, "color_code": "GLAZE-D4", "lab": [63.2, 34.0, 6.0]},
    )
    _narrow(client)
    narrow = client.post("/trials", json=TRIAL).json()
    assert narrow["reference_trial_id"] is None
    assert narrow["reused_witnesses"] == 0


def test_no_reference_when_trial_parameters_changed(client):
    client.post("/trials", json=TRIAL).json()
    _narrow(client)
    other = client.post(
        "/trials", json={"board_id": 1, "new_lab": [51.0, 27.0, 18.0]}
    ).json()
    assert other["reference_trial_id"] is None


def test_no_reuse_when_interval_widened():
    boards = [(b["board_id"], b["color_code"], tuple(b["lab"])) for b in BOARDS]
    wide_box = [[42.0, 60.0], [18.0, 38.0], [0.0, 30.0]]
    widened_box = [[40.0, 62.0], [16.0, 40.0], [-2.0, 32.0]]
    base = solve_samples(boards, {"S-001": wide_box}, 1, TRIAL["new_lab"], None)
    out = solve_samples(
        boards,
        {"S-001": widened_box},
        1,
        TRIAL["new_lab"],
        None,
        prior_analyses=base.analyses,
    )
    fresh = solve_samples(boards, {"S-001": widened_box}, 1, TRIAL["new_lab"], None)
    # 放宽后不满足“新盒包含于旧盒”，必须完整求解，调用次数与无参照一致
    assert out.reused_witnesses == 0
    assert out.skipped_pairs == 0
    assert out.lp_calls == fresh.lp_calls


def test_update_during_solve_requires_retry(client, monkeypatch):
    import app.store as store_mod

    real_solve = store_mod.solve_samples

    def solve_with_concurrent_update(*args, **kwargs):
        # 模拟求解期间有新的色样登记（真实实现中发生在锁外求解阶段）
        store = main_mod.store
        store.upsert_sample(
            Sample("S-999", [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
        )
        return real_solve(*args, **kwargs)

    monkeypatch.setattr(store_mod, "solve_samples", solve_with_concurrent_update)

    before = client.get("/health").json()["revision"]
    r = client.post("/trials", json=TRIAL)
    assert r.status_code == 409
    assert "重试" in r.json()["detail"]
    # 本次试算未登记
    assert client.get("/trials").json() == []
    assert client.get("/health").json()["revision"] == before + 1


def test_discarded_reference_still_reused(client):
    wide = client.post("/trials", json=TRIAL).json()
    _narrow(client)
    # 收窄登记本身会作废旧试算
    assert client.get(f"/trials/{wide['trial_id']}").json()["status"] == "discarded"
    narrow = client.post("/trials", json=TRIAL).json()
    assert narrow["reference_trial_id"] == wide["trial_id"]


def test_intervening_trial_blocks_reference(client):
    """参照必须是最近一次成功登记的试算：中间插入别的试算就不再参照老的。"""
    client.post("/trials", json=TRIAL).json()
    client.post("/trials", json={"board_id": 3, "new_lab": [42.0, 12.5, -23.5]}).json()
    _narrow(client)
    out = client.post("/trials", json=TRIAL).json()
    assert out["reference_trial_id"] is None
    assert out["reused_witnesses"] == 0


def test_incremental_safe_trial_needs_no_lp(client):
    """安全试换在收窄后可以全部复用，线性规划调用为 0。"""
    safe = {"board_id": 2, "new_lab": [55.1, -7.9, 31.1]}
    wide = client.post("/trials", json=safe).json()
    assert wide["can_confirm"] is True
    _narrow(client)
    out = client.post("/trials", json=safe).json()
    assert out["reference_trial_id"] == wide["trial_id"]
    assert out["can_confirm"] is True
    assert out["lp_calls"] == 0
    assert out["reused_witnesses"] == 0
    assert out["skipped_pairs"] > 0


def test_incremental_matches_full_solve_randomized():
    """随机场景：收窄后增量结果必须与完整求解完全一致。"""
    rng = np.random.default_rng(20261126)
    for case in range(40):
        n = int(rng.integers(2, 7))
        ids = list(range(1, n + 1))
        codes = [f"C{k}" for k in range(n)]
        coords = rng.uniform(-30, 60, size=(n, 3))
        samples = {
            f"S{k}": [
                [float(c - h), float(c + h)]
                for c, h in zip(
                    rng.uniform(-20, 50, 3), rng.uniform(2, 8, 3)
                )
            ]
            for k in range(2)
        }
        target = int(rng.integers(0, n))
        new_lab = coords[target] + rng.normal(0, 10, 3)
        boards = [(i, c, tuple(coords[k])) for k, (i, c) in enumerate(zip(ids, codes))]

        wide = solve_samples(boards, samples, ids[target], new_lab, None)
        # 每件色样逐轴向内收窄
        narrowed = {}
        for sid, box in samples.items():
            nb = []
            for lo, hi in box:
                span = hi - lo
                nb.append([lo + 0.2 * span, hi - 0.15 * span])
            narrowed[sid] = nb
        narrow = solve_samples(
            boards,
            narrowed,
            ids[target],
            new_lab,
            None,
            prior_analyses=wide.analyses,
        )
        full = solve_samples(boards, narrowed, ids[target], new_lab, None)

        def keyset(res):
            return {
                (t.old_board_id, t.new_board_id, t.old_color_code, t.new_color_code)
                for t in res.transitions
            }

        if keyset(narrow) != keyset(full):
            raise AssertionError(f"case {case} 增量与完整求解不一致")
        assert narrow.lp_calls <= wide.lp_calls
        # 复核坐标有效且在收窄后的盒内
        for t in narrow.transitions:
            w = np.array(t.witness)
            assert any(
                all(b[k][0] - 1e-9 <= w[k] <= b[k][1] + 1e-9 for k in range(3))
                for b in narrowed.values()
            )
            assert codes[np.argmin(np.sum((coords - w) ** 2, axis=1))] == t.old_color_code
            nc = coords.copy()
            nc[target] = new_lab
            assert codes[np.argmin(np.sum((nc - w) ** 2, axis=1))] == t.new_color_code


def test_no_transitions_change_on_narrowing_is_fully_cached(client):
    """收窄不会新增换号：宽区间没有换号时，收窄后也一定没有。"""
    safe = {"board_id": 2, "new_lab": [55.05, -7.95, 31.05]}
    wide = client.post("/trials", json=safe).json()
    assert wide["transitions"] == []
    _narrow(client)
    out = client.post("/trials", json=safe).json()
    assert out["transitions"] == []
    assert out["can_confirm"] is True


def test_transitions_subset_of_reference_when_narrowed(client):
    """收窄后若仍可确认，则宽区间同样可确认；换号集合只会收缩。"""
    risky = client.post("/trials", json=TRIAL).json()
    assert risky["can_confirm"] is False
    _narrow(client)
    narrow = client.post("/trials", json=TRIAL).json()
    assert narrow["can_confirm"] is False or narrow["transitions"] == []
    assert {(t["old_color_code"], t["new_color_code"]) for t in narrow["transitions"]}.issubset(
        {(t["old_color_code"], t["new_color_code"]) for t in risky["transitions"]}
    )
