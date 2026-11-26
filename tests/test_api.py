"""端到端 API 测试：试换、确认、失效与回退规则。"""
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.store import Store
import app.main as main_mod


BOARDS = [
    {"board_id": 1, "color_code": "GLAZE-A1", "lab": [50.0, 26.0, 19.0]},
    {"board_id": 2, "color_code": "GLAZE-B2", "lab": [55.0, -8.0, 31.0]},
    {"board_id": 3, "color_code": "GLAZE-C3", "lab": [42.0, 12.0, -24.0]},
    {"board_id": 4, "color_code": "GLAZE-D4", "lab": [63.0, 34.0, 6.0]},
]
SAMPLES = [
    {"sample_id": "S-001", "L": [48.0, 56.0], "a": [10.0, 30.0], "b": [5.0, 25.0]}
]


@pytest.fixture()
def client():
    main_mod.store = Store()
    with TestClient(app) as c:
        r = c.put("/boards", json=BOARDS)
        assert r.status_code == 200
        r = c.put("/samples", json=SAMPLES)
        assert r.status_code == 200
        yield c


def test_board_count_validation(client):
    r = client.put("/boards", json=BOARDS[:1])
    assert r.status_code == 422
    r = client.put("/boards", json=[
        {"board_id": i, "color_code": f"C{i}", "lab": [0.0, 0.0, 0.0]}
        for i in range(1, 18)
    ])
    assert r.status_code == 422


def test_duplicate_board_id_rejected(client):
    bad = BOARDS + [
        {"board_id": 1, "color_code": "X", "lab": [1.0, 1.0, 1.0]}
    ]
    assert client.put("/boards", json=bad).status_code == 422


def test_interval_bounds_validation(client):
    bad = {"sample_id": "S-X", "L": [9.0, 8.0], "a": [0.0, 1.0], "b": [0.0, 1.0]}
    assert client.put("/samples", json=[bad]).status_code == 422


def test_trial_with_change_cannot_confirm_and_keeps_library(client):
    r = client.post("/trials", json={
        "board_id": 1, "new_lab": [52.0, 27.0, 18.0]
    })
    assert r.status_code == 201
    body = r.json()
    assert body["can_confirm"] is False
    assert body["status"] == "active"
    assert len(body["transitions"]) >= 1
    for t in body["transitions"]:
        assert t["verified"] is True
        assert len(t["witness"]) == 3

    r = client.post(f"/trials/{body['trial_id']}/confirm")
    assert r.status_code == 200
    out = r.json()
    assert out["applied"] is False
    assert "沿用现用板库" in out["message"]

    # 板库未被修改
    boards = client.get("/boards").json()
    assert boards[0]["lab"] == [50.0, 26.0, 19.0]


def test_safe_trial_confirms_and_applies(client):
    r = client.post("/trials", json={
        "board_id": 2, "new_lab": [55.1, -7.9, 31.1]
    })
    body = r.json()
    assert body["can_confirm"] is True
    assert body["transitions"] == []

    r = client.post(f"/trials/{body['trial_id']}/confirm")
    out = r.json()
    assert out["applied"] is True

    boards = client.get("/boards").json()
    assert boards[1]["lab"] == [55.1, -7.9, 31.1]
    assert boards[1]["color_code"] == "GLAZE-B2"  # 色号沿用

    # 已生效的试算不能重复确认
    r = client.post(f"/trials/{body['trial_id']}/confirm")
    assert r.json()["applied"] is False


def test_trial_invalidated_by_board_update(client):
    r = client.post("/trials", json={
        "board_id": 2, "new_lab": [55.1, -7.9, 31.1]
    })
    trial_id = r.json()["trial_id"]

    client.post("/boards", json={
        "board_id": 4, "color_code": "GLAZE-D4", "lab": [63.5, 34.0, 6.0]
    })
    r = client.get(f"/trials/{trial_id}")
    assert r.json()["status"] == "discarded"

    r = client.post(f"/trials/{trial_id}/confirm")
    assert r.json()["applied"] is False


def test_trial_invalidated_by_sample_update(client):
    r = client.post("/trials", json={
        "board_id": 2, "new_lab": [55.1, -7.9, 31.1]
    })
    trial_id = r.json()["trial_id"]

    client.post("/samples", json={
        "sample_id": "S-001", "L": [47.0, 57.0], "a": [10.0, 30.0], "b": [5.0, 25.0]
    })
    assert client.get(f"/trials/{trial_id}").json()["status"] == "discarded"


def test_trial_unknown_board_404(client):
    r = client.post("/trials", json={"board_id": 99, "new_lab": [0, 0, 0]})
    assert r.status_code == 404


def test_trial_keeps_color_code_when_not_supplied(client):
    r = client.post("/trials", json={
        "board_id": 2, "new_lab": [55.1, -7.9, 31.1]
    })
    assert r.json()["new_color_code"] == "GLAZE-B2"


def test_multi_sample_all_boxes_must_be_safe(client):
    client.post("/samples", json={
        "sample_id": "S-002", "L": [49.0, 51.0], "a": [25.0, 27.0], "b": [18.0, 20.0]
    })
    # 大幅移动：只要任一区间有换号就不可确认
    r = client.post("/trials", json={
        "board_id": 1, "new_lab": [52.0, 27.0, 18.0]
    })
    assert r.json()["can_confirm"] is False
