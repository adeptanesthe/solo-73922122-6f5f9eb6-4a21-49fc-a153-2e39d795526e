"""几何分析的正确性测试：与密集网格暴力枚举交叉验证。

注意：逐点网格只出现在测试里做核对，产品代码用 LP 判定，不做采样。
"""
import numpy as np
import pytest

from app.geometry import analyze_box, nearest_board


def grid_pairs(old, new, codes, box, step=0.25):
    """网格上真实逐点共现的换号对（仅用于测试核对）。"""
    ls = np.arange(box[0][0], box[0][1] + 1e-9, step)
    as_ = np.arange(box[1][0], box[1][1] + 1e-9, step)
    bs = np.arange(box[2][0], box[2][1] + 1e-9, step)
    pairs = set()
    for L in ls:
        for a in as_:
            for b in bs:
                p = np.array([L, a, b])
                o = codes[nearest_board(p, old)]
                n = codes[nearest_board(p, new)]
                if o != n:
                    pairs.add((o, n))
    return pairs


def grid_labels(coords, box, step=0.25):
    ls = np.arange(box[0][0], box[0][1] + 1e-9, step)
    as_ = np.arange(box[1][0], box[1][1] + 1e-9, step)
    bs = np.arange(box[2][0], box[2][1] + 1e-9, step)
    labels = set()
    for L in ls:
        for a in as_:
            for b in bs:
                p = np.array([L, a, b])
                labels.add(nearest_board(p, coords))
    return labels


def codes_at(point, coords, codes):
    return codes[nearest_board(np.asarray(point), coords)]


def make_case():
    old = np.array(
        [
            [50.0, 26.0, 19.0],
            [55.0, -8.0, 31.0],
            [42.0, 12.0, -24.0],
            [63.0, 34.0, 6.0],
        ]
    )
    ids = [1, 2, 3, 4]
    codes = ["A1", "B2", "C3", "D4"]
    box = [[48.0, 56.0], [10.0, 30.0], [5.0, 25.0]]
    return old, ids, codes, box


def test_no_change_when_board_unchanged():
    old, ids, codes, box = make_case()
    tr = analyze_box(box, old, ids, codes, old.copy(), ids, list(codes))
    assert tr == []


def test_safe_move_yields_no_transitions():
    old, ids, codes, box = make_case()
    # 板 3 离区间很远：小幅移动不会改变区间内任何点的归属
    new = old.copy()
    new[2] = [43.0, 13.0, -23.0]
    tr = analyze_box(box, old, ids, codes, new, ids, list(codes))
    assert tr == []
    # 网格交叉核对：安全移动确实不产生任何换号点
    assert grid_pairs(old, new, codes, box) == set()


def test_large_move_matches_brute_force_grid():
    old, ids, codes, box = make_case()
    new = old.copy()
    new[0] = [52.0, 27.0, 18.0]
    tr = analyze_box(box, old, ids, codes, new, ids, list(codes))

    expected = grid_pairs(old, new, codes, box)
    got = {(t.old_color_code, t.new_color_code) for t in tr}
    assert got == expected
    assert tr, "大幅移动应产生至少一种色号变化"

    # 每个复核坐标都必须真实落在旧/新归属区域内
    for t in tr:
        w = np.array(t.witness)
        assert codes_at(w, old, codes) == t.old_color_code
        assert codes_at(w, new, codes) == t.new_color_code
        for k in range(3):
            assert box[k][0] - 1e-9 <= w[k] <= box[k][1] + 1e-9


def test_witness_always_inside_box_and_correct():
    old, ids, codes, box = make_case()
    rng = np.random.default_rng(7)
    for _ in range(20):
        new = old.copy()
        new[rng.integers(0, 4)] = old[rng.integers(0, 4)] + rng.normal(0, 8, 3)
        tr = analyze_box(box, old, ids, codes, new, ids, list(codes))
        for t in tr:
            w = np.array(t.witness)
            assert codes_at(w, old, codes) == t.old_color_code
            assert codes_at(w, new, codes) == t.new_color_code


def test_tie_breaks_to_smaller_board_id():
    # 两块板对称放在 x=±1，原点严格等距 -> 编号小者（下标 0）胜
    coords = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    assert nearest_board(np.zeros(3), coords) == 0
    box = [[-0.5, 0.5], [-0.5, 0.5], [-0.5, 0.5]]
    ids, codes = [1, 2], ["X", "Y"]
    tr = analyze_box(box, coords, ids, codes, coords.copy(), ids, list(codes))
    assert tr == []


def test_tie_boundary_transition_is_reported_with_valid_witness():
    # 板 2 跨过原点移动：闭区间内确实出现 X->Y 区域，复核点必须复核通过
    old = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    new = np.array([[-1.0, 0.0, 0.0], [0.2, 0.0, 0.0]])
    ids, codes = [1, 2], ["X", "Y"]
    box = [[-0.5, 0.5], [-0.1, 0.1], [-0.1, 0.1]]
    tr = analyze_box(box, old, ids, codes, new, ids, list(codes))
    got = {(t.old_color_code, t.new_color_code) for t in tr}
    assert got == {("X", "Y")}
    w = np.array(tr[0].witness)
    assert codes_at(w, old, codes) == "X"
    assert codes_at(w, new, codes) == "Y"


def test_duplicate_coords_do_not_crash():
    old = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    ids, codes = [1, 2], ["P", "Q"]
    box = [[-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0]]
    new = old.copy()
    new[1] = [10.0, 0.0, 0.0]
    # 同坐标时编号小者始终胜，板 2 移走后区间归属不变（全归板 1）
    tr = analyze_box(box, old, ids, codes, new, ids, list(codes))
    assert tr == []
