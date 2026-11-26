"""随机 fuzz：LP 分析结果与细网格真值全面对比（仅测试用）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from app.geometry import analyze_box, nearest_board


def grid_pairs(old, new, codes, box, step=0.4):
    pairs = set()
    for L in np.arange(box[0][0], box[0][1] + 1e-9, step):
        for a in np.arange(box[1][0], box[1][1] + 1e-9, step):
            for b in np.arange(box[2][0], box[2][1] + 1e-9, step):
                p = np.array([L, a, b])
                o = codes[nearest_board(p, old)]
                n = codes[nearest_board(p, new)]
                if o != n:
                    pairs.add((o, n))
    return pairs


def main():
    rng = np.random.default_rng(20261126)
    missing = 0
    false_positive = 0
    for case in range(600):
        n = int(rng.integers(2, 9))
        ids = list(range(10, 10 + n))
        codes = [f"C{k}" for k in range(n)]
        old = rng.uniform(-40, 80, size=(n, 3))
        # 允许少量重合坐标
        if case % 7 == 0 and n >= 2:
            old[1] = old[0]
        new = old.copy()
        target = int(rng.integers(0, n))
        new[target] = old[target] + rng.normal(0, rng.uniform(1, 25), 3)
        center = rng.uniform(-20, 70, 3)
        half = rng.uniform(0.5, 6, 3)
        box = [[c - h, c + h] for c, h in zip(center, half)]

        tr = analyze_box(box, old, ids, codes, new, ids, list(codes))
        got = {(t.old_color_code, t.new_color_code) for t in tr}

        # 复核坐标必须真实有效
        for t in tr:
            w = np.array(t.witness)
            assert codes[nearest_board(w, old)] == t.old_color_code
            assert codes[nearest_board(w, new)] == t.new_color_code
            for k in range(3):
                assert box[k][0] - 1e-7 <= w[k] <= box[k][1] + 1e-7

        truth = grid_pairs(old, new, codes, box)
        # 网格可能漏掉只在极小区域出现的对：LP 必须包含网格真值
        if not truth.issubset(got):
            missing += 1
            print(f"case {case}: MISSING {truth - got}")
        # 网格覆盖很密时，LP 多报的对必须在更细网格上也能找到
        if got - truth:
            fine = grid_pairs(old, new, codes, box, step=0.12)
            if not (got - truth).issubset(fine):
                false_positive += 1
                print(f"case {case}: FALSE POSITIVE {got - truth - fine}")

    print(
        f"600 cases done | missing: {missing} | false positive: {false_positive}"
    )
    if missing or false_positive:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
