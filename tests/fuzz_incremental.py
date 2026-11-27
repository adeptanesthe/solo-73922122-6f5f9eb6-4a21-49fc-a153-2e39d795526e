"""增量复用的随机一致性 fuzz：收窄后增量结果与完整求解逐项对比（仅测试用）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from app.solver import solve_samples


def main():
    rng = np.random.default_rng(20261126)
    mismatches = 0
    lp_regressions = 0
    reused_cases = 0
    skipped_cases = 0
    for case in range(300):
        n = int(rng.integers(2, 8))
        ids = list(range(1, n + 1))
        codes = [f"C{k}" for k in range(n)]
        coords = rng.uniform(-30, 70, size=(n, 3))
        samples = {}
        for k in range(int(rng.integers(1, 4))):
            center = rng.uniform(-20, 55, 3)
            half = rng.uniform(1.0, 7.0, 3)
            samples[f"S{k}"] = [[float(c - h), float(c + h)] for c, h in zip(center, half)]
        target = int(rng.integers(0, n))
        new_lab = coords[target] + rng.normal(0, rng.uniform(1, 20), 3)
        boards = [(i, c, tuple(coords[k])) for k, (i, c) in enumerate(zip(ids, codes))]

        wide = solve_samples(boards, samples, ids[target], new_lab, None)

        narrowed = {}
        for sid, box in samples.items():
            nb = []
            for lo, hi in box:
                span = hi - lo
                a = float(rng.uniform(0.0, 0.4))
                b = float(rng.uniform(0.0, 0.4))
                nb.append([lo + a * span, hi - b * span])
            narrowed[sid] = nb

        inc = solve_samples(
            boards, narrowed, ids[target], new_lab, None, prior_analyses=wide.analyses
        )
        full = solve_samples(boards, narrowed, ids[target], new_lab, None)

        def key(res):
            return {
                (t.old_board_id, t.new_board_id, t.old_color_code, t.new_color_code)
                for t in res.transitions
            }

        if key(inc) != key(full):
            mismatches += 1
            print(f"case {case}: MISMATCH inc={key(inc) ^ key(full)}")
        if inc.lp_calls > wide.lp_calls:
            lp_regressions += 1
            print(f"case {case}: LP CALLS {inc.lp_calls} > {wide.lp_calls}")
        if inc.reused_witnesses:
            reused_cases += 1
        if inc.skipped_pairs:
            skipped_cases += 1

        for t in inc.transitions:
            w = np.array(t.witness)
            assert any(
                all(b[k][0] - 1e-9 <= w[k] <= b[k][1] + 1e-9 for k in range(3))
                for b in narrowed.values()
            ), f"case {case}: witness outside current box"
            assert codes[np.argmin(np.sum((coords - w) ** 2, axis=1))] == t.old_color_code
            nc = coords.copy()
            nc[target] = new_lab
            assert codes[np.argmin(np.sum((nc - w) ** 2, axis=1))] == t.new_color_code

    print(
        f"300 cases done | mismatch: {mismatches} | lp regression: {lp_regressions} | "
        f"reused: {reused_cases} | skipped: {skipped_cases}"
    )
    if mismatches or lp_regressions:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
