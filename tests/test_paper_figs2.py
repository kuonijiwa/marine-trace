"""论文主图第二版：三张图都能用合成数据画出来、存成 PNG。"""
import numpy as np
import pandas as pd

from rs_verify import paper_figs2 as F


def _sample(seed, n=120):
    rng = np.random.default_rng(seed)
    vis = np.where(rng.random(n) < 0.55, "yes", "no")
    return pd.DataFrame({"pid": [f"P{i}" for i in range(n)], "year": 2022, "visual": vis,
                         "m_sar": rng.normal(1.5, 1, n),
                         "tex_s2": np.where(vis == "yes", rng.normal(0.045, 0.01, n), rng.normal(0.025, 0.006, n))})


def test_three_figures_render(tmp_path):
    th_a = {"T_sar": 1.79, "L_sar": 1.05, "T_s2": 0.0207, "L_s2": 0.0144}
    th_d = {"witness": {"sar": {"keep": False, "T": float("nan"), "L": float("nan")},
                        "s2": {"keep": True, "T": 0.0315, "L": 0.0203}}}
    p3, _ = F.fig3(_sample(0), _sample(1), th_a, th_d, tmp_path, n_boot=50)
    ab = pd.DataFrame({"config": F.CONFIG_ORDER, "wrong_k": [0, 0, 0, 3], "wrong_n": 135, "detect_k": [0, 3, 1, 33],
                       "detect_n": 115})
    tr = pd.DataFrame([{"config": c, "q": q, "wrong_k": k, "wrong_n": 135, "detect_k": d, "detect_n": 115}
                       for c in ("local_both", "local_rule") for q, k, d in [(0.01, 1, 10), (0.02, 2, 20), (0.05, 5, 40)]])
    ct = pd.DataFrame([{"config": c, "year": y, "absent_k": 3, "present_k": 50, "n": 90}
                       for c in F.CONFIG_ORDER for y in (2021, 2024)])
    p5, _ = F.fig5(ab, tr, ct, tmp_path)
    par = pd.DataFrame([{"pid": f"P{i}", "year": y, "decision": ["absent", "review", "present"][(i + y) % 3]}
                        for i in range(30) for y in range(2020, 2026)])
    flags = pd.DataFrame({"pid": [f"P{i}" for i in range(30)], "culture": ["筏吊式"] * 25 + ["筏吊式、底播"] * 5,
                          "n_absent": [i % 4 for i in range(30)], "max_consecutive": [i % 3 for i in range(30)],
                          "recovered": [i % 2 == 0 for i in range(30)]})
    p6, _ = F.fig6(par, flags, tmp_path)
    for p in (p3, p5, p6):
        assert p.exists() and p.stat().st_size > 10_000
