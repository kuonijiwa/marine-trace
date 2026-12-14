"""论文定稿图：六张图都能用合成数据画出来（GEE 底图、小图用假图代替）。"""
import json

import numpy as np
import pandas as pd

from rs_verify import paper_figs3 as F


def _square(x, y, d=0.01):
    return {"type": "Polygon", "coordinates": [[[x, y], [x + d, y], [x + d, y + d], [x, y + d], [x, y]]]}


def test_maps_and_workflow_render(tmp_path):
    rng = np.random.default_rng(0)
    poly = pd.DataFrame({"pid": [f"A{i}" for i in range(12)], "kind": ["farm"] * 8 + ["shifted"] * 4,
                         "split": ["calib", "test"] * 6, "open_sea": [False] * 8 + [True] * 4})
    ag = {p: _square(122.5 + 0.02 * i, 37.2) for i, p in enumerate(poly.pid)}
    flags = pd.DataFrame({"pid": [f"DL{i:05d}" for i in range(10)], "culture": ["筏吊式"] * 8 + ["筏吊式、底播"] * 2,
                          "n_absent": [0, 1, 2, 3, 0, 0, 1, 2, 4, 5], "max_consecutive": [0, 1, 2, 3, 0, 0, 1, 1, 4, 5],
                          "recovered": [False, True] * 5})
    dg = {p: _square(121.8 + 0.03 * i, 39.0) for i, p in enumerate(flags.pid)}
    dg["CT0001"] = _square(122.2, 39.2)
    img = rng.random((50, 80, 3))
    maps = {"locator": (img, [118, 35.5, 124.5, 41]), "ailun": (img, F.bounds_of(list(ag.values()))),
            "dalian": (img, F.bounds_of(list(dg.values())))}
    p1, _ = F.fig1(poly, ag, flags, dg, maps, tmp_path)
    case = pd.DataFrame({"year": range(2020, 2026), "tex_s2": [0.05, 0.045, 0.03, 0.018, 0.017, 0.016],
                         "m_sar": 1.0, "decision": ["present", "present", "review", "absent", "absent", "absent"],
                         "level": ["", "", "", "整改通知", "吊销核查", "吊销核查"]})
    th = {"witness": {"sar": {"keep": False, "T": 1, "L": 1}, "s2": {"keep": True, "T": 0.0315, "L": 0.0203}}}
    g = dg["DL00001"]
    chips = {2020: (img, (121.80, 121.85, 38.98, 39.03)), 2024: (None, (121.80, 121.85, 38.98, 39.03))}
    p2, _ = F.fig2(case, th, chips, g, tmp_path)
    for p in (p1, p2):
        assert p.exists() and p.stat().st_size > 10_000


def test_pick_example():
    rows = []
    for pid, seq in {"DL1": ["present", "present", "absent", "absent", "present", "review"],
                     "DL2": ["present", "review", "absent", "absent", "absent", "absent"]}.items():
        for y, d in zip(range(2020, 2026), seq):
            rows.append({"pid": pid, "year": y, "decision": d, "area_ha": 5.0,
                         "tex_s2": 0.05 if d == "present" else 0.015})
    par = pd.DataFrame(rows)
    flags = pd.DataFrame({"pid": ["DL1", "DL2"], "culture": ["筏吊式", "筏吊式"], "max_consecutive": [2, 4]})
    dates = pd.DataFrame({"pid": ["DL1", "DL1"], "year": [2020, 2023], "date": pd.to_datetime(["2020-03-01"] * 2)})
    assert F.pick_example(par, flags, dates) == "DL1"
