"""论文补充检验：四种做法各自生效、留一年不偷看、地块标记统计正确。"""
import numpy as np
import pandas as pd

from rs_verify import paper_checks as PC

TH_A = {"T_sar": 1.79, "L_sar": 1.05, "T_s2": 0.0207, "L_s2": 0.0144}


def _cal(seed=0, n_pid=100):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_pid):
        for y in rng.choice(range(2020, 2026), 2, replace=False):
            farmed = rng.random() < 0.55
            rows.append(dict(pid=f"DL{i:05d}", year=int(y), visual="yes" if farmed else "no",
                             m_sar=rng.normal(1.5, 1.0),                       # 雷达与有无筏无关
                             tex_s2=rng.normal(0.045 if farmed else 0.025, 0.004),  # 光学有用，但整体比爱伦湾高
                             note="边缘有筏" if (not farmed and rng.random() < 0.5) else ""))
    cal = pd.DataFrame(rows)
    cal["fold"] = PC.assign_folds(cal)
    return cal


def test_four_configs_differ_and_local_rule_finds_empties():
    cal = _cal()
    ab = PC.ablation(cal, TH_A, n_boot=50).set_index("config")
    # 爱伦湾门限：光学门限太低、雷达常"看到" → 空地几乎查不出
    assert ab.loc["frozen", "detect_k"] / ab.loc["frozen", "detect_n"] < 0.1
    # 本文规则：雷达被剔除，本地门限 → 查出大半、几乎不冤枉
    r = ab.loc["local_rule"]
    assert r.detect_k / r.detect_n > 0.5 and r.wrong_k / r.wrong_n < 0.05
    # 两证人都留：雷达仍在"看到就在养"，查出比本文规则少
    assert ab.loc["local_both", "detect_k"] < r.detect_k


def test_loyo_excludes_test_year_and_pids():
    cal = _cal(1)
    ly = PC.loyo(cal, n_boot=50)
    for r in ly.itertuples():
        te = cal[cal.year == r.year]
        assert r.n_train == len(cal[(cal.year != r.year) & ~cal.pid.isin(te.pid)])
    assert set(ly.kept) == {"s2"}
    assert ly.attrs["pooled"]["detect_n"] == (cal.visual == "no").sum()


def test_parcel_flags_runs_and_recovery():
    rows = []
    seqs = {"A": ["absent", "absent", "present", "present", "present", "present"],
            "B": ["present"] * 6,
            "C": ["review", "absent", "review", "absent", "absent", "absent"]}
    for pid, seq in seqs.items():
        for y, d in zip(range(2020, 2026), seq):
            rows.append(dict(pid=pid, year=y, decision=d, culture="筏式", sea_mode="海面"))
    rows.append(dict(pid="A", year=2019, decision="insufficient", culture="筏式", sea_mode="海面"))
    f = PC.parcel_flags(pd.DataFrame(rows)).set_index("pid")
    assert f.loc["A", "n_absent"] == 2 and f.loc["A", "max_consecutive"] == 2 and f.loc["A", "recovered"]
    assert f.loc["B", "n_absent"] == 0 and not f.loc["B", "recovered"] and f.loc["B", "n_present"] == 6
    assert f.loc["C", "n_absent"] == 4 and f.loc["C", "max_consecutive"] == 3 and not f.loc["C", "recovered"]


def test_note_class():
    assert PC.note_class("框外有筏，对比很浅") == "框外有筏"
    assert PC.note_class("边缘有筏") == "边缘有筏"
    assert PC.note_class(np.nan) == "框内外都没有"
