"""大连本地标定：区分不了的证人被剔除（不参与判定），留下的证人按当地样本定门限；交叉验证不偷看测试折。"""
import pytest
import numpy as np
import pandas as pd

from rs_verify import jinpu_local as JL


def _world(tmp_path, n_par=120, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_par):
        farmed = i % 3 != 0  # 三分之一空地
        for y in range(2020, 2026):
            rows.append(dict(pid=f"DL{i:05d}", year=y, kind="parcel", area_ha=3.0,
                             m_sar=rng.normal(1.5, 1.0),  # 雷达：与有无筏无关
                             tex_s2=rng.normal(0.040 if farmed else 0.016, 0.004), farmed=farmed))
    for i in range(30):
        for y in range(2020, 2026):
            rows.append(dict(pid=f"CT{i:04d}", year=y, kind="control", area_ha=3.0, m_sar=rng.normal(1.5, 1.0),
                             tex_s2=rng.normal(0.016, 0.004), farmed=False))
    comp = pd.DataFrame(rows)
    comp["decision"] = "present"
    comp.to_csv(tmp_path / "comp.csv", index=False)
    par = comp[comp.kind == "parcel"].sample(200, random_state=1).reset_index(drop=True)
    k2 = par[["pid", "year"]].assign(no=np.arange(301, 501), group="random")
    k2.to_csv(tmp_path / "k2.csv", index=False)
    pd.DataFrame({"no": k2.no, "visual": np.where(par.farmed, "yes", "no"), "note": ""}).to_csv(tmp_path / "s2.csv", index=False)
    ctl = comp[comp.kind == "control"].head(60).reset_index(drop=True)
    k1 = ctl[["pid", "year"]].assign(no=np.arange(1, 61), group="control")
    k1.to_csv(tmp_path / "k1.csv", index=False)
    pd.DataFrame({"no": k1.no, "visual": "no", "note": ""}).to_csv(tmp_path / "s1.csv", index=False)
    return comp


def test_uninformative_witness_is_dropped_and_empties_found(tmp_path):
    comp = _world(tmp_path)
    r = JL.run(tmp_path / "out", composite=tmp_path / "comp.csv", b1_key=tmp_path / "k1.csv", b1_sheet=tmp_path / "s1.csv",
               b2_key=tmp_path / "k2.csv", b2_sheet=tmp_path / "s2.csv", ailun_comp=tmp_path / "none.csv", n_boot=200)
    w = r["th"]["witness"]
    assert not w["sar"]["keep"] and w["s2"]["keep"]  # 雷达剔除、光学保留
    assert 0.016 < w["s2"]["L"] <= w["s2"]["T"] < 0.040
    cv = r["cv"]
    assert set(cv["kept_cv"]) == {"s2"}
    yes, no = cv[cv.visual == "yes"], cv[cv.visual == "no"]
    assert (yes.decision_cv == "absent").mean() <= 0.05  # 不冤枉
    assert (no.decision_cv == "absent").mean() >= 0.8  # 空地能查出
    ctl = r["b1"]
    assert (ctl.decision == "absent").mean() >= 0.8
    par = r["par"]
    assert set(par.decision) <= {"present", "absent", "review", "insufficient"} and (par.level != "").any()
    md = (tmp_path / "out" / "jinpu_local.md").read_text(encoding="utf-8")
    assert "不参与判定" in md and "交叉验证" in md


def test_read_sheet_handles_xlsx_and_csv(tmp_path):
    Workbook = pytest.importorskip("openpyxl").Workbook

    wb = Workbook()
    ws = wb.active
    ws.title = "判读表"
    ws.append(["编号 no", "visual", "note"])
    ws.append([301, "Yes ", "边缘有筏"])
    ws.append([302, "no", None])
    wb.save(tmp_path / "a.xlsx")
    d = JL.read_sheet(tmp_path / "a.xlsx")
    assert d["no"].tolist() == [301, 302] and d["visual"].tolist() == ["yes", "no"]
    pd.DataFrame({"no": [1, 2, "说明"], "visual": ["no", "unclear", None], "note": ["", "", ""]}).to_csv(tmp_path / "b.csv", index=False)
    d = JL.read_sheet(tmp_path / "b.csv")
    assert d["no"].tolist() == [1, 2]
