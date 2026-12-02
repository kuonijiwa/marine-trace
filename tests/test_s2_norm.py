"""光学纹理同景背景归一化试验：人为加上"年份整体偏亮/偏暗"，ratio 应把它消掉，raw 不能。"""
import numpy as np
import pandas as pd

from rs_verify import s2_norm_test as N

YEARS = [2020, 2021, 2022]
YF = {2020: 1.0, 2021: 2.0, 2022: 0.8}  # 年份整体系数（模拟当季影像条件）


def _scenes(pids, base, rng, rows):
    for y in YEARS:
        for d in pd.date_range(f"{y}-01-05", f"{y}-05-25", freq="10D"):
            for p in pids:
                rows.append(dict(pid=p, date=d.strftime("%Y-%m-%d"), tex=base(p) * YF[y] * rng.uniform(0.95, 1.05),
                                 clear=1.0, b2=rng.uniform(0.03, 0.08), n_pix=400, area_m2=40000, tile="X"))


def test_ratio_removes_year_effect(tmp_path):
    rng = np.random.default_rng(1)
    # 爱伦湾：养殖 F、开阔海 S；标定 / 检验各一半
    farm = [f"F{i}" for i in range(20)]
    sea = [f"S{i}" for i in range(20)]
    comp = pd.DataFrame([dict(pid=p, year=y, kind="farm" if p[0] == "F" else "shifted", open_sea=p[0] == "S",
                              split="calib" if int(p[1:]) % 2 == 0 else "test", tex_s2=np.nan)
                         for p in farm + sea for y in YEARS])
    comp.to_csv(tmp_path / "ac.csv", index=False)
    rows = []
    _scenes(farm + sea, lambda p: 0.030 if p[0] == "F" else 0.012, rng, rows)
    (tmp_path / "as2").mkdir()
    pd.DataFrame(rows).to_csv(tmp_path / "as2" / "ailun_s2_2020.csv", index=False)
    pd.DataFrame(rows[:5]).to_csv(tmp_path / "as2" / "ailun_s2in50_2020.csv", index=False)  # 内缩版本不能被读进来
    vis = pd.DataFrame([dict(pid=p, year=y, visual="yes" if p[0] == "F" else "no")
                        for p in farm + sea if int(p[1:]) % 2 == 1 for y in YEARS])
    vis.to_csv(tmp_path / "av.csv", index=False)
    # 大连：登记地块 DL（有筏）、对照 CT（空海面）；同样的年份系数
    dl = [f"DL{i:05d}" for i in range(1, 11)]
    ct = [f"CT{i:04d}" for i in range(1, 21)]
    dcomp = pd.DataFrame([dict(pid=p, year=y, kind="parcel" if p.startswith("DL") else "control", area_ha=3.0)
                          for p in dl + ct for y in YEARS])
    dcomp.to_csv(tmp_path / "dc.csv", index=False)
    rows = []
    _scenes(dl + ct, lambda p: 0.032 if p.startswith("DL") else 0.013, rng, rows)
    (tmp_path / "ds2").mkdir()
    r = pd.DataFrame(rows)
    r[r.pid.str.startswith("DL")].to_csv(tmp_path / "ds2" / "jinpu_s2_2020.csv", index=False)
    r[r.pid.str.startswith("CT")].to_csv(tmp_path / "ds2" / "jinpuext_s2_2020.csv", index=False)
    key = pd.DataFrame([dict(no=i + 1, pid=p, year=y, group="control" if p.startswith("CT") else "parcel_present")
                        for i, (p, y) in enumerate([(p, y) for p in dl + ct for y in YEARS])])
    key.to_csv(tmp_path / "key.csv", index=False)
    sheet = pd.DataFrame({"no": key["no"], "visual": np.where(key["pid"].str.startswith("DL"), "yes", "no"), "note": ""})
    sheet.to_csv(tmp_path / "sheet.csv", index=False)

    res = N.run(tmp_path / "out", ailun_comp=tmp_path / "ac.csv", ailun_s2=str(tmp_path / "as2" / "ailun_s2_*.csv"),
                ailun_visual=[tmp_path / "av.csv"], jinpu_comp=tmp_path / "dc.csv", jinpu_key=tmp_path / "key.csv",
                jinpu_sheet=tmp_path / "sheet.csv", jinpu_s2_dir=str(tmp_path / "ds2"), jinpu_map=tmp_path / "none.csv")
    d = res["jinpu"]
    sea_b = d[(d.kind == "control") & ~d.is_bg]
    raw = N.year_stability(sea_b, "raw")["max_over_min"]
    ratio = N.year_stability(sea_b, "ratio")["max_over_min"]
    assert raw > 2.0 and ratio < 1.2  # 年份影响：raw 保留、ratio 消掉
    assert d["is_bg"].sum() > 0 and (d.loc[d.is_bg, "pid"].str.startswith("CT")).all()
    a = res["ailun"]
    assert a["raw"].notna().all() and len(a) == 40 * 3  # in50 文件没被读入（否则行数 / 值会乱）
    md = (tmp_path / "out" / "s2_norm_test.md").read_text(encoding="utf-8")
    assert "爱伦湾" in md and "大连" in md and "ratio" in md
