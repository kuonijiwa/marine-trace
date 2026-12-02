"""离线试验：光学纹理改成"相对同一景海面背景"，能否消掉年份影响、让爱伦湾门限迁移到大连。

背景：大连 178 块目视确认的空海面，用爱伦湾门限 76% 被判"在养"；同样是空海面，2021 季光学纹理中位数
0.0355、2024 季 0.0171，相差一倍——纹理受当季影像条件（水体明暗、噪声）影响比受有没有筏还大。
雷达早就是"相对当景海面背景"算的（abs_excess），光学还不是。这里不连 GEE，用已导出的逐景数据试：

  每一景（日期）的海面背景 bg = 该景里"背景组"空海面多边形纹理的中位数（至少 3 块有好图才算这一景）
    爱伦湾：标定组（split=calib）的开阔海多边形；大连：对照组按编号哈希分一半（A 半）
  三种光学指标，同一套"最清晰 5 景 25% 分位"合成：
    raw   = tex（现行）
    ratio = tex / bg
    diff  = tex − bg
  背景组只用来算 bg，不参加任何评价（避免自己考自己）。

评价（每种指标）：
  1. 区分力：目视真值 yes vs no 的 AUC（爱伦湾两轮目视 226 个；大连第一判读人 282 张，去掉 A 半对照）
  2. 年份稳定：空海面评价组（爱伦湾检验组开阔海；大连 B 半对照）各年中位数的最大/最小比、变异系数
  3. 迁移：在爱伦湾按原流程标定 T（标定组养殖 vs 开阔海 Youden）、L（标定组养殖 2% 分位），
     直接用到大连：目视空海面 ≥T（误看到）/ <L（能判没看到）比例；目视有筏 ≥T 比例、<L 比例
  4. 爱伦湾自身：同一门限下目视 yes ≥T、no <L 的比例（新指标不能让爱伦湾变差）
  另：raw 重算值与 v4 composite 里的 tex_s2 对比（应一致，检查数据和流程没对错）。

只看光学证人；雷达不变。输出 outputs/s2_norm_test/s2_norm_test.md（+ 各指标合成值 CSV）。

用法：
  python -m rs_verify.s2_norm_test
"""
from __future__ import annotations

import argparse
import glob
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from . import annual
from . import config as C
from . import fusion
from . import jinpu_visual as JV

OUT = Path(C.OUTPUT_DIR) / "s2_norm_test"
METRICS = ("raw", "ratio", "diff")
MIN_BG = 3


def half(pid: str) -> str:
    return "A" if int(hashlib.md5(str(pid).encode()).hexdigest(), 16) % 2 == 0 else "B"


def scene_background(good: pd.DataFrame, bg_pids: set[str], min_bg: int = MIN_BG) -> pd.DataFrame:
    b = good[good["pid"].isin(bg_pids)]
    g = b.groupby("date")["tex"].agg(bg="median", n_bg="size").reset_index()
    return g[g["n_bg"] >= min_bg]


def normalized_composites(s2_raw: pd.DataFrame, bg_pids: set[str], years: list[int]) -> tuple[pd.DataFrame, dict]:
    """返回 pid × year 的 raw/ratio/diff 合成值；三种指标都只用有背景的景，保证可比。"""
    good = fusion.s2_good_scenes(s2_raw)
    good = good[good["year"].isin(years)]
    bg = scene_background(good, bg_pids)
    a = good.merge(bg, on="date", how="inner")
    info = {"scenes_all": good["date"].nunique(), "scenes_bg": bg["date"].nunique(),
            "bg_pids": len(bg_pids), "bg_median_by_year": a.groupby("year")["bg"].median().round(4).to_dict()}
    out = None
    for m in METRICS:
        x = a.copy()
        if m == "ratio":
            x["tex"] = x["tex"] / x["bg"]
        elif m == "diff":
            x["tex"] = x["tex"] - x["bg"]
        c = fusion._best_k(x, C.S2_BEST_SCENES, "persist")[["pid", "year", "tex_s2"]].rename(columns={"tex_s2": m})
        out = c if out is None else out.merge(c, on=["pid", "year"], how="outer")
    return out, info


def auc(pos, neg) -> float:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    if not len(pos) or not len(neg):
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


def year_stability(d: pd.DataFrame, m: str) -> dict:
    med = d.groupby("year")[m].median().dropna()
    if len(med) < 2:
        return {"by_year": med.round(4).to_dict()}
    rng = float(med.max() / med.min()) if (med > 0).all() else float("nan")
    return {"by_year": med.round(4).to_dict(), "max_over_min": round(rng, 2),
            "cv": round(float(med.std() / abs(med.mean())), 3) if med.mean() != 0 else float("nan"),
            "spread": round(float(med.max() - med.min()), 4)}


def calibrate(farm: pd.Series, sea: pd.Series, low_q: float = C.FUSION_LOW_QUANTILE) -> dict:
    farm, sea = farm.dropna(), sea.dropna()
    t = fusion.youden(farm, sea)
    lo = float(np.quantile(farm, low_q))
    return {"T": t, "L": min(lo, t)}


def rate(x: pd.Series, f) -> str:
    x = x.dropna()
    return f"{100 * f(x).mean():.1f}%（{int(f(x).sum())}/{len(x)}）" if len(x) else "—"


def load_ailun(comp_path, s2_glob, visual_paths):
    comp = pd.read_csv(comp_path)
    comp["pid"] = comp["pid"].astype(str)
    comp["open_sea"] = comp["open_sea"].astype(str).str.lower().isin(["true", "1"])
    files = [f for f in sorted(glob.glob(s2_glob)) if "in50" not in Path(f).name]
    s2 = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    vis = fusion.load_visual(visual_paths) if visual_paths else pd.DataFrame(columns=["pid", "year", "visual"])
    return comp, s2, vis, files


def load_dalian(comp_path, key_path, sheet_path, s2_dir="data/activity_s2", map_path=JV.S.PIDMAP):
    comp = pd.read_csv(comp_path)
    comp["pid"] = comp["pid"].astype(str)
    s2 = JV.load_s2_canonical(map_path=map_path, s2_dir=s2_dir)
    key = pd.read_csv(key_path, encoding="utf-8-sig")
    sheet = pd.read_csv(sheet_path, encoding="utf-8-sig", usecols=[0, 1, 2], names=["no", "visual", "note"], header=0)
    vis = key.drop(columns=["visual"], errors="ignore").merge(sheet, on="no")
    vis["pid"] = vis["pid"].astype(str)
    return comp, s2, vis[["pid", "year", "group", "visual", "note"]]


def run(out: Path = OUT, ailun_comp="outputs/v4_fusion/fusion_composite.csv",
        ailun_s2="data/activity_s2/ailun_s2_*.csv",
        ailun_visual=("data/visual/ailun_visual_round1.csv", "data/visual/ailun_visual_round2.csv"),
        jinpu_comp="outputs/jinpu_screen/jinpu_composite.csv", jinpu_key="outputs/jinpu_visual/jinpu_visual_key.csv",
        jinpu_sheet="data/visual/jinpu_visual_sheet_r1.csv", jinpu_s2_dir="data/activity_s2",
        jinpu_map=JV.S.PIDMAP) -> dict:
    L: list[str] = ["# 光学纹理同景背景归一化：离线试验", ""]

    def t(df):
        L.extend(["```", df.to_string(), "```", ""])

    # ---------------- 爱伦湾 ----------------
    ac, as2, avis, afiles = load_ailun(ailun_comp, ailun_s2, list(ailun_visual))
    a_bg = set(ac.loc[ac["open_sea"] & (ac["split"] == "calib"), "pid"])
    years_a = sorted(ac["year"].dropna().astype(int).unique())
    a_norm, a_info = normalized_composites(as2, a_bg, years_a)
    a = ac[["pid", "year", "kind", "open_sea", "split", "tex_s2"]].merge(a_norm, on=["pid", "year"], how="left")
    a["is_bg"] = a["pid"].isin(a_bg)
    L += ["## 爱伦湾", "",
          f"- 光学文件 {len(afiles)} 个；好景 {a_info['scenes_all']} 景，其中有背景（≥{MIN_BG} 块背景组空海面）"
          f" {a_info['scenes_bg']} 景；背景组 {a_info['bg_pids']} 块（标定组开阔海）",
          f"- 各年背景纹理中位数：{a_info['bg_median_by_year']}"]
    both = a.dropna(subset=["tex_s2", "raw"])
    L.append(f"- 核对：raw 重算 vs v4 composite 的 tex_s2，{len(both)} 个地块年，"
             f"相关 {both['tex_s2'].corr(both['raw']):.3f}，中位绝对差 {(both['tex_s2'] - both['raw']).abs().median():.5f}"
             "（不为 0 是因为只用了有背景的景）")
    L.append("")
    cal = a[(a["split"] == "calib") & ~a["is_bg"]]
    farm_cal = a[(a["split"] == "calib") & (a["kind"] == "farm")]
    sea_cal = a[(a["split"] == "calib") & a["open_sea"]]
    th = {m: calibrate(farm_cal[m], sea_cal[m]) for m in METRICS}
    del cal
    av = a.merge(avis[["pid", "year", "visual"]], on=["pid", "year"], how="inner")
    av = av[~av["is_bg"] & av["visual"].isin(["yes", "no"])]
    sea_test = a[(a["split"] == "test") & a["open_sea"]]
    rows = []
    for m in METRICS:
        st = year_stability(sea_test, m)
        rows.append({"指标": m, "T": round(th[m]["T"], 4), "L": round(th[m]["L"], 4),
                     "AUC(目视)": round(auc(av.loc[av.visual == "yes", m], av.loc[av.visual == "no", m]), 3),
                     "目视有筏≥T": rate(av.loc[av.visual == "yes", m], lambda x, m=m: x >= th[m]["T"]),
                     "目视有筏<L": rate(av.loc[av.visual == "yes", m], lambda x, m=m: x < th[m]["L"]),
                     "目视无筏<L": rate(av.loc[av.visual == "no", m], lambda x, m=m: x < th[m]["L"]),
                     "目视无筏≥T": rate(av.loc[av.visual == "no", m], lambda x, m=m: x >= th[m]["T"]),
                     "空海面各年中位数 max/min": st.get("max_over_min"), "CV": st.get("cv")})
    L += [f"目视真值 {len(av)} 个（yes {int((av.visual == 'yes').sum())}、no {int((av.visual == 'no').sum())}，"
          "已去掉背景组）；门限按原流程在标定组上定。只看光学一个证人。", ""]
    t(pd.DataFrame(rows).set_index("指标"))
    L += ["检验组开阔海各年中位数：", ""]
    t(pd.DataFrame({m: year_stability(sea_test, m)["by_year"] for m in METRICS}))

    # ---------------- 大连 ----------------
    dc, ds2, dvis = load_dalian(jinpu_comp, jinpu_key, jinpu_sheet, jinpu_s2_dir, jinpu_map)
    ctl = dc.loc[dc["kind"] == "control", "pid"].unique()
    d_bg = {p for p in ctl if half(p) == "A"}
    d_norm, d_info = normalized_composites(ds2, d_bg, [2020, 2021, 2022, 2023, 2024, 2025])
    d = dc[["pid", "year", "kind", "area_ha"]].merge(d_norm, on=["pid", "year"], how="left")
    d["is_bg"] = d["pid"].isin(d_bg)
    L += ["## 大连金普新区", "",
          f"- 好景 {d_info['scenes_all']} 景，其中有背景 {d_info['scenes_bg']} 景；背景组 {d_info['bg_pids']} 块（对照组 A 半）",
          f"- 各年背景纹理中位数：{d_info['bg_median_by_year']}", ""]
    dv = d.merge(dvis, on=["pid", "year"], how="inner")
    dv = dv[~dv["is_bg"] & dv["visual"].isin(["yes", "no"])]
    sea_b = d[(d["kind"] == "control") & ~d["is_bg"]]
    empty_ctl = dv[(dv["kind"] == "control") & (dv["visual"] == "no")]
    yes = dv[dv["visual"] == "yes"]
    listed_no = dv[(dv["group"] == "listed") & (dv["visual"] == "no")]
    rows = []
    for m in METRICS:
        st = year_stability(sea_b, m)
        rows.append({"指标": m,
                     "AUC(目视)": round(auc(dv.loc[dv.visual == "yes", m], dv.loc[dv.visual == "no", m]), 3),
                     "空对照≥T(误看到)": rate(empty_ctl[m], lambda x, m=m: x >= th[m]["T"]),
                     "空对照<L(判没看到)": rate(empty_ctl[m], lambda x, m=m: x < th[m]["L"]),
                     "有筏≥T": rate(yes[m], lambda x, m=m: x >= th[m]["T"]),
                     "有筏<L(会冤枉)": rate(yes[m], lambda x, m=m: x < th[m]["L"]),
                     "名单空地<L": rate(listed_no[m], lambda x, m=m: x < th[m]["L"]),
                     "B半对照各年中位数 max/min": st.get("max_over_min"), "CV": st.get("cv")})
    L += [f"目视（第一判读人）{len(dv)} 个（yes {len(yes)}、no {int((dv.visual == 'no').sum())}，已去掉 A 半对照）。"
          "门限 = 上面爱伦湾标定的，不重调。", ""]
    t(pd.DataFrame(rows).set_index("指标"))
    L += ["B 半对照（不参加背景）各年中位数：", ""]
    t(pd.DataFrame({m: year_stability(sea_b, m)["by_year"] for m in METRICS}))
    L += ["## 怎么读", "",
          "- 新指标值得换，需要同时满足：两地 AUC 不降、空海面各年中位数 max/min 明显变小、"
          "大连空对照 ≥T 明显下降，且爱伦湾目视有筏 <L（会冤枉）和大连有筏 <L 不上升。",
          "- 这里只有光学一个证人；判定仍需和雷达合用，正式结论要在换指标后整条流程重跑。"]
    out.mkdir(parents=True, exist_ok=True)
    a.to_csv(out / "ailun_s2_norm.csv", index=False)
    d.to_csv(out / "jinpu_s2_norm.csv", index=False)
    (out / "s2_norm_test.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return {"ailun": a, "jinpu": d, "th": th}


def main() -> None:
    ap = argparse.ArgumentParser(description="光学纹理同景背景归一化：离线试验（爱伦湾 + 大连）")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--jinpu-sheet", default="data/visual/jinpu_visual_sheet_r1.csv")
    a = ap.parse_args()
    run(Path(a.out), jinpu_sheet=a.jinpu_sheet)


if __name__ == "__main__":
    main()
