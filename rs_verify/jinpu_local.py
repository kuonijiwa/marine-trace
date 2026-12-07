"""大连本地标定：按当地目视样本选证人、定门限，交叉验证后重筛全部登记地块。

背景：爱伦湾门限直接用到大连，名单准确率仍高（35/36），但空海面查出率只有 2.8%——光学纹理受年份和水体明暗
影响，雷达在大连区分不了有筏 / 无筏（目视随机样本上 AUC 0.46）。雷达又拥有"看到就判在养"和"没看到才可判不在养"
两种权力，于是空地几乎都被它挡在"在养 / 待复核"里。

规则（对每个海湾都一样，数字因地而异）：
  1. 证人筛选：在当地目视样本（有筏 vs 无筏）上算每个证人的 AUC，按地块整群自助抽样给 95% 区间；
     区间下限 ≤ AUC_MIN（默认 0.6）的证人在该海湾**不参与判定**——既不能判在养，也不能挡住不在养。
     （只取消否决权不够：区分不了的证人在空海面上也常"看到"，照样把空地判成在养。）
  2. 门限：留下的证人，T = 有筏 vs 无筏的 Youden 最优点；L = 有筏样本的 q 分位（默认 0.02，与爱伦湾同一原则）。
  3. 判定：任一留下的证人 ≥ T → 在养；留下的证人全部 < L → 不在养；其余待复核；都没数据 → 数据不足。
     两级名单规则不变（fusion.screening_list）。

样本：
  标定 = 第二批目视里的登记地块年简单随机样本（random，判读人 r1 的 yes/no）——简单随机，"有筏低端分位"不偏。
  评价 = ① 标定样本上按地块分 5 折交叉验证（门限只用训练折定）；
         ② 第一批的开阔海对照（目视 no）——门限用全部标定样本定，对照从未参与标定；
         ③ 第一批的名单 / 在养 / 待复核分层样本，仅作参考（分层抽样，不代表总体）。
  另：同一套证人筛选放到爱伦湾目视样本上，确认两个证人在那里都被保留（方法在爱伦湾不变）。

输出（outputs/jinpu_local/）：jinpu_local.md、jinpu_local_composite.csv（全部地块年的新结论）、
  jinpu_local_list.csv（新两级名单）、jinpu_local_cv.csv（交叉验证逐行结果）

用法：
  python -m rs_verify.jinpu_local
  python -m rs_verify.jinpu_local --b2-sheet data/visual/jinpu_visual2_sheet_r1.csv --q 0.02
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import fusion
from .uncertainty import clopper_pearson

OUT = Path(C.OUTPUT_DIR) / "jinpu_local"
COMPOSITE = Path(C.OUTPUT_DIR) / "jinpu_screen" / "jinpu_composite.csv"
B1_KEY = Path(C.OUTPUT_DIR) / "jinpu_visual" / "jinpu_visual_key.csv"
B2_KEY = Path(C.OUTPUT_DIR) / "jinpu_visual2" / "jinpu_visual2_key.csv"
B1_SHEET = Path("data/visual/jinpu_visual_sheet_r1.csv")
B2_SHEET = Path("data/visual/jinpu_visual2_sheet_r1.csv")
AILUN_COMP = Path(C.OUTPUT_DIR) / "v4_fusion" / "fusion_composite.csv"
AILUN_LABELS = ("data/visual/ailun_visual_round1.csv", "data/visual/ailun_visual_round2.csv")
WITNESSES = {"sar": "m_sar", "s2": "tex_s2"}
AUC_MIN = 0.6
EDGE_WORDS = ("边缘", "框外")


# ---------------- 读判读表 ----------------
def read_sheet(path) -> pd.DataFrame:
    """判读表：csv 或 xlsx（取「判读表」页，没有就取第一页），前三列 = 编号、visual、note。"""
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        from openpyxl import load_workbook

        wb = load_workbook(path, data_only=True)
        ws = wb["判读表"] if "判读表" in wb.sheetnames else wb.worksheets[0]
        rows = [r[:3] for r in ws.iter_rows(min_row=2, values_only=True)]
        d = pd.DataFrame(rows, columns=["no", "visual", "note"])
    else:
        d = pd.read_csv(path, encoding="utf-8-sig", usecols=[0, 1, 2], names=["no", "visual", "note"], header=0)
    d["visual"] = d["visual"].astype(str).str.strip().str.lower().replace({"nan": np.nan, "none": np.nan})
    num = pd.to_numeric(d["no"], errors="coerce")
    d = d[num.notna() | d["no"].astype(str).str.match(r"^[A-Z]\d+$")].copy()
    num = pd.to_numeric(d["no"], errors="coerce")
    if len(d) and num.notna().all():
        d["no"] = num.astype(int)
    return d


def labels(key_path, sheet_path) -> pd.DataFrame:
    key = pd.read_csv(key_path, encoding="utf-8-sig").drop(columns=["visual", "decision", "level"], errors="ignore")
    lab = key.merge(read_sheet(sheet_path), on="no", how="inner")
    lab["pid"] = lab["pid"].astype(str)
    lab["edge"] = lab["note"].fillna("").astype(str).apply(lambda s: any(w in s for w in EDGE_WORDS))
    return lab


# ---------------- 证人筛选与门限 ----------------
def auc(pos, neg) -> float:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    if not len(pos) or not len(neg):
        return float("nan")
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def auc_ci(d: pd.DataFrame, col: str, n_boot: int = 1000, seed: int = C.RANDOM_SEED) -> tuple[float, float, float]:
    """有筏 vs 无筏 AUC，按地块整群自助 95% 区间。"""
    d = d.dropna(subset=[col])
    est = auc(d.loc[d.visual == "yes", col], d.loc[d.visual == "no", col])
    rng = np.random.default_rng(seed)
    groups = {p: g for p, g in d.groupby("pid")}
    pids = np.array(list(groups))
    bs = []
    for _ in range(n_boot):
        s = pd.concat([groups[p] for p in rng.choice(pids, len(pids), replace=True)])
        bs.append(auc(s.loc[s.visual == "yes", col], s.loc[s.visual == "no", col]))
    bs = np.array([b for b in bs if not np.isnan(b)])
    return est, float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def fit(cal: pd.DataFrame, q: float = C.FUSION_LOW_QUANTILE, auc_min: float = AUC_MIN, n_boot: int = 1000) -> dict:
    yes, no = cal[cal.visual == "yes"], cal[cal.visual == "no"]
    out = {"q": q, "auc_min": auc_min, "n_yes": int(len(yes)), "n_no": int(len(no)), "witness": {}}
    for w, col in WITNESSES.items():
        a, lo, hi = auc_ci(cal, col, n_boot=n_boot)
        keep = bool(lo > auc_min)
        y, n = yes[col].dropna(), no[col].dropna()
        T = fusion.youden(y, n) if keep else float("nan")
        out["witness"][w] = {"col": col, "auc": a, "auc_lo": lo, "auc_hi": hi, "keep": keep, "T": T,
                             "L": min(float(np.quantile(y, q)), T) if keep else float("nan")}  # L 不超过 T（同原流程）
    return out


def decide(f: pd.DataFrame, th: dict) -> pd.Series:
    kept = [v for v in th["witness"].values() if v["keep"]]
    if not kept:
        return pd.Series("insufficient", index=f.index)
    have = np.column_stack([f[v["col"]].notna() for v in kept])
    see = np.column_stack([(f[v["col"]] >= v["T"]).fillna(False) for v in kept])
    miss = np.column_stack([(f[v["col"]] < v["L"]).fillna(False) for v in kept])
    out = np.where(see.any(1), "present", np.where(miss.all(1) & have.all(1), "absent", "review"))
    out = np.where(~have.any(1), "insufficient", out)
    return pd.Series(out, index=f.index)


def cross_validate(cal: pd.DataFrame, k: int = 5, seed: int = C.RANDOM_SEED, **kw) -> pd.DataFrame:
    pids = np.array(sorted(cal["pid"].unique()))
    rng = np.random.default_rng(seed)
    fold = dict(zip(rng.permutation(pids), np.arange(len(pids)) % k))
    cal = cal.assign(fold=cal["pid"].map(fold))
    parts = []
    for i in range(k):
        tr, te = cal[cal.fold != i], cal[cal.fold == i]
        th = fit(tr, n_boot=200, **kw)
        parts.append(te.assign(decision_cv=decide(te, th),
                               kept_cv="+".join(w for w, v in th["witness"].items() if v["keep"]) or "无"))
    return pd.concat(parts).sort_index()


# ---------------- 汇报 ----------------
def ratestr(k: int, n: int) -> str:
    if n == 0:
        return "—"
    lo, hi = clopper_pearson(int(k), int(n))
    return f"{100 * k / n:.1f}%（{int(k)}/{int(n)}，{100 * lo:.1f}–{100 * hi:.1f}%）"


def perf(d: pd.DataFrame, col: str = "decision") -> dict:
    y, n = d[d.visual == "yes"], d[d.visual == "no"]
    ab = d[d[col] == "absent"]
    return {"有筏→不在养（冤枉）": ratestr((y[col] == "absent").sum(), len(y)),
            "无筏→不在养（查出）": ratestr((n[col] == "absent").sum(), len(n)),
            "无筏→在养（放过）": ratestr((n[col] == "present").sum(), len(n)),
            "不在养中确为无筏（名单准确率）": ratestr((ab.visual == "no").sum(), len(ab))}


def run(out: Path = OUT, composite=COMPOSITE, b1_key=B1_KEY, b1_sheet=B1_SHEET, b2_key=B2_KEY, b2_sheet=B2_SHEET,
        q: float = C.FUSION_LOW_QUANTILE, auc_min: float = AUC_MIN, ailun_comp=AILUN_COMP, ailun_labels=AILUN_LABELS,
        n_boot: int = 1000) -> dict:
    comp = pd.read_csv(composite)
    comp["pid"] = comp["pid"].astype(str)
    vals = comp[["pid", "year", "m_sar", "tex_s2"]]
    b2 = labels(b2_key, b2_sheet).drop(columns=["m_sar", "tex_s2"], errors="ignore").merge(vals, on=["pid", "year"])
    cal = b2[(b2.group == "random") & b2.visual.isin(["yes", "no"])].reset_index(drop=True)
    th = fit(cal, q=q, auc_min=auc_min, n_boot=n_boot)
    cv = cross_validate(cal, q=q, auc_min=auc_min)
    b1 = labels(b1_key, b1_sheet).drop(columns=["m_sar", "tex_s2"], errors="ignore").merge(vals, on=["pid", "year"])
    b1 = b1[b1.visual.isin(["yes", "no"])].copy()
    b1["decision"] = decide(b1, th)
    b1 = b1.merge(comp[["pid", "year", "decision"]].rename(columns={"decision": "decision_ailun"}),
                  on=["pid", "year"], how="left")

    L: list[str] = []

    def t(df):
        L.extend(["```", df.to_string(), "```", ""])

    L += ["# 大连本地标定（证人筛选 + 本地门限）", "",
          f"- 标定样本：第二批登记地块年简单随机，有筏 {th['n_yes']}、无筏 {th['n_no']}（判读人 r1）",
          f"- 规则：AUC 95% 区间下限 > {auc_min} 的证人保留；T = Youden，L = 有筏 {q:.0%} 分位", ""]
    t(pd.DataFrame({w: {"AUC": round(v["auc"], 3), "95%区间": f"{v['auc_lo']:.3f}–{v['auc_hi']:.3f}",
                        "保留": "是" if v["keep"] else "否（不参与判定）",
                        "T": round(v["T"], 4) if v["keep"] else "—", "L": round(v["L"], 4) if v["keep"] else "—"}
                    for w, v in th["witness"].items()}).T)
    L += ["## 1 交叉验证（标定样本，按地块 5 折；门限只用训练折）", ""]
    t(pd.DataFrame({"本地标定": perf(cv, "decision_cv"),
                    "爱伦湾门限（对照）": perf(cv.merge(comp[["pid", "year", "decision"]], on=["pid", "year"],
                                                    how="left"), "decision")}))
    L += [f"各折保留的证人：{cv.groupby('fold')['kept_cv'].first().to_dict()}", "",
          "无筏样本按备注拆开（边缘/框外有筏的，框内无筏但离筏很近）：", ""]
    t(pd.DataFrame({"框内无筏、旁边也没有": perf(cv[(cv.visual == "yes") | ~cv.edge], "decision_cv"),
                    "框内无筏、边缘/框外有筏": perf(cv[(cv.visual == "yes") | cv.edge], "decision_cv")}))
    L += ["按年份（年份影响：同一门限下各季影像条件不同，查出率随年变化）：", ""]
    g = cv.groupby("year")
    t(pd.DataFrame({"有筏→不在养": g.apply(lambda d: f"{((d.visual == 'yes') & (d.decision_cv == 'absent')).sum()}/{(d.visual == 'yes').sum()}"),
                    "无筏→不在养": g.apply(lambda d: f"{((d.visual == 'no') & (d.decision_cv == 'absent')).sum()}/{(d.visual == 'no').sum()}"),
                    "有筏纹理中位数": g.apply(lambda d: d.loc[d.visual == "yes", "tex_s2"].median()).round(4),
                    "无筏纹理中位数": g.apply(lambda d: d.loc[d.visual == "no", "tex_s2"].median()).round(4)}))
    L += ["没看到门限分位 q 的取舍（交叉验证）：", ""]
    rows = {}
    for qq in sorted({0.005, 0.01, 0.02, 0.05, q}):
        cq = cross_validate(cal, q=qq, auc_min=auc_min)
        rows[f"q={qq}"] = perf(cq, "decision_cv")
    t(pd.DataFrame(rows).T)
    L += ["## 2 开阔海对照（第一批目视 no，从未参与标定；门限用全部标定样本）", ""]
    ctl = b1[(b1.group == "control") & (b1.visual == "no")]
    ctl_open = ctl[~ctl["note"].fillna("").astype(str).str.contains("池塘|港池")]
    by_year = {int(y): f"{int((d['decision'] == 'absent').sum())}/{len(d)}" for y, d in ctl.groupby("year")}
    L.append(f"空对照按年查出：{by_year}")
    L.append("")
    t(pd.DataFrame({
        "全部空对照": {"不在养（查出）": ratestr((ctl.decision == "absent").sum(), len(ctl)),
                  "在养（误看到）": ratestr((ctl.decision == "present").sum(), len(ctl)),
                  "爱伦湾门限下不在养": ratestr((ctl.decision_ailun == "absent").sum(), len(ctl))},
        "去掉池塘/港池": {"不在养（查出）": ratestr((ctl_open.decision == "absent").sum(), len(ctl_open)),
                     "在养（误看到）": ratestr((ctl_open.decision == "present").sum(), len(ctl_open)),
                     "爱伦湾门限下不在养": ratestr((ctl_open.decision_ailun == "absent").sum(), len(ctl_open))}}))
    L += ["## 3 第一批分层样本（参考；分层抽样，不代表总体）", ""]
    par1 = b1[b1.group != "control"]
    t(pd.crosstab([par1.group, par1.visual], par1.decision, margins=True))

    # 全部登记地块重筛
    par = comp[comp["kind"] == "parcel"].copy()
    par["decision_ailun"] = par["decision"]
    par["decision"] = decide(par, th)
    lst = fusion.screening_list(par)
    par = par.drop(columns=["level"], errors="ignore").merge(lst[["pid", "year", "level"]], on=["pid", "year"], how="left")
    par["level"] = par["level"].fillna("")
    L += ["## 4 全部登记地块（本地门限）", ""]
    t(pd.crosstab(par.year, par.decision, margins=True))
    hit = par[par.level != ""]
    if len(hit):
        t(pd.crosstab(hit.year, hit.level, margins=True))
        L += [f"进名单地块 {hit.pid.nunique()} 块；按面积档：{hit.groupby('size').size().to_dict() if 'size' in hit else '—'}", ""]
    t(pd.crosstab(par.decision_ailun, par.decision, margins=True).rename_axis(index="爱伦湾门限", columns="本地门限"))

    # 爱伦湾：同一套证人筛选
    al = None
    if Path(ailun_comp).exists():
        ac = pd.read_csv(ailun_comp)
        ac["pid"] = ac["pid"].astype(str)
        av = fusion.load_visual([p for p in ailun_labels if Path(p).exists()])
        if "date" in av:
            av = av[pd.to_datetime(av["date"]).dt.month.isin(C.S2_MONTHS)]
        av = av[av.visual.isin(["yes", "no"])][["pid", "year", "visual"]].merge(
            ac[["pid", "year", "m_sar", "tex_s2"]], on=["pid", "year"])
        al = {w: auc_ci(av, col, n_boot=n_boot) for w, col in WITNESSES.items()}
        L += ["## 5 爱伦湾：同一套证人筛选（目视样本）", "",
              f"标签来源：{', '.join(str(p) for p in ailun_labels)}（n = {len(av)}）", ""]
        t(pd.DataFrame({w: {"AUC": round(a, 3), "95%区间": f"{lo:.3f}–{hi:.3f}", "保留": "是" if lo > auc_min else "否"}
                        for w, (a, lo, hi) in al.items()}).T)
    out.mkdir(parents=True, exist_ok=True)
    par.to_csv(out / "jinpu_local_composite.csv", index=False, encoding="utf-8-sig")
    hit.to_csv(out / "jinpu_local_list.csv", index=False, encoding="utf-8-sig")
    cv.to_csv(out / "jinpu_local_cv.csv", index=False, encoding="utf-8-sig")
    (out / "jinpu_local_thresholds.json").write_text(json.dumps(th, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "jinpu_local.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return {"th": th, "cv": cv, "b1": b1, "par": par, "ailun": al}


def main() -> None:
    ap = argparse.ArgumentParser(description="大连本地标定：证人筛选 + 本地门限 + 交叉验证 + 重筛")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--b1-sheet", default=str(B1_SHEET))
    ap.add_argument("--b2-sheet", default=str(B2_SHEET))
    ap.add_argument("--q", type=float, default=C.FUSION_LOW_QUANTILE)
    ap.add_argument("--auc-min", type=float, default=AUC_MIN)
    ap.add_argument("--ailun-labels", nargs="+", default=list(AILUN_LABELS))
    a = ap.parse_args()
    run(Path(a.out), b1_sheet=a.b1_sheet, b2_sheet=a.b2_sheet, q=a.q, auc_min=a.auc_min, ailun_labels=a.ailun_labels)


if __name__ == "__main__":
    main()
