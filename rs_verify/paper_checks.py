"""论文补充检验（2026-12 审稿意见后补做）。全部用已有结果离线计算，不重导卫星数据。

A 爱伦湾表 1 按标定 / 测试划分拆开
  门限 T、L 由"标定划分"的参考养殖地块和开阔海面定；目视样本里有一部分落在标定划分的地块上。
  只看测试划分，就排除了"评价样本参与定门限"的可能。
B 大连：四行对照 + 留一年检验
  同一批标定样本（第二批随机登记地块年）、同样按地块 5 折，比较四种做法：
    ① 爱伦湾两证人与门限全部照搬；② 去掉雷达、光学仍用爱伦湾门限；
    ③ 两证人都留、门限本地重定；④ 本地筛证人 + 本地定门限（本文规则）。
  另做：③④ 在不同 q 下的取舍（同一冤枉率水平下比查出率）；留一年检验（用其余年份、且不含测试年地块的
  样本定门限，预测被留出的那一年）；开阔海对照；全部登记地块在四种做法下的确定判定比例。
C 登记统计
  可筛地块按养殖方式 / 用海方式；逐年标记比例；每块地六年里被标记的年数、最长连续年数、标记后又恢复；
  随机样本里无筏的备注按"边缘 / 框外 / 都没有"拆开。

名单名称按法条程序改称（第六十五条第二款：荒芜满一年 → 责令限期开发利用 → 逾期未开发利用才吊销）：
  整改通知 → 单年疑似无筏复核名单；吊销核查 → 持续低信号优先核查名单。

输出 outputs/paper_checks/：paper_checks.md，以及作图用的 ailun_split.csv、dalian_ablation.csv、
  dalian_tradeoff.csv、dalian_loyo.csv、dalian_controls.csv、dalian_registry_share.csv、registry_parcel_flags.csv

用法：
  python -m rs_verify.paper_checks
  python -m rs_verify.paper_checks --skip-ailun            # 没有爱伦湾 v4 结果时
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import fusion
from . import jinpu_local as JL
from . import jinpu_screen as JS
from . import uncertainty as U

OUT = Path(C.OUTPUT_DIR) / "paper_checks"
AILUN_COMP = Path(C.OUTPUT_DIR) / "v4_fusion" / "fusion_composite.csv"
AILUN_METRICS = Path(C.OUTPUT_DIR) / "v4_fusion" / "fusion_metrics.json"
AILUN_HUMAN = Path("data/visual/ailun_visual_human_cyj.csv")
LOCAL_COMP = Path(C.OUTPUT_DIR) / "jinpu_local" / "jinpu_local_composite.csv"
YEARS = list(range(2020, 2026))
Q_GRID = (0.005, 0.01, 0.02, 0.05, 0.1)
LIST_NAME = {fusion.LEVEL_NOTICE: "单年疑似无筏复核", fusion.LEVEL_REVOKE: "持续低信号优先核查"}
CONFIGS = {
    "frozen": "① 爱伦湾两证人+门限照搬",
    "drop_sar": "② 去掉雷达，光学用爱伦湾门限",
    "local_both": "③ 两证人都留，门限本地重定",
    "local_rule": "④ 本地筛证人+本地定门限（本文）",
}


# ---------------- 通用 ----------------
def pct(k, n) -> str:
    if not n:
        return "—"
    lo, hi = U.clopper_pearson(int(k), int(n))
    return f"{100 * k / n:.1f}%（{int(k)}/{int(n)}，{100 * lo:.1f}–{100 * hi:.1f}%）"


def counts(d: pd.DataFrame, col: str) -> dict:
    """冤枉 / 查出 / 放过 / 名单准确率 / 确定判定 的分子分母（目视 yes/no 样本）。"""
    y, n = d[d.visual == "yes"], d[d.visual == "no"]
    ab = d[d[col] == "absent"]
    return {"wrong_k": int((y[col] == "absent").sum()), "wrong_n": len(y),
            "detect_k": int((n[col] == "absent").sum()), "detect_n": len(n),
            "pass_k": int((n[col] == "present").sum()), "pass_n": len(n),
            "prec_k": int((ab.visual == "no").sum()), "prec_n": len(ab),
            "auto_k": int(d[col].isin(["present", "absent"]).sum()), "auto_n": len(d)}


def fmt(c: dict) -> dict:
    return {"有筏→不在养（冤枉）": pct(c["wrong_k"], c["wrong_n"]),
            "无筏→不在养（查出）": pct(c["detect_k"], c["detect_n"]),
            "无筏→在养（放过）": pct(c["pass_k"], c["pass_n"]),
            "不在养中确为无筏（名单准确率）": pct(c["prec_k"], c["prec_n"]),
            "确定判定（在养或不在养）": pct(c["auto_k"], c["auto_n"])}


def md_table(df: pd.DataFrame) -> list[str]:
    return ["```", df.to_string(), "```", ""]


# ---------------- A 爱伦湾按划分 ----------------
def ailun_split(comp: pd.DataFrame, visual: pd.DataFrame, th: dict, n_boot: int = U.N_BOOT) -> pd.DataFrame:
    rows = []
    for name, sub in [("全部", comp), ("测试划分", comp[comp["split"] == "test"]),
                      ("标定划分", comp[comp["split"] == "calib"])]:
        t = U.run(sub, visual, th, None, n=n_boot)
        t = t[t["basis"] == "visual"].assign(subset=name)
        rows.append(t)
    return pd.concat(rows, ignore_index=True)


def ailun_split_md(t: pd.DataFrame) -> list[str]:
    def cell(r):
        ci = (f"{r.exact_low * 100:.1f}–{r.exact_high * 100:.1f}%†" if U.degenerate(r)
              else f"{r.ci_low * 100:.1f}–{r.ci_high * 100:.1f}%")
        return f"{r.estimate * 100:.1f}%（{r.numerator}/{r.denominator}，{ci}）"
    wide = t.assign(v=[cell(r) for r in t.itertuples()]).pivot(index="指标", columns="subset", values="v")
    wide = wide.reindex(index=list(dict.fromkeys(t["指标"])), columns=["全部", "测试划分", "标定划分"])
    ncl = t.groupby("subset")["n_clusters"].max().to_dict()
    return (["## A 爱伦湾表 1：按标定 / 测试划分拆开（人工真值）", "",
             "门限只用标定划分的参考养殖地块和开阔海面定。只看测试划分 = 评价样本没有参与定门限。",
             f"参考地块数：{ncl}；区间为按参考地块整群自助，† 为精确二项区间。", ""] + md_table(wide))


# ---------------- B 大连四行对照 ----------------
def assign_folds(cal: pd.DataFrame, k: int = 5, seed: int = C.RANDOM_SEED) -> pd.Series:
    """与 jinpu_local.cross_validate 完全相同的按地块分折。"""
    pids = np.array(sorted(cal["pid"].unique()))
    rng = np.random.default_rng(seed)
    fold = dict(zip(rng.permutation(pids), np.arange(len(pids)) % k))
    return cal["pid"].map(fold)


def ailun_th(th_ailun: dict, keep_sar: bool = True) -> dict:
    """爱伦湾门限写成 jinpu_local 的证人格式。"""
    return {"witness": {
        "sar": {"col": "m_sar", "keep": keep_sar, "T": th_ailun["T_sar"], "L": th_ailun["L_sar"]},
        "s2": {"col": "tex_s2", "keep": True, "T": th_ailun["T_s2"], "L": th_ailun["L_s2"]}}}


def config_th(name: str, train: pd.DataFrame | None, th_ailun: dict, q: float = C.FUSION_LOW_QUANTILE,
              n_boot: int = 200) -> dict:
    if name == "frozen":
        return ailun_th(th_ailun, keep_sar=True)
    if name == "drop_sar":
        return ailun_th(th_ailun, keep_sar=False)
    if name == "local_both":
        return JL.fit(train, q=q, auc_min=-1.0, n_boot=n_boot)   # 下限必 > -1：两证人都保留
    if name == "local_rule":
        return JL.fit(train, q=q, auc_min=JL.AUC_MIN, n_boot=n_boot)
    raise ValueError(name)


def cv_predict(cal: pd.DataFrame, name: str, th_ailun: dict, q: float = C.FUSION_LOW_QUANTILE,
               n_boot: int = 200) -> pd.Series:
    out = pd.Series(index=cal.index, dtype=object)
    for i in sorted(cal["fold"].unique()):
        tr, te = cal[cal.fold != i], cal[cal.fold == i]
        out.loc[te.index] = JL.decide(te, config_th(name, tr, th_ailun, q, n_boot))
    return out


def ablation(cal: pd.DataFrame, th_ailun: dict, q: float = C.FUSION_LOW_QUANTILE, n_boot: int = 200) -> pd.DataFrame:
    rows = []
    for name in CONFIGS:
        pred = cv_predict(cal, name, th_ailun, q, n_boot)
        rows.append({"config": name, **counts(cal.assign(pred=pred), "pred")})
    return pd.DataFrame(rows)


def tradeoff(cal: pd.DataFrame, th_ailun: dict, qs=Q_GRID, n_boot: int = 200) -> pd.DataFrame:
    rows = []
    for name in ("local_both", "local_rule"):
        for q in qs:
            pred = cv_predict(cal, name, th_ailun, q, n_boot)
            rows.append({"config": name, "q": q, **counts(cal.assign(pred=pred), "pred")})
    return pd.DataFrame(rows)


def loyo(cal: pd.DataFrame, q: float = C.FUSION_LOW_QUANTILE, n_boot: int = 200) -> pd.DataFrame:
    """留一年：训练 = 其余年份且不含测试年出现过的地块；本文规则（④）。"""
    rows, preds = [], []
    for y in sorted(cal["year"].unique()):
        te = cal[cal.year == y]
        tr = cal[(cal.year != y) & ~cal.pid.isin(te.pid)]
        th = JL.fit(tr, q=q, auc_min=JL.AUC_MIN, n_boot=n_boot)
        pred = JL.decide(te, th)
        preds.append(pred)
        s2 = th["witness"]["s2"]
        rows.append({"year": int(y), "n_train": len(tr), "kept": "+".join(w for w, v in th["witness"].items()
                                                                          if v["keep"]) or "无",
                     "T_s2": s2["T"], "L_s2": s2["L"], **counts(te.assign(pred=pred), "pred")})
    t = pd.DataFrame(rows)
    pooled = counts(cal.assign(pred=pd.concat(preds).reindex(cal.index)), "pred")
    t.attrs["pooled"] = pooled
    return t


def controls(b1: pd.DataFrame, cal: pd.DataFrame, th_ailun: dict, q: float = C.FUSION_LOW_QUANTILE,
             n_boot: int = 1000) -> pd.DataFrame:
    """开阔海对照（目视 no，从未参与标定）：门限用全部标定样本定。"""
    ctl = b1[(b1.group == "control") & (b1.visual == "no")]
    rows = []
    for name in CONFIGS:
        th = config_th(name, cal, th_ailun, q, n_boot)
        d = JL.decide(ctl, th)
        for y, g in ctl.groupby("year"):
            rows.append({"config": name, "year": int(y), "absent_k": int((d[g.index] == "absent").sum()),
                         "present_k": int((d[g.index] == "present").sum()), "n": len(g)})
    return pd.DataFrame(rows)


def registry_share(par: pd.DataFrame, cal: pd.DataFrame, th_ailun: dict, q: float = C.FUSION_LOW_QUANTILE,
                   n_boot: int = 1000) -> pd.DataFrame:
    """全部登记地块（2020–2025）在四种做法下的判定构成。"""
    p = par[par.year.isin(YEARS)]
    rows = []
    for name in CONFIGS:
        d = JL.decide(p, config_th(name, cal, th_ailun, q, n_boot))
        rows.append({"config": name, "n": len(p), **{k: int((d == k).sum()) for k in
                                                     ("present", "absent", "review", "insufficient")}})
    return pd.DataFrame(rows)


def dalian_md(ab, tr, ly, ct, rs) -> list[str]:
    L = ["## B 大连：四行对照（同一批标定样本，按地块 5 折，门限只用训练折）", ""]
    L += md_table(pd.DataFrame({CONFIGS[r["config"]]: fmt(r) for r in ab.to_dict("records")}).T)
    L += ["### B2 同一冤枉率水平下比较：q 取舍（交叉验证）", ""]
    tt = tr.assign(做法=tr.config.map(CONFIGS))
    L += md_table(pd.DataFrame([{"做法": r["做法"], "q": r["q"], **{k: v for k, v in fmt(r).items()
                                                                  if "放过" not in k}}
                                for r in tt.to_dict("records")]).set_index(["做法", "q"]))
    L += ["### B3 留一年检验（本文规则；训练不含测试年份、也不含测试年出现过的地块）", ""]
    L += md_table(pd.DataFrame([{"年份": r["year"], "训练样本": r["n_train"], "保留证人": r["kept"],
                                 "T_s2": round(r["T_s2"], 4), "L_s2": round(r["L_s2"], 4),
                                 "冤枉": f"{r['wrong_k']}/{r['wrong_n']}", "查出": f"{r['detect_k']}/{r['detect_n']}",
                                 "名单准确": f"{r['prec_k']}/{r['prec_n']}"} for r in ly.to_dict("records")])
                       .set_index("年份"))
    L += ["留一年合计：", ""] + md_table(pd.Series(fmt(ly.attrs["pooled"])).to_frame("留一年"))
    L += ["### B4 开阔海对照（目视 no，从未参与标定；门限用全部标定样本）", ""]
    g = ct.groupby("config")
    L += md_table(pd.DataFrame({CONFIGS[c]: {
        **{f"{y} 年查出": f"{int(r.absent_k)}/{int(r.n)}" for r in d.itertuples() for y in [r.year]},
        "合计查出": pct(d.absent_k.sum(), d.n.sum()), "合计误看到在养": pct(d.present_k.sum(), d.n.sum())}
        for c, d in g}).T.reindex([CONFIGS[c] for c in CONFIGS]))
    L += ["### B5 全部登记地块 2020–2025 的判定构成（门限用全部标定样本）", ""]
    L += md_table(pd.DataFrame({CONFIGS[r["config"]]: {
        "在养": pct(r["present"], r["n"]), "不在养": pct(r["absent"], r["n"]), "待复核": pct(r["review"], r["n"]),
        "数据不足": pct(r["insufficient"], r["n"]),
        "确定判定": pct(r["present"] + r["absent"], r["n"])} for r in rs.to_dict("records")}).T)
    return L


# ---------------- C 登记统计 ----------------
def max_run(flags: list[bool]) -> int:
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        best = max(best, cur)
    return best


def parcel_flags(par: pd.DataFrame) -> pd.DataFrame:
    p = par[par.year.isin(YEARS)].sort_values(["pid", "year"])
    rows = []
    for pid, g in p.groupby("pid"):
        dec = dict(zip(g.year, g.decision))
        seq = [dec.get(y) for y in YEARS]
        ab = [d == "absent" for d in seq]
        first = next((i for i, a in enumerate(ab) if a), None)
        recovered = first is not None and any(d == "present" for d in seq[first + 1:])
        rows.append({"pid": pid, "culture": g["culture"].iloc[0] if "culture" in g else "",
                     "sea_mode": g["sea_mode"].iloc[0] if "sea_mode" in g else "",
                     "n_absent": int(sum(ab)), "max_consecutive": max_run(ab), "recovered": bool(recovered),
                     "n_present": int(sum(d == "present" for d in seq)),
                     "n_review": int(sum(d == "review" for d in seq)),
                     "n_insufficient": int(sum(d in ("insufficient", None) for d in seq))})
    return pd.DataFrame(rows)


def note_class(note) -> str:
    s = "" if pd.isna(note) else str(note)
    if "框外" in s:
        return "框外有筏"
    if "边缘" in s:
        return "边缘有筏"
    return "框内外都没有"


def registry_md(par: pd.DataFrame, flags: pd.DataFrame, cal: pd.DataFrame, reg_props: pd.DataFrame | None) -> list[str]:
    L = ["## C 登记统计（本地门限）", ""]
    pp = par.drop_duplicates("pid")
    L += ["### C1 可筛地块按养殖方式 / 用海方式（可筛 = 筏、吊笼、网箱，非纯海底）", ""]
    tab = pp.assign(culture=pp["culture"].fillna("（空）"), sea_mode=pp["sea_mode"].fillna("（空）"))
    L += md_table(pd.crosstab(tab.culture, tab.sea_mode, margins=True))
    if "area_ha" in pp:
        L += md_table(tab.groupby("culture")["area_ha"].agg(["count", "sum", "median"]).round(1))
    if reg_props is not None and len(reg_props):
        L += ["登记属性（registry_parcels.geojson，可筛地块）：", f"字段：{', '.join(map(str, reg_props.columns))}", ""]
        for f in ("app_type", "street"):
            if f in reg_props:
                L += md_table(reg_props[f].fillna("（空）").value_counts().to_frame("地块数"))
    L += ["### C2 逐年判定（2020–2025）", ""]
    p = par[par.year.isin(YEARS)]
    L += md_table(pd.crosstab(p.year, p.decision, margins=True))
    if "level" in p:
        lv = p[p.level.fillna("") != ""]
        L += md_table(pd.crosstab(lv.year, lv.level.map(LIST_NAME).fillna(lv.level), margins=True))
    L += ["### C3 每块地六年里的标记情况", "",
          "登记里兼有底播（筏吊式、底播 / 滩涂底播）的地块，底播部分卫星看不见，没有筏不等于没养；"
          "管理结论以纯水面方式（不含底播）为主，全部地块并列给出。", ""]
    surf = flags[~flags.culture.fillna("").str.contains("底播")]
    for name, f in [(f"纯水面方式（不含底播，{len(surf)} 块）", surf), (f"全部可筛地块（{len(flags)} 块）", flags)]:
        n = len(f)
        L += [f"**{name}**", "",
              f"- 六年内至少一次判不在养：{pct((f.n_absent > 0).sum(), n)}",
              f"- 只有一年：{pct((f.n_absent == 1).sum(), n)}；两年及以上：{pct((f.n_absent >= 2).sum(), n)}",
              f"- 最长连续 ≥ 2 年：{pct((f.max_consecutive >= 2).sum(), n)}；≥ 3 年：{pct((f.max_consecutive >= 3).sum(), n)}",
              f"- 标记后某年又判在养（恢复）：{pct(f.recovered.sum(), n)}；"
              f"占被标记地块的 {pct(f.recovered.sum(), (f.n_absent > 0).sum())}",
              f"- 六年全部在养：{pct((f.n_present == 6).sum(), n)}；"
              f"有一年及以上数据不足：{pct((f.n_insufficient > 0).sum(), n)}", ""]
        L += md_table(pd.crosstab(f.n_absent, f.max_consecutive, margins=True)
                      .rename_axis(index="不在养年数", columns="最长连续"))
    ps = par[par.year.isin(YEARS) & par.pid.isin(surf.pid)]
    L += ["纯水面方式逐年不在养比例：", ""]
    L += md_table(ps.groupby("year").apply(lambda d: pct((d.decision == "absent").sum(), len(d))).to_frame("不在养"))
    L += ["按养殖方式：至少一次被标记的比例", ""]
    L += md_table(flags.assign(culture=flags.culture.fillna("（空）")).groupby("culture").apply(
        lambda d: pd.Series({"地块数": len(d), "至少一次标记": pct((d.n_absent > 0).sum(), len(d)),
                             "最长连续≥2年": pct((d.max_consecutive >= 2).sum(), len(d))})))
    L += ["### C4 随机样本里的无筏备注（判读人 r1）", ""]
    no = cal[cal.visual == "no"].assign(cls=lambda d: d["note"].map(note_class))
    L += md_table(no["cls"].value_counts().to_frame("无筏样本数").assign(
        占比=lambda d: (100 * d["无筏样本数"] / d["无筏样本数"].sum()).round(1)))
    if "decision_cv" in no:
        L += md_table(pd.crosstab(no.cls, no.decision_cv, margins=True).rename_axis(index="备注", columns="交叉验证判定"))
    return L


def load_reg_props(pids) -> pd.DataFrame | None:
    path = JS.V2
    if not Path(path).exists():
        return None
    from . import geo
    props = pd.DataFrame([f["properties"] for f in geo.load_geojson(path)["features"]])
    props["pid"] = props["pid"].astype(str)
    return props[props.pid.isin(set(map(str, pids)))].reset_index(drop=True)


# ---------------- 主流程 ----------------
def run(out: Path = OUT, skip_ailun: bool = False, n_boot: int = 1000, q: float = C.FUSION_LOW_QUANTILE) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    L = ["# 论文补充检验", ""]
    res: dict = {}
    th_ailun, src = JS.thresholds(AILUN_METRICS)
    L += [f"爱伦湾门限来源：{src}；{ {k: round(v, 5) for k, v in th_ailun.items() if k[0] in 'TL'} }", ""]

    if not skip_ailun and AILUN_COMP.exists():
        comp = pd.read_csv(AILUN_COMP)
        visual = fusion.load_visual([AILUN_HUMAN])
        a = ailun_split(comp, visual, th_ailun, n_boot=n_boot)
        a.to_csv(out / "ailun_split.csv", index=False, encoding="utf-8-sig")
        L += ailun_split_md(a)
        res["ailun"] = a
    else:
        L += ["## A 爱伦湾：跳过（没有 v4 结果或指定了 --skip-ailun）", ""]

    # 大连样本（与 jinpu_local 相同）
    comp = pd.read_csv(JL.COMPOSITE)
    comp["pid"] = comp["pid"].astype(str)
    vals = comp[["pid", "year", "m_sar", "tex_s2"]]
    b2 = JL.labels(JL.B2_KEY, JL.B2_SHEET).drop(columns=["m_sar", "tex_s2"], errors="ignore").merge(vals, on=["pid", "year"])
    cal = b2[(b2.group == "random") & b2.visual.isin(["yes", "no"])].reset_index(drop=True)
    cal["fold"] = assign_folds(cal)
    b1 = JL.labels(JL.B1_KEY, JL.B1_SHEET).drop(columns=["m_sar", "tex_s2"], errors="ignore").merge(vals, on=["pid", "year"])
    par = pd.read_csv(LOCAL_COMP) if LOCAL_COMP.exists() else None
    if par is None:
        raise FileNotFoundError(f"先跑 python -m rs_verify.jinpu_local（缺 {LOCAL_COMP}）")
    par["pid"] = par["pid"].astype(str)
    res.update(dalian(cal, b1, par, th_ailun, q=q, n_boot=n_boot, out=out))
    L += res.pop("md")

    cal_cv = cal.assign(decision_cv=cv_predict(cal, "local_rule", th_ailun, q))
    flags = parcel_flags(par)
    flags.to_csv(out / "registry_parcel_flags.csv", index=False, encoding="utf-8-sig")
    L += registry_md(par, flags, cal_cv, load_reg_props(flags.pid))
    res["flags"] = flags
    (out / "paper_checks.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print("输出目录：", out)
    return res


def dalian(cal, b1, par, th_ailun, q=C.FUSION_LOW_QUANTILE, n_boot=1000, out: Path | None = None) -> dict:
    ab = ablation(cal, th_ailun, q)
    tr = tradeoff(cal, th_ailun)
    ly = loyo(cal, q)
    ct = controls(b1, cal, th_ailun, q, n_boot)
    rs = registry_share(par, cal, th_ailun, q, n_boot)
    if out is not None:
        for name, df in [("dalian_ablation", ab), ("dalian_tradeoff", tr), ("dalian_loyo", ly),
                         ("dalian_controls", ct), ("dalian_registry_share", rs)]:
            df.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
        (out / "dalian_loyo_pooled.json").write_text(json.dumps(ly.attrs["pooled"]), encoding="utf-8")
    return {"ablation": ab, "tradeoff": tr, "loyo": ly, "controls": ct, "registry_share": rs,
            "md": dalian_md(ab, tr, ly, ct, rs)}


def main() -> None:
    ap = argparse.ArgumentParser(description="论文补充检验：爱伦湾按划分、大连四行对照与留一年、登记统计")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--skip-ailun", action="store_true")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--q", type=float, default=C.FUSION_LOW_QUANTILE)
    a = ap.parse_args()
    run(Path(a.out), skip_ailun=a.skip_ailun, n_boot=a.n_boot, q=a.q)


if __name__ == "__main__":
    main()
