"""大连金普新区：登记地块年度筛查（爱伦湾门限，不重调）+ 开阔海对照组。

输入
  雷达  data/activity/jinpu_activity_<年>.csv（正式导出，旧编号）、data/activity/jinpuext_activity_<年>.csv（补导）
  光学  data/activity_s2/jinpu_s2_<年>.csv、data/activity_s2/jinpuext_s2_<年>.csv
  登记  registry_v2/registry_parcels.geojson（新解析，编号以它为准）
  对照  control/jinpu_extra.geojson、control/jinpu_pid_map.csv（jinpu_control 生成）
  门限  outputs/v4_fusion/fusion_metrics.json（爱伦湾 v4；没有就用论文稿里的四舍五入值）

编号：正式导出 CSV 的旧编号按 jinpu_pid_map.csv 换成新编号；补导里 N 开头的是新增地块（去掉 N 即新编号），
CT 开头的是对照组。补导文件不存在时只分析登记地块（对照组那几节跳过）。

判定与爱伦湾完全相同：雷达全年好海况景中位数 m_sar，光学海带季最清晰 5 景 25% 分位 m_s2；
任一证人 ≥ T 判在养，两个都 < L 判不在养，其余待复核；连续两季不在养 = 吊销核查。
敏感性：雷达只用 3–11 月（去掉可能有海冰的 12–2 月）。

输出（outputs/jinpu_screen/）
  jinpu_composite.csv   每块地（含对照）每年：m_sar, n_sar, tex_s2, n_s2, decision, level, 面积档 …
  jinpu_list.csv        两级名单明细（只含登记地块）
  jinpu_screen.md       汇总表（论文 4.6 节用）

用法：
  python -m rs_verify.jinpu_screen
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import annual
from . import config as C
from . import fusion
from . import geo

BASE = Path("data/registry/dalian_jinpu")
V2 = BASE / "registry_v2" / "registry_parcels.geojson"
EXTRA = BASE / "control" / "jinpu_extra.geojson"
PIDMAP = BASE / "control" / "jinpu_pid_map.csv"
METRICS = Path(C.OUTPUT_DIR) / "v4_fusion" / "fusion_metrics.json"
OUT = Path(C.OUTPUT_DIR) / "jinpu_screen"
YEARS = list(range(2019, 2026))
TH_PAPER = {"T_sar": 1.79, "L_sar": 1.05, "T_s2": 0.0207, "L_s2": 0.0144}
SIZE_BINS = [0, 1, 3, 10, np.inf]
SIZE_LABELS = ["<1 ha", "1–3 ha", "3–10 ha", "≥10 ha"]
RADAR_ALL = list(range(1, 13))
RADAR_NO_ICE = list(range(3, 12))


def read_many(patterns: list[str]) -> pd.DataFrame:
    files = sorted({f for p in patterns for f in glob.glob(p)})
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def thresholds(path: Path = METRICS) -> tuple[dict, str]:
    if Path(path).exists():
        with open(path, encoding="utf-8") as fh:
            th = json.load(fh)["thresholds"]
        return {k: float(th[k]) for k in TH_PAPER}, str(path)
    return dict(TH_PAPER), "论文稿四舍五入值（没找到 fusion_metrics.json）"


def canon_pid(pids: pd.Series, mapping: dict[str, str], from_extra: bool) -> pd.Series:
    """统一成新编号：补导 N 开头去掉 N；对照 CT 原样；正式导出旧编号查表（查不到的设为空，之后丢弃）。"""
    p = pids.astype(str)
    if from_extra:
        return p.where(~p.str.startswith("N"), p.str[1:])
    return p.map(mapping)


def load_inputs(v2_path=V2, extra_path=EXTRA, map_path=PIDMAP, act_dir="data/activity", s2_dir="data/activity_s2"):
    v2 = geo.load_geojson(v2_path)
    reg = pd.DataFrame([f["properties"] for f in v2["features"]])
    reg["pid"] = reg["pid"].astype(str)
    vis = reg["raft_visible"].astype(str).str.lower().isin(["true", "1"]) & (reg["qc"] == "ok")
    reg = reg[vis].copy()
    reg["kind"] = "parcel"
    reg["area_ha"] = pd.to_numeric(reg["area_calc_ha"], errors="coerce")

    mapping = {}
    if Path(map_path).exists():
        m = pd.read_csv(map_path, dtype=str)
        mapping = dict(zip(m["old_pid"], m["new_pid"]))
    act = read_many([f"{act_dir}/jinpu_activity_*.csv"])
    s2 = read_many([f"{s2_dir}/jinpu_s2_*.csv"])
    if mapping:
        act["pid"] = canon_pid(act["pid"], mapping, False)
        s2["pid"] = canon_pid(s2["pid"], mapping, False)
        act, s2 = act.dropna(subset=["pid"]), s2.dropna(subset=["pid"])
    act_x = read_many([f"{act_dir}/jinpuext_activity_*.csv"])
    s2_x = read_many([f"{s2_dir}/jinpuext_s2_*.csv"])
    ctl = pd.DataFrame(columns=["pid", "kind", "area_ha"])
    if len(act_x) or len(s2_x):
        if len(act_x):
            act_x["pid"] = canon_pid(act_x["pid"], mapping, True)
        if len(s2_x):
            s2_x["pid"] = canon_pid(s2_x["pid"], mapping, True)
        act, s2 = pd.concat([act, act_x], ignore_index=True), pd.concat([s2, s2_x], ignore_index=True)
        if Path(extra_path).exists():
            ex = pd.DataFrame([f["properties"] for f in geo.load_geojson(extra_path)["features"]])
            ctl = ex[ex["kind"] == "control"].copy()
            ctl["area_ha"] = pd.to_numeric(ctl["area_m2"], errors="coerce") / 1e4
    units = pd.concat([reg, ctl], ignore_index=True)
    return units, act, s2, {"n_map": len(mapping), "n_extra_rows": len(act_x) + len(s2_x)}


def composites(act: pd.DataFrame, s2: pd.DataFrame, radar_months: list[int]) -> pd.DataFrame:
    prev = C.ACTIVITY_METRIC
    C.ACTIVITY_METRIC = "abs_excess"
    try:
        a = annual.good_scenes(act)
    finally:
        C.ACTIVITY_METRIC = prev
    sar = annual.annual_composite(a, radar_months).rename(columns={"m": "m_sar", "n": "n_sar"})
    s2c = fusion.s2_annual(s2, years=annual.full_years(C.S2_MONTHS), agg="persist")
    return sar.merge(s2c, on=["pid", "year"], how="outer")


def screen(units: pd.DataFrame, comp: pd.DataFrame, th: dict, years=YEARS) -> pd.DataFrame:
    grid = pd.MultiIndex.from_product([units["pid"].astype(str).unique(), years],
                                      names=["pid", "year"]).to_frame(index=False)
    f = grid.merge(comp, on=["pid", "year"], how="left")
    f = fusion.decide(f, th)
    keep = [c for c in ["pid", "kind", "area_ha", "culture", "sea_mode", "street", "src_pid", "clear2km"] if c in units]
    f = f.merge(units[keep], on="pid", how="left")
    f["size"] = pd.cut(f["area_ha"], SIZE_BINS, labels=SIZE_LABELS, right=False)
    par = f["kind"] == "parcel"
    lst = fusion.screening_list(f[par])
    f = f.merge(lst[["pid", "year", "level"]], on=["pid", "year"], how="left")
    f["level"] = f["level"].fillna("")
    return f


def _share(d: pd.DataFrame, by: str) -> pd.DataFrame:
    t = pd.crosstab(d[by], d["decision"])
    for c in ["present", "review", "absent", "insufficient"]:
        if c not in t:
            t[c] = 0
    t = t[["present", "review", "absent", "insufficient"]]
    out = t.copy()
    n = t.sum(axis=1)
    out["n"] = n
    for c in ["present", "review", "absent"]:
        out[c + "%"] = (100 * t[c] / n).round(1)
    return out


def witness_rates(d: pd.DataFrame, th: dict, by: str) -> pd.DataFrame:
    g = d.groupby(by, observed=True)
    return pd.DataFrame({
        "n_sar": g["m_sar"].count(),
        "sar≥T%": g["m_sar"].apply(lambda x: 100 * (x.dropna() >= th["T_sar"]).mean()),
        "sar<L%": g["m_sar"].apply(lambda x: 100 * (x.dropna() < th["L_sar"]).mean()),
        "sar_p50": g["m_sar"].median(),
        "n_s2": g["tex_s2"].count(),
        "s2≥T%": g["tex_s2"].apply(lambda x: 100 * (x.dropna() >= th["T_s2"]).mean()),
        "s2<L%": g["tex_s2"].apply(lambda x: 100 * (x.dropna() < th["L_s2"]).mean()),
        "s2_p50": g["tex_s2"].median(),
    }).round(4)


def report(f: pd.DataFrame, f_ice: pd.DataFrame, th: dict, th_src: str, info: dict) -> str:
    L = []

    def t(df):
        L.extend(["```", df.to_string(), "```", ""])

    par, ctl = f[f["kind"] == "parcel"], f[f["kind"] == "control"]
    L += ["# 大连金普新区年度筛查（爱伦湾门限，不重调）", "",
          f"- 门限：{ {k: round(v, 5) for k, v in th.items()} }（来源：{th_src}）",
          f"- 登记地块 {par['pid'].nunique()} 块 × {len(YEARS)} 年；对照组 {ctl['pid'].nunique()} 块",
          f"- 旧 → 新编号对照 {info['n_map']} 条；补导数据 {info['n_extra_rows']} 行",
          f"- 缺数据的登记地块年（两个证人都没有）：{(par['decision'] == 'insufficient').sum()}", ""]
    L += ["## 1 登记地块：各年结论", ""]
    t(_share(par, "year"))
    L += ["## 2 两级名单（登记地块年）", ""]
    hit = par[par["level"] != ""]
    if len(hit):
        t(pd.crosstab(hit["year"], hit["level"], margins=True))
    else:
        L += ["（无）", ""]
    if len(ctl):
        L += ["## 3 开阔海对照组：同一套门限下的结论", "",
              "对照组是空海面：判在养 = 门限在大连会把空海面看成有筏（冤枉方向的风险）；",
              "判不在养 = 真空地能被查出的比例（爱伦湾开阔海组为 17.7%）。", ""]
        t(_share(ctl, "year"))
        L += ["对照组 7 年合计，按是否外扩 2 km 也干净分开：", ""]
        t(_share(ctl.assign(clear2km=ctl["clear2km"].astype(str)), "clear2km"))
        L += ["## 4 两个证人：登记地块 vs 对照组（看到 = ≥T，没看到 = <L）", ""]
        t(witness_rates(f, th, "kind"))
    L += ["## 5 按面积分档", "", "登记地块：", ""]
    t(_share(par, "size"))
    t(witness_rates(par, th, "size"))
    if len(ctl):
        L += ["对照组：", ""]
        t(_share(ctl, "size"))
        t(witness_rates(ctl, th, "size"))
    if "culture" in par:
        L += ["## 6 按养殖方式（登记地块）", ""]
        p2 = par.assign(culture=par["culture"].fillna("（空）"))
        t(_share(p2, "culture"))
        t(witness_rates(p2, th, "culture"))
    if "street" in par and len(hit):
        L += ["## 7 两级名单按街道", ""]
        t(pd.crosstab(hit["street"].fillna("（空）"), hit["level"], margins=True))
    L += ["## 8 不在养地块年明细（登记地块）", ""]
    cols = [c for c in ["pid", "year", "level", "area_ha", "culture", "street", "m_sar", "n_sar", "tex_s2", "n_s2"]
            if c in hit]
    if len(hit):
        t(hit[cols].sort_values(["pid", "year"]).round(4).set_index("pid"))
        rep = hit.groupby("pid")["year"].apply(lambda y: ",".join(map(str, sorted(y))))
        L += [f"进名单的地块 {rep.size} 块；两年及以上进名单的 {(hit.groupby('pid').size() >= 2).sum()} 块", ""]
    L += ["## 9 敏感性：雷达去掉 12–2 月（行 = 主结果，列 = 去冰月）", "", "登记地块：", ""]
    m = f[["pid", "year", "kind", "decision"]].merge(f_ice[["pid", "year", "decision"]], on=["pid", "year"],
                                                     suffixes=("", "_noice"))
    t(pd.crosstab(m.loc[m["kind"] == "parcel", "decision"], m.loc[m["kind"] == "parcel", "decision_noice"],
                  margins=True))
    if len(ctl):
        L += ["对照组：", ""]
        t(pd.crosstab(m.loc[m["kind"] == "control", "decision"], m.loc[m["kind"] == "control", "decision_noice"],
                      margins=True))
    return "\n".join(L)


def run(out: Path = OUT, metrics: Path = METRICS, **paths) -> pd.DataFrame:
    """paths 传给 load_inputs（v2_path, extra_path, map_path, act_dir, s2_dir），测试时用。"""
    units, act, s2, info = load_inputs(**paths)
    th, src = thresholds(metrics)
    f = screen(units, composites(act, s2, RADAR_ALL), th)
    f_ice = screen(units, composites(act, s2, RADAR_NO_ICE), th)
    out.mkdir(parents=True, exist_ok=True)
    f.drop(columns=["present", "status"], errors="ignore").to_csv(out / "jinpu_composite.csv", index=False,
                                                                  encoding="utf-8-sig")
    lst = f[(f["kind"] == "parcel") & (f["level"] != "")]
    lst.drop(columns=["present", "status"], errors="ignore").to_csv(out / "jinpu_list.csv", index=False,
                                                                    encoding="utf-8-sig")
    (out / "jinpu_screen.md").write_text(report(f, f_ice, th, src, info), encoding="utf-8")
    print(f"写出 {out}：jinpu_composite.csv（{len(f)} 行）、jinpu_list.csv（{len(lst)} 行）、jinpu_screen.md")
    return f


def main() -> None:
    ap = argparse.ArgumentParser(description="大连登记地块年度筛查 + 开阔海对照（爱伦湾门限）")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    run(Path(a.out))


if __name__ == "__main__":
    main()
