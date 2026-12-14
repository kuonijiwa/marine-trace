"""论文主图（第二版主线，英文标注，PNG 400 dpi，整页宽 7.2 in）。

Fig. 3  证人证据（fig3_witness.png）
  行 = 证人（雷达 m_sar / 光学 tex_s2），列 = 海湾（爱伦湾 / 大连）；有筏、无筏两组散点 + 中位数，
  画上各海湾实际使用的门限 T（实线）、L（虚线），标 AUC 及按地块整群自助 95% 区间；
  大连雷达不过证人检验，标"excluded"、不画门限。
Fig. 5  大连：门限带不走、规则带得走（fig5_transfer.png）
  (a) 四种做法的冤枉率 / 查出率（交叉验证，精确二项 95% 区间）；
  (b) q 取舍：③ 两证人都留只重定门限 vs ④ 本文规则，①② 为单点；
  (c) 开阔海对照点（从未参与标定）按年查出率。
Fig. 6  大连登记地块的逐年筛查（fig6_registry.png）
  (a) 纯水面方式地块逐年判定构成；(b) 六年里最长连续"不在养"年数，分是否后来恢复；
  (c) 按登记养殖方式：至少一年被标记 / 连续两年以上被标记的比例。

数据都来自已有结果，不重算卫星数据：
  爱伦湾 outputs/v4_fusion/fusion_composite.csv + fusion_metrics.json + data/visual/ailun_visual_human_cyj.csv
  大连   outputs/jinpu_local/（jinpu_local_cv.csv、jinpu_local_thresholds.json、jinpu_local_composite.csv）
         outputs/paper_checks/（dalian_ablation.csv、dalian_tradeoff.csv、dalian_controls.csv、registry_parcel_flags.csv）

用法：
  python -m rs_verify.paper_figs2                 # 三张都画
  python -m rs_verify.paper_figs2 --only 5 6      # 只画部分
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config as C  # noqa: E402
from . import fusion  # noqa: E402
from . import jinpu_local as JL  # noqa: E402
from . import jinpu_screen as JS  # noqa: E402
from .uncertainty import clopper_pearson  # noqa: E402

OUT = Path(C.OUTPUT_DIR) / "paper_figs2"
PC_DIR = Path(C.OUTPUT_DIR) / "paper_checks"
LOCAL_DIR = Path(C.OUTPUT_DIR) / "jinpu_local"
AILUN_COMP = Path(C.OUTPUT_DIR) / "v4_fusion" / "fusion_composite.csv"
AILUN_METRICS = Path(C.OUTPUT_DIR) / "v4_fusion" / "fusion_metrics.json"
AILUN_HUMAN = Path("data/visual/ailun_visual_human_cyj.csv")
WIDTH = 7.2                       # 整页宽（in）
YES_C, NO_C = "#1f5fa8", "#c77c00"  # 有筏 / 无筏
GREY = "#6B6B6B"
CONFIG_LABEL = {"frozen": "Ailun rule as-is", "drop_sar": "Radar dropped only",
                "local_both": "Local thresholds only", "local_rule": "Full local rule (this study)"}
CONFIG_ORDER = ["frozen", "drop_sar", "local_both", "local_rule"]
CONFIG_MARK = {"frozen": "s", "drop_sar": "D", "local_both": "^", "local_rule": "o"}
CONFIG_COLOR = {"frozen": "#8c8c8c", "drop_sar": "#8c8c8c", "local_both": "#5b7fa6", "local_rule": "#b2182b"}


def style() -> None:
    """与本项目其他图一致的版式：9/8/7 pt 三级字号、只留左下框线、400 dpi、紧边界。"""
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "axes.titleweight": "regular", "legend.frameon": False,
        "xtick.direction": "out", "ytick.direction": "out", "savefig.dpi": 400, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.8})


def letter(ax, s: str, dx: float = -0.16, dy: float = 1.04) -> None:
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def cp(k, n):
    lo, hi = clopper_pearson(int(k), int(n))
    return 100 * k / n, 100 * lo, 100 * hi


# ---------------- Fig. 3 ----------------
def ailun_sample(comp_path=AILUN_COMP, labels=AILUN_HUMAN) -> pd.DataFrame:
    comp = pd.read_csv(comp_path)
    comp["pid"] = comp["pid"].astype(str)
    v = fusion.load_visual([labels])
    if "date" in v:
        v = v[pd.to_datetime(v["date"]).dt.month.isin(C.S2_MONTHS)]
    v = v[v.visual.isin(["yes", "no"])][["pid", "year", "visual"]]
    return v.merge(comp[["pid", "year", "m_sar", "tex_s2"]], on=["pid", "year"])


def axis_cap(values) -> float | None:
    """一两个极端值把整行压扁时，返回截断上限（其余点的 99.5% 分位 × 1.15）；否则 None。"""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    hi = np.nanpercentile(v, 99.5)
    return hi * 1.15 if v.max() > 1.6 * hi else None


def strip(ax, d: pd.DataFrame, col: str, rng, cap: float | None = None) -> None:
    for i, (lab, c) in enumerate([("yes", YES_C), ("no", NO_C)]):
        y = d.loc[d.visual == lab, col].dropna().to_numpy()
        x = i + rng.uniform(-0.18, 0.18, len(y))
        over = (y > cap) if cap is not None else np.zeros(len(y), bool)
        ax.scatter(x[~over], y[~over], s=6, color=c, alpha=0.45, lw=0, zorder=2)
        if over.any():                       # 超出上限的点画成顶边上的空心三角，并标出个数和最大值
            ax.scatter(x[over], np.full(over.sum(), cap), marker="^", s=14, facecolor="white", edgecolor=c,
                       lw=0.8, zorder=3, clip_on=False)
            ax.annotate(f"{int(over.sum())} off scale\n(max {y.max():.0f})", (i, cap), textcoords="offset points",
                        xytext=(9, -3), fontsize=7, color=GREY, va="top")
        ax.plot([i - 0.28, i + 0.28], [np.median(y)] * 2, color="k", lw=1.6, zorder=3)
    ax.set_xticks([0, 1], ["Raft\nvisible", "No raft"])
    ax.set_xlim(-0.55, 1.55)


def fig3(ailun: pd.DataFrame, dalian: pd.DataFrame, th_ailun: dict, th_dalian: dict, out: Path,
         n_boot: int = 1000) -> Path:
    style()
    rng = np.random.default_rng(C.RANDOM_SEED)
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH * 0.75, 5.0), sharey="row", gridspec_kw={"wspace": 0.1,
                                                                                           "hspace": 0.5})
    bays = [("Ailun Bay", ailun, {"sar": (th_ailun["T_sar"], th_ailun["L_sar"]),
                                  "s2": (th_ailun["T_s2"], th_ailun["L_s2"])}, {"sar": True, "s2": True}),
            ("Dalian Jinpu", dalian, {w: (v["T"], v["L"]) for w, v in th_dalian["witness"].items()},
             {w: bool(v["keep"]) for w, v in th_dalian["witness"].items()})]
    rows = [("sar", "m_sar", "Radar excess over sea\n(σ⁰ ×10⁻³, annual median)"),
            ("s2", "tex_s2", "Optical texture CV\n(kelp season)")]
    for r, (w, col, ylab) in enumerate(rows):
        cap = axis_cap(pd.concat([ailun[col], dalian[col]]))
        for c, (bay, d, th, keep) in enumerate(bays):
            ax = axes[r, c]
            strip(ax, d, col, rng, cap)
            a, lo, hi = JL.auc_ci(d, col, n_boot=n_boot)
            if keep[w]:
                T, L = th[w]
                ax.axhline(T, color="k", lw=0.8, zorder=1)
                ax.axhline(L, color="k", lw=0.8, ls=(0, (3, 2)), zorder=1)
                note = f"AUC {a:.2f} ({lo:.2f}–{hi:.2f})\nkept"
            else:
                note = f"AUC {a:.2f} ({lo:.2f}–{hi:.2f})\nexcluded (lower bound ≤ {JL.AUC_MIN})"
            ax.text(0.98, 0.98, note, transform=ax.transAxes, ha="right", va="top", fontsize=8,
                    color="k" if keep[w] else "#b2182b")
            if r == 0:
                ax.set_title(f"{bay}\n{int((d.visual == 'yes').sum())} raft, {int((d.visual == 'no').sum())} no raft")
            if c == 0:
                ax.set_ylabel(ylab)
            ax.margins(y=0.04)
    for r in range(2):                       # 给右上角的 AUC 注释留出空白
        lo_, hi_ = axes[r, 0].get_ylim()
        axes[r, 0].set_ylim(lo_, hi_ + 0.32 * (hi_ - lo_))
    letter(axes[0, 0], "a", dx=-0.34)
    letter(axes[1, 0], "b", dx=-0.34)
    axes[1, 1].plot([], [], color="k", lw=0.8, label="T: ≥ T on any kept witness → farmed")
    axes[1, 1].plot([], [], color="k", lw=0.8, ls=(0, (3, 2)), label="L: < L on all kept witnesses → not farmed")
    fig.legend(*axes[1, 1].get_legend_handles_labels(), loc="upper center", ncol=1, bbox_to_anchor=(0.5, 0.02),
               fontsize=8)
    p = out / "fig3_witness.png"
    fig.savefig(p)
    return p, fig


# ---------------- Fig. 5 ----------------
def fig5(ab: pd.DataFrame, tr: pd.DataFrame, ct: pd.DataFrame, out: Path):
    style()
    fig = plt.figure(figsize=(7.0, 4.9))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.2], hspace=0.62)
    top = gs[0].subgridspec(1, 3, width_ratios=[0.62, 1, 1], wspace=0.1)
    a1, a2 = fig.add_subplot(top[0, 1]), fig.add_subplot(top[0, 2])
    bot = gs[1].subgridspec(1, 2, wspace=0.38)
    b, c = fig.add_subplot(bot[0, 0]), fig.add_subplot(bot[0, 1])
    ab = ab.set_index("config").loc[CONFIG_ORDER]
    ypos = np.arange(len(CONFIG_ORDER))[::-1]
    for ax, (k, n, xl) in [(a1, ("wrong_k", "wrong_n", "Raft-visible parcel-years\nflagged (%)")),
                           (a2, ("detect_k", "detect_n", "Raft-free parcel-years\nflagged (%)"))]:
        for y, (cfg, r) in zip(ypos, ab.iterrows()):
            est, lo, hi = cp(r[k], r[n])
            ax.errorbar(est, y, xerr=[[est - lo], [hi - est]], fmt=CONFIG_MARK[cfg], color=CONFIG_COLOR[cfg],
                        ms=5, capsize=0, lw=1)
            ax.text(hi + 1.5, y, f"{int(r[k])}/{int(r[n])}", va="center", fontsize=7, color=GREY)
        ax.set_xlabel(xl)
        ax.set_xlim(-2, 50)
        ax.set_ylim(-0.6, len(CONFIG_ORDER) - 0.4)
    a1.set_yticks(ypos, [CONFIG_LABEL[c_] for c_ in CONFIG_ORDER])
    a2.set_yticks(ypos, [])
    a1.set_title("Same Dalian sample, 5-fold CV by parcel")
    letter(a1, "a", dx=-0.95)
    # (b) 取舍
    for cfg in ("local_both", "local_rule"):
        t = tr[tr.config == cfg].sort_values("q")
        x = (100 * t.wrong_k / t.wrong_n).to_numpy()
        y = (100 * t.detect_k / t.detect_n).to_numpy()
        b.plot(x, y, marker=CONFIG_MARK[cfg], color=CONFIG_COLOR[cfg], ms=4, lw=1)
        if cfg == "local_rule":
            offs = {0.005: (5, -6), 0.01: (-38, -3), 0.02: (-34, 5), 0.05: (2, -11), 0.1: (-14, -11)}
            for xi, yi, q in zip(x, y, t.q):
                b.annotate(f"q={q:g}", (xi, yi), textcoords="offset points", xytext=offs.get(round(q, 3), (4, -9)),
                           fontsize=7, color=GREY)
    for cfg in ("frozen", "drop_sar"):
        r = ab.loc[cfg]
        b.plot(100 * r.wrong_k / r.wrong_n, 100 * r.detect_k / r.detect_n, CONFIG_MARK[cfg], color=CONFIG_COLOR[cfg],
               ms=5)
    b.text(6.2, 33, "Full local rule", color=CONFIG_COLOR["local_rule"], fontsize=8, ha="left", va="top")
    b.text(11.5, 9.5, "Local thresholds only", color=CONFIG_COLOR["local_both"], fontsize=8, ha="right")
    b.text(0.7, -5.5, "as-is / radar dropped", color=GREY, fontsize=7, ha="left")
    b.set_xlabel("Raft-visible parcel-years flagged (%)")
    b.set_ylabel("Raft-free flagged (%)")
    b.set_xlim(-0.8, 12)
    b.set_ylim(-8, 52)
    b.set_title("Trade-off across quantile q")
    letter(b, "b", dx=-0.22)
    # (c) 对照点
    years = sorted(ct.year.unique())
    w = 0.18
    for j, cfg in enumerate(CONFIG_ORDER):
        d = ct[ct.config == cfg].set_index("year").loc[years]
        for i, yr in enumerate(years):
            est, lo, hi = cp(d.loc[yr, "absent_k"], d.loc[yr, "n"])
            xx = i + (j - 1.5) * w
            c.errorbar(xx, est, yerr=[[est - lo], [hi - est]], fmt=CONFIG_MARK[cfg], color=CONFIG_COLOR[cfg],
                       ms=4.5, capsize=0, lw=1, label=CONFIG_LABEL[cfg] if i == 0 else None)
    c.set_xticks(range(len(years)), [f"{y}\n(n = {int(ct[ct.year == y].n.iloc[0])})" for y in years])
    c.set_xlim(-0.6, len(years) - 0.4)
    c.set_ylabel("Controls flagged (%)")
    c.set_ylim(-3, 100)
    c.set_title("Open-sea controls, never used to calibrate")
    c.legend(loc="upper left", fontsize=7, handletextpad=0.3, borderaxespad=0.2)
    letter(c, "c", dx=-0.22)
    p = out / "fig5_transfer.png"
    fig.savefig(p)
    return p, fig


# ---------------- Fig. 6 ----------------
def fig6(par: pd.DataFrame, flags: pd.DataFrame, out: Path):
    style()
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(WIDTH, 2.7), gridspec_kw={"wspace": 0.62,
                                                                          "width_ratios": [1.1, 1, 1]})
    surf = flags[~flags.culture.fillna("").str.contains("底播")]
    p = par[par.year.between(2020, 2025) & par.pid.astype(str).isin(surf.pid.astype(str))]
    tab = pd.crosstab(p.year, p.decision).reindex(columns=["absent", "review", "present"], fill_value=0)
    share = 100 * tab.div(tab.sum(axis=1), axis=0)
    bottom = np.zeros(len(share))
    for k, col, lab in [("absent", NO_C, "Not farmed"), ("review", "#d9d9d9", "Review"),
                        ("present", YES_C, "Farmed")]:
        a.bar(share.index, share[k], bottom=bottom, color=col, width=0.7, label=lab, edgecolor="white", lw=0.4)
        bottom += share[k].to_numpy()
    for x, v in zip(share.index, share["absent"]):
        a.text(x, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7, color="k")
    a.set_ylabel(f"Parcels (%, n = {len(surf)})")
    a.set_ylim(0, 100)
    a.set_xticks(share.index, [f"'{str(y)[2:]}" for y in share.index])
    a.set_title("Annual decisions")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=7, handlelength=1, columnspacing=0.8)
    letter(a, "a", dx=-0.3)
    # (b)
    runs = range(1, 7)
    rec = surf[surf.recovered].groupby("max_consecutive").size().reindex(runs, fill_value=0)
    norec = surf[~surf.recovered & (surf.n_absent > 0)].groupby("max_consecutive").size().reindex(runs, fill_value=0)
    b.bar(list(runs), norec, color=NO_C, width=0.7, label="Not since farmed")
    b.bar(list(runs), rec, bottom=norec, color="white", edgecolor=NO_C, hatch="////", width=0.7, lw=0.6,
          label="Farmed again later")
    b.set_xticks(list(runs))
    b.set_xlabel("Longest run of not-farmed years")
    b.set_ylabel("Parcels")
    b.set_title(f"Flagged: {int((surf.n_absent > 0).sum())}/{len(surf)}")
    b.set_ylim(0, rec.add(norec).max() * 1.05)
    b.legend(loc="center right", bbox_to_anchor=(1.1, 0.62), fontsize=7, handlelength=1.2)
    b.margins(x=0.04)
    letter(b, "b", dx=-0.3)
    # (c)
    groups = [("Surface only", surf), ("Surface + bottom sowing", flags[flags.culture.fillna("").str.contains("底播")])]
    for i, (lab, g) in enumerate(groups):
        for j, (k, m, cl) in enumerate([(g.n_absent > 0, "o", "≥ 1 year"), (g.max_consecutive >= 2, "s", "≥ 2 consecutive")]):
            est, lo, hi = cp(k.sum(), len(g))
            yy = 1 - i + (0.12 if j == 0 else -0.12)
            c.errorbar(est, yy, xerr=[[est - lo], [hi - est]], fmt=m, color="k" if j == 0 else GREY, ms=4.5,
                       capsize=0, lw=1, label=cl if i == 0 else None)
    c.set_yticks([1, 0], [f"Surface only\n(n = {len(surf)})",
                          f"Surface + bottom\nsowing (n = {len(groups[1][1])})"])
    c.set_xlim(0, 100)
    c.set_ylim(-0.6, 1.6)
    c.set_xlabel("Parcels flagged (%)")
    c.set_title("By registered culture type")
    c.legend(loc="lower right", fontsize=7, handletextpad=0.2)
    letter(c, "c", dx=-0.58)
    path = out / "fig6_registry.png"
    fig.savefig(path)
    return path, fig


# ---------------- 主流程 ----------------
def run(out: Path = OUT, only=("3", "5", "6"), n_boot: int = 1000) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    made = []
    if "3" in only:
        th_a, _ = JS.thresholds(AILUN_METRICS)
        th_d = json.loads((LOCAL_DIR / "jinpu_local_thresholds.json").read_text(encoding="utf-8"))
        dal = pd.read_csv(LOCAL_DIR / "jinpu_local_cv.csv")
        p, fig = fig3(ailun_sample(), dal, th_a, th_d, out, n_boot=n_boot)
        plt.close(fig)
        made.append(p)
    if "5" in only:
        p, fig = fig5(pd.read_csv(PC_DIR / "dalian_ablation.csv"), pd.read_csv(PC_DIR / "dalian_tradeoff.csv"),
                      pd.read_csv(PC_DIR / "dalian_controls.csv"), out)
        plt.close(fig)
        made.append(p)
    if "6" in only:
        p, fig = fig6(pd.read_csv(LOCAL_DIR / "jinpu_local_composite.csv"),
                      pd.read_csv(PC_DIR / "registry_parcel_flags.csv"), out)
        plt.close(fig)
        made.append(p)
    for p in made:
        print("已保存：", p)
    return made


def main() -> None:
    ap = argparse.ArgumentParser(description="论文主图 第二版（Fig. 3 / 5 / 6）")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--only", nargs="+", default=["3", "5", "6"])
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    run(Path(a.out), only=a.only, n_boot=a.n_boot)


if __name__ == "__main__":
    main()
