"""论文定稿图（按 Drive paper_how_to_write/论文出图规范：Times New Roman、刊印宽 170 mm、面板标 (a)(b)、
决策色与证人色全篇固定、PNG 600 dpi）。

Fig. 1  研究区（fig1_sites.png，需 GEE）：(a) 区位；(b) 爱伦湾参考养殖地块（标定 / 检验）与开阔海地块；
        (c) 大连金普新区 900 块登记地块（纯水面 / 兼底播）与开阔海对照。底图 = Sentinel-2 2025 年 1–4 月中位数真彩色。
Fig. 2  工作流（fig2_workflow.png，需 GEE）：用一块大连登记地块走一遍——(a)(b) 在养年与不在养年的 Sentinel-2 小图与登记框；
        (c) 证人值与门限；(d) 逐年三态判定与名单。
Fig. 3  证人证据（fig3_witness.png）：两海湾 × 两证人，有筏 / 无筏分布、门限、AUC。
Fig. 4  爱伦湾筛查表现（fig4_ailun.png）：(a) 测试划分 / 标定划分 / 全部的冤枉率、查出率、名单准确率；
        (b) 测试划分里有筏、无筏样本的三态构成。
Fig. 5  大连四种做法（fig5_transfer.png）。
Fig. 6  大连登记地块逐年筛查（fig6_registry.png）。

用法：
  python -m rs_verify.paper_figs3 --project <GEE 项目>            # 六张都画
  python -m rs_verify.paper_figs3 --only 3 4 5 6                  # 不需要 GEE 的四张
"""
from __future__ import annotations

import argparse
import io
import json
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from . import config as C  # noqa: E402
from . import geo  # noqa: E402
from . import jinpu_local as JL  # noqa: E402
from . import jinpu_screen as JS  # noqa: E402
from .paper_figs2 import ailun_sample, axis_cap  # noqa: E402
from .uncertainty import clopper_pearson  # noqa: E402

OUT = Path(C.OUTPUT_DIR) / "paper_figs3"
PC_DIR = Path(C.OUTPUT_DIR) / "paper_checks"
LOCAL_DIR = Path(C.OUTPUT_DIR) / "jinpu_local"
AILUN_COMP = Path(C.OUTPUT_DIR) / "v4_fusion" / "fusion_composite.csv"
AILUN_METRICS = Path(C.OUTPUT_DIR) / "v4_fusion" / "fusion_metrics.json"
AILUN_GEOMS = Path("data/claims/ailun_claim_geoms.geojson")
MM = 1 / 25.4
WIDTH = 170 * MM
# 固定配色（全篇一致）
DEC_C = {"present": "#1B9E77", "review": "#E6AB02", "absent": "#56606B", "insufficient": "#D9D9D9"}
DEC_LABEL = {"present": "Farmed", "review": "Review", "absent": "Not farmed", "insufficient": "No data"}
YES_C, NO_C = "#2166AC", "#B35806"          # 目视：有筏 / 无筏
CAL_C, TEST_C = "#7B3294", "#008837"        # 爱伦湾标定 / 检验
GREY = "#6B6B6B"
CONFIG_LABEL = {"frozen": "Ailun rule unchanged", "drop_sar": "Radar excluded only",
                "local_both": "Thresholds refitted only", "local_rule": "Witness admission + refit"}
CONFIG_ORDER = ["frozen", "drop_sar", "local_both", "local_rule"]
CONFIG_MARK = {"frozen": "s", "drop_sar": "D", "local_both": "^", "local_rule": "o"}
CONFIG_COLOR = {"frozen": "#8C8C8C", "drop_sar": "#8C8C8C", "local_both": "#4393C3", "local_rule": "#B2182B"}
LIST_NAME = {"整改通知": "single-year review list", "吊销核查": "persistent low-signal list"}


def style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Liberation Serif", "TeX Gyre Termes", "Nimbus Roman",
                       "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "legend.fontsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
        "axes.titleweight": "regular", "legend.frameon": False, "xtick.direction": "out",
        "ytick.direction": "out", "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42})


def panel(ax, s: str, dx: float = -0.12, dy: float = 1.03) -> None:
    ax.text(dx, dy, f"({s})", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def cp(k, n):
    lo, hi = clopper_pearson(int(k), int(n))
    return 100 * k / n, 100 * lo, 100 * hi


# ---------------- GEE 底图与小图 ----------------
def make_basemap_fetcher(project: str):
    import ee

    from . import gee_common as G

    G.init(project)

    def fetch(bbox, dims: int = 1400, start: str = "2025-01-01", end: str = "2025-04-30") -> np.ndarray | None:
        w, s, e, n = bbox
        box = ee.Geometry.Rectangle([w, s, e, n], proj="EPSG:4326", geodesic=False)
        col = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(box).filterDate(start, end)
               .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20)))
        rgb = col.median().select(["B4", "B3", "B2"]).visualize(min=0, max=2200, gamma=1.2)
        url = rgb.getThumbURL({"region": box, "dimensions": dims, "format": "png", "crs": "EPSG:4326"})
        try:
            with urllib.request.urlopen(url, timeout=300) as r:
                return plt.imread(io.BytesIO(r.read()), format="png")
        except Exception as ex:  # noqa: BLE001
            print("  底图取图失败：", ex)
            return None

    return fetch


def make_chip_fetcher(project: str, pad_m: float = 600):
    """单景小图（地块外扩 pad_m），返回 (图像, (w, e, s, n))，坐标为经纬度，用来叠加登记框。"""
    import ee

    from . import gee_common as G

    G.init(project)

    def fetch(geom: dict, date) -> tuple[np.ndarray | None, tuple]:
        w, s, e, n = geo.geometry_bounds(geom)
        dlon, dlat = geo._deg_per_m((s + n) / 2)
        ext = (w - pad_m * dlon, e + pad_m * dlon, s - pad_m * dlat, n + pad_m * dlat)
        box = ee.Geometry.Rectangle([ext[0], ext[2], ext[1], ext[3]], proj="EPSG:4326", geodesic=False)
        d0 = pd.Timestamp(date).strftime("%Y-%m-%d")
        d1 = (pd.Timestamp(date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        img = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(box).filterDate(d0, d1).mosaic()
        url = img.select(["B4", "B3", "B2"]).visualize(min=0, max=2500).getThumbURL(
            {"region": box, "dimensions": 512, "format": "png", "crs": "EPSG:4326"})
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return plt.imread(io.BytesIO(r.read()), format="png"), ext
        except Exception as ex:  # noqa: BLE001
            print("  小图取图失败：", ex)
            return None, ext

    return fetch


def draw_geom(ax, geom: dict, **kw) -> None:
    polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
    for rings in polys:
        xy = np.asarray(rings[0])
        if kw.get("fill"):
            ax.fill(xy[:, 0], xy[:, 1], **{k: v for k, v in kw.items() if k != "fill"})
        else:
            ax.plot(xy[:, 0], xy[:, 1], **{k: v for k, v in kw.items() if k != "fill"})


def bounds_of(geoms, pad_frac: float = 0.06):
    b = np.array([geo.geometry_bounds(g) for g in geoms])
    w, s, e, n = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    px, py = (e - w) * pad_frac, (n - s) * pad_frac
    return [w - px, s - py, e + px, n + py]


def scalebar(ax, km: float, lat: float, loc=(0.06, 0.06), color="white") -> None:
    dlon, _ = geo._deg_per_m(lat)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    xs = x0 + loc[0] * (x1 - x0)
    ys = y0 + loc[1] * (y1 - y0)
    ax.plot([xs, xs + km * 1000 * dlon], [ys, ys], color=color, lw=2, solid_capstyle="butt")
    ax.text(xs + km * 500 * dlon, ys + 0.02 * (y1 - y0), f"{km:g} km", color=color, ha="center", va="bottom",
            fontsize=7)


def lonlat_ticks(ax) -> None:
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.2f}°E"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.2f}°N"))
    ax.locator_params(nbins=3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(True)


# ---------------- Fig. 1 ----------------
def fig1(ailun_poly: pd.DataFrame, ailun_geoms: dict, dal_flags: pd.DataFrame, dal_geoms: dict,
         basemaps: dict, out: Path):
    """ailun_poly：每个多边形一行（pid, kind, split, open_sea）；dal_flags：registry_parcel_flags（含 culture）。
    basemaps：{"locator"|"ailun"|"dalian": (img, bbox)}，img 可为 None。"""
    style()
    fig = plt.figure(figsize=(WIDTH, 3.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.8, 1, 1.25], wspace=0.32)
    axs = [fig.add_subplot(gs[0, i]) for i in range(3)]
    for ax, key in zip(axs, ("locator", "ailun", "dalian")):
        img, bb = basemaps.get(key, (None, None))
        if img is not None:
            ax.imshow(img, extent=[bb[0], bb[2], bb[1], bb[3]], aspect="auto", zorder=0)
        else:
            ax.set_facecolor("#DCE6EE")
        ax.set_xlim(bb[0], bb[2])
        ax.set_ylim(bb[1], bb[3])
        ax.set_aspect(1 / np.cos(np.deg2rad((bb[1] + bb[3]) / 2)))
        lonlat_ticks(ax)
    # (a) 区位
    a = axs[0]
    for key, name in (("ailun", "Ailun Bay"), ("dalian", "Dalian Jinpu")):
        bb = basemaps[key][1]
        a.add_patch(Rectangle((bb[0], bb[1]), bb[2] - bb[0], bb[3] - bb[1], fill=False, ec="#FFD92F", lw=1.2))
        a.text(bb[0], bb[3] + 0.12, name, color="white", fontsize=7, va="bottom", ha="center")
    a.set_title("Bohai and Yellow Sea")
    panel(a, "a", dx=-0.34)
    # (b) 爱伦湾
    b = axs[1]
    farm = ailun_poly[ailun_poly.kind == "farm"]
    sea = ailun_poly[ailun_poly.open_sea.astype(bool)]
    for r in sea.itertuples():
        if r.pid in ailun_geoms:
            draw_geom(b, ailun_geoms[r.pid], color="white", lw=0.5, alpha=0.8)
    for r in farm.itertuples():
        if r.pid in ailun_geoms:
            draw_geom(b, ailun_geoms[r.pid], fill=True, color=CAL_C if r.split == "calib" else TEST_C,
                      alpha=0.85, lw=0)
    b.legend(handles=[Patch(color=CAL_C, label=f"Reference, calibration ({(farm.split == 'calib').sum()})"),
                      Patch(color=TEST_C, label=f"Reference, test ({(farm.split == 'test').sum()})"),
                      Patch(facecolor="none", edgecolor="#555555", lw=0.8, label=f"Open sea ({len(sea)})")],
             loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=6.5, handlelength=1.2, ncol=1)
    b.set_title("Ailun Bay (calibration and test)")
    scalebar(b, 2, np.mean(b.get_ylim()), loc=(0.62, 0.92))
    panel(b, "b", dx=-0.3)
    # (c) 大连
    c = axs[2]
    bottom = set(dal_flags.loc[dal_flags.culture.fillna("").str.contains("底播"), "pid"].astype(str))
    for pid, g in dal_geoms.items():
        if pid.startswith("CT"):
            draw_geom(c, g, color="white", lw=0.5, alpha=0.9)
        else:
            draw_geom(c, g, fill=True, color="#F46D43" if pid in bottom else "#FEE08B", alpha=0.9, lw=0)
    n_ct = sum(p.startswith("CT") for p in dal_geoms)
    n_par = len(dal_geoms) - n_ct
    c.legend(handles=[Patch(color="#FEE08B", label=f"Registered, surface culture ({n_par - len(bottom)})"),
                      Patch(color="#F46D43", label=f"Registered, surface + bottom ({len(bottom)})"),
                      Patch(facecolor="none", edgecolor="#555555", lw=0.8, label=f"Open-sea controls ({n_ct})")],
             loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=6.5, handlelength=1.2, ncol=1)
    c.set_title("Dalian Jinpu (registry test)")
    scalebar(c, 10, np.mean(c.get_ylim()), loc=(0.06, 0.84))
    panel(c, "c", dx=-0.25)
    p = out / "fig1_sites.png"
    fig.savefig(p)
    return p, fig


# ---------------- Fig. 2 ----------------
def pick_example(par: pd.DataFrame, flags: pd.DataFrame, dates: pd.DataFrame) -> str | None:
    """纯水面地块：前两年在养、之后连续 ≥2 年不在养、两头年份都有清晰光学景；面积 3–30 ha。"""
    surf = flags[~flags.culture.fillna("").str.contains("底播") & (flags.max_consecutive >= 2)]
    has = set(zip(dates.pid.astype(str), dates.year.astype(int)))
    best, score = None, -1.0
    for pid in surf.pid.astype(str):
        d = par[(par.pid.astype(str) == pid) & par.year.between(2020, 2025)].sort_values("year")
        if not d.area_ha.between(3, 30).all():
            continue
        seq = d.decision.tolist()
        yrs = d.year.astype(int).tolist()
        if len(seq) < 6 or seq[:2] != ["present", "present"]:
            continue
        ab = [y for y, s in zip(yrs, seq) if s == "absent"]
        if len(ab) < 2 or not all((pid, y) in has for y in (yrs[0], ab[-1])):
            continue
        contrast = float(d.tex_s2.iloc[:2].mean() - d.loc[d.decision == "absent", "tex_s2"].mean())
        if contrast > score:
            best, score = pid, contrast
    return best


def fig2(case: pd.DataFrame, th: dict, chips: dict, geom: dict, out: Path):
    """case：该地块 2020–2025 每年一行（year, tex_s2, m_sar, decision, level）；chips：{year: (img, ext)}。
    (d) 色块下方 S = 单年疑似无筏复核名单，P = 持续低信号优先核查名单（图注说明）。"""
    style()
    fig = plt.figure(figsize=(WIDTH, 2.1))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1.45, 1.3], wspace=0.62)
    yrs = sorted(chips)
    for i, y in enumerate(yrs[:2]):
        ax = fig.add_subplot(gs[0, i])
        img, ext = chips[y]
        if img is not None:
            ax.imshow(img, extent=ext, aspect="auto")
        else:
            ax.set_facecolor("#DCE6EE")
        draw_geom(ax, geom, color="#FFD92F", lw=1.2)
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.set_aspect(1 / np.cos(np.deg2rad((ext[2] + ext[3]) / 2)))
        ax.set_anchor("N")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
        dec = case.set_index("year").loc[y, "decision"]
        ax.set_title(f"({'ab'[i]}) {y}: {DEC_LABEL[dec].lower()}", fontweight="bold")
    ax = fig.add_subplot(gs[0, 2])
    w = th["witness"]["s2"]
    ax.plot(case.year, case.tex_s2, "o-", color="k", ms=3.5, lw=0.8)
    ax.axhline(w["T"], color="k", lw=0.6)
    ax.axhline(w["L"], color="k", lw=0.6, ls=(0, (3, 2)))
    ax.text(case.year.max() + 0.35, w["T"], "T", va="center", fontsize=7)
    ax.text(case.year.max() + 0.35, w["L"], "L", va="center", fontsize=7)
    ax.set_ylabel("Optical texture CV")
    ax.set_xticks(case.year, [f"'{str(y)[2:]}" for y in case.year])
    ax.set_title("(c) Admitted witness", fontweight="bold")
    ax.margins(x=0.08, y=0.15)
    ax = fig.add_subplot(gs[0, 3])
    for i, r in enumerate(case.itertuples()):
        ax.add_patch(Rectangle((i, 0.45), 0.9, 1, color=DEC_C[r.decision]))
        lv = LIST_NAME.get(r.level, "") if isinstance(r.level, str) else ""
        if lv:
            ax.text(i + 0.45, 0.3, "P" if "persistent" in lv else "S", ha="center", va="top", fontsize=7)
    ax.set_xlim(-0.1, len(case))
    ax.set_ylim(0.05, 1.5)
    ax.set_xticks(np.arange(len(case)) + 0.45, [f"'{str(y)[2:]}" for y in case.year])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_title("(d) Decision and list", fontweight="bold")
    ax.legend(handles=[Patch(color=DEC_C[k], label=DEC_LABEL[k]) for k in ("present", "review", "absent")],
              loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=6.5, handlelength=0.9,
              columnspacing=0.5, handletextpad=0.3)
    p = out / "fig2_workflow.png"
    fig.savefig(p)
    return p, fig


# ---------------- Fig. 3 ----------------
def strip(ax, d, col, rng, cap=None):
    for i, (lab, c) in enumerate([("yes", YES_C), ("no", NO_C)]):
        y = d.loc[d.visual == lab, col].dropna().to_numpy()
        x = i + rng.uniform(-0.18, 0.18, len(y))
        over = (y > cap) if cap is not None else np.zeros(len(y), bool)
        ax.scatter(x[~over], y[~over], s=5, color=c, alpha=0.45, lw=0, zorder=2)
        if over.any():
            ax.scatter(x[over], np.full(over.sum(), cap), marker="^", s=12, facecolor="white", edgecolor=c,
                       lw=0.7, zorder=3, clip_on=False)
            ax.annotate(f"{int(over.sum())} off scale (max {y.max():.0f})", (i, cap), textcoords="offset points",
                        xytext=(7, -2), fontsize=6.5, color=GREY, va="top")
        ax.plot([i - 0.28, i + 0.28], [np.median(y)] * 2, color="k", lw=1.4, zorder=3)
    ax.set_xticks([0, 1], ["Raft visible", "No raft"])
    ax.set_xlim(-0.55, 1.55)


def fig3(ailun, dalian, th_ailun, th_dalian, out: Path, n_boot: int = 1000):
    style()
    rng = np.random.default_rng(C.RANDOM_SEED)
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH * 0.72, 4.3), sharey="row",
                             gridspec_kw={"wspace": 0.08, "hspace": 0.42})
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
                ax.axhline(th[w][0], color="k", lw=0.6, zorder=1)
                ax.axhline(th[w][1], color="k", lw=0.6, ls=(0, (3, 2)), zorder=1)
                note = f"AUC {a:.2f} ({lo:.2f}–{hi:.2f}), admitted"
            else:
                note = f"AUC {a:.2f} ({lo:.2f}–{hi:.2f}), not admitted"
            ax.text(0.98, 0.98, note, transform=ax.transAxes, ha="right", va="top", fontsize=7)
            if r == 0:
                ax.set_title(f"{bay}: {int((d.visual == 'yes').sum())} raft, {int((d.visual == 'no').sum())} no raft")
            if c == 0:
                ax.set_ylabel(ylab)
            ax.margins(y=0.04)
    for r in range(2):
        lo_, hi_ = axes[r, 0].get_ylim()
        axes[r, 0].set_ylim(lo_, hi_ + 0.22 * (hi_ - lo_))
    panel(axes[0, 0], "a", dx=-0.36)
    panel(axes[1, 0], "b", dx=-0.36)
    fig.legend(handles=[Line2D([], [], color="k", lw=0.6, label="T (farmed if any admitted witness ≥ T)"),
                        Line2D([], [], color="k", lw=0.6, ls=(0, (3, 2)),
                               label="L (not farmed if every admitted witness < L)")],
               loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2, fontsize=7)
    p = out / "fig3_witness.png"
    fig.savefig(p)
    return p, fig


# ---------------- Fig. 4 ----------------
AILUN_ROWS = [("真有筏→进名单（一季规则，冤枉率）", "Rafted listed (false flag)"),
              ("真无筏→进名单（一季规则，查出率）", "Raft-free listed (detection)"),
              ("名单中确为空（一季规则）", "Listed that are raft-free"),
              ("真有筏→吊销核查（两季规则，冤枉率）", "Rafted on persistent list"),
              ("真无筏→吊销核查（两季规则，查出率）", "Raft-free on persistent list")]


def fig4(split: pd.DataFrame, out: Path):
    style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH * 0.97, 2.5), gridspec_kw={"width_ratios": [1.45, 1], "wspace": 0.55})
    subsets = [("测试划分", "Test parcels", TEST_C, "o"), ("标定划分", "Calibration parcels", CAL_C, "s"),
               ("全部", "All parcels", "k", "D")]
    ypos = np.arange(len(AILUN_ROWS))[::-1]
    for j, (key, lab, col, m) in enumerate(subsets):
        d = split[split.subset == key].set_index("指标")
        for y, (cn, _) in zip(ypos, AILUN_ROWS):
            r = d.loc[cn]
            est, lo, hi = cp(r.numerator, r.denominator)
            yy = y + (1 - j) * 0.22
            a.errorbar(est, yy, xerr=[[est - lo], [hi - est]], fmt=m, color=col, ms=3.5, capsize=0, lw=0.8,
                       label=lab if y == ypos[0] else None)
            if key == "测试划分":
                a.text(103, yy, f"{int(r.numerator)}/{int(r.denominator)}", va="center", fontsize=6.5, color=col)
    a.set_yticks(ypos, [e for _, e in AILUN_ROWS])
    a.set_xlim(-3, 100)
    a.set_xlabel("Parcel-years (%)")
    a.set_title("Ailun Bay, human visual labels")
    a.legend(loc="lower right", bbox_to_anchor=(1.0, 0.18), fontsize=6.5, handletextpad=0.2)
    panel(a, "a", dx=-0.62)
    # (b) 测试划分三态构成
    d = split[split.subset == "测试划分"].set_index("指标")
    n_yes = int(d.loc["真有筏→判在养", "denominator"])
    n_no = int(d.loc["真无筏→判在养（放过）", "denominator"])
    yes = {"present": int(d.loc["真有筏→判在养", "numerator"]),
           "absent": int(d.loc[AILUN_ROWS[0][0], "numerator"])}
    no = {"present": int(d.loc["真无筏→判在养（放过）", "numerator"]),
          "absent": int(d.loc[AILUN_ROWS[1][0], "numerator"])}
    yes["review"] = n_yes - yes["present"] - yes["absent"]
    no["review"] = n_no - no["present"] - no["absent"]
    for i, (lab, cnt, n) in enumerate([("Raft visible", yes, n_yes), ("No raft", no, n_no)]):
        left = 0.0
        for k in ("present", "review", "absent"):
            v = 100 * cnt[k] / n
            b.barh(1 - i, v, left=left, color=DEC_C[k], height=0.55, edgecolor="white", lw=0.4,
                   label=DEC_LABEL[k] if i == 0 else None)
            if cnt[k]:
                b.text(left + v / 2, 1 - i, str(cnt[k]), ha="center", va="center", fontsize=7,
                       color="white" if k != "review" else "k")
            left += v
    b.set_yticks([1, 0], [f"Raft visible\n(n = {n_yes})", f"No raft\n(n = {n_no})"])
    b.set_xlim(0, 100)
    b.set_xlabel("Parcel-years (%)")
    b.set_title("Decisions on test parcels")
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=3, fontsize=6.5, handlelength=1,
             columnspacing=0.8)
    panel(b, "b", dx=-0.4)
    p = out / "fig4_ailun.png"
    fig.savefig(p)
    return p, fig


# ---------------- Fig. 5 ----------------
def fig5(ab, tr, ct, out: Path):
    style()
    fig = plt.figure(figsize=(WIDTH, 4.3))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.2], hspace=0.6)
    top = gs[0].subgridspec(1, 3, width_ratios=[0.7, 1, 1], wspace=0.1)
    a1, a2 = fig.add_subplot(top[0, 1]), fig.add_subplot(top[0, 2])
    bot = gs[1].subgridspec(1, 2, wspace=0.35)
    b, c = fig.add_subplot(bot[0, 0]), fig.add_subplot(bot[0, 1])
    ab = ab.set_index("config").loc[CONFIG_ORDER]
    ypos = np.arange(len(CONFIG_ORDER))[::-1]
    for ax, (k, n, xl) in [(a1, ("wrong_k", "wrong_n", "Rafted parcel-years listed (%)")),
                           (a2, ("detect_k", "detect_n", "Raft-free parcel-years listed (%)"))]:
        for y, (cfg, r) in zip(ypos, ab.iterrows()):
            est, lo, hi = cp(r[k], r[n])
            ax.errorbar(est, y, xerr=[[est - lo], [hi - est]], fmt=CONFIG_MARK[cfg], color=CONFIG_COLOR[cfg],
                        ms=4.5, capsize=0, lw=0.9)
            ax.text(hi + 1.5, y, f"{int(r[k])}/{int(r[n])}", va="center", fontsize=7, color=GREY)
        ax.set_xlabel(xl)
        ax.set_xlim(-2, 50)
        ax.set_ylim(-0.6, len(CONFIG_ORDER) - 0.4)
    a1.set_yticks(ypos, [CONFIG_LABEL[c_] for c_ in CONFIG_ORDER])
    a2.set_yticks(ypos, [])
    a1.set_title("Dalian sample, five-fold cross-validation by parcel")
    panel(a1, "a", dx=-0.8)
    for cfg in ("local_both", "local_rule"):
        t = tr[tr.config == cfg].sort_values("q")
        x = (100 * t.wrong_k / t.wrong_n).to_numpy()
        y = (100 * t.detect_k / t.detect_n).to_numpy()
        b.plot(x, y, marker=CONFIG_MARK[cfg], color=CONFIG_COLOR[cfg], ms=3.5, lw=0.9)
        if cfg == "local_rule":
            offs = {0.005: (5, -6), 0.01: (6, -4), 0.02: (-30, 5), 0.05: (2, -11), 0.1: (-14, -11)}
            for xi, yi, q in zip(x, y, t.q):
                b.annotate(f"q = {q:g}", (xi, yi), textcoords="offset points", xytext=offs.get(round(q, 3), (4, -9)),
                           fontsize=6.5, color=GREY)
    for cfg in ("frozen", "drop_sar"):
        r = ab.loc[cfg]
        b.plot(100 * r.wrong_k / r.wrong_n, 100 * r.detect_k / r.detect_n, CONFIG_MARK[cfg],
               color=CONFIG_COLOR[cfg], ms=4.5)
    b.text(6.3, 33, CONFIG_LABEL["local_rule"], color=CONFIG_COLOR["local_rule"], fontsize=7.5, va="top")
    b.text(11.8, 9.5, CONFIG_LABEL["local_both"], color=CONFIG_COLOR["local_both"], fontsize=7.5, ha="right")
    b.text(0.7, -5.5, "Unchanged / radar excluded only", color=GREY, fontsize=6.5)
    b.set_xlabel("Rafted parcel-years listed (%)")
    b.set_ylabel("Raft-free parcel-years listed (%)")
    b.set_xlim(-0.8, 12.5)
    b.set_ylim(-8, 52)
    b.set_title("Trade-off across the lower-threshold quantile q")
    panel(b, "b", dx=-0.2)
    years = sorted(ct.year.unique())
    w = 0.18
    for j, cfg in enumerate(CONFIG_ORDER):
        d = ct[ct.config == cfg].set_index("year").loc[years]
        for i, yr in enumerate(years):
            est, lo, hi = cp(d.loc[yr, "absent_k"], d.loc[yr, "n"])
            c.errorbar(i + (j - 1.5) * w, est, yerr=[[est - lo], [hi - est]], fmt=CONFIG_MARK[cfg],
                       color=CONFIG_COLOR[cfg], ms=4, capsize=0, lw=0.9, label=CONFIG_LABEL[cfg] if i == 0 else None)
    c.set_xticks(range(len(years)), [f"{y} (n = {int(ct[ct.year == y].n.iloc[0])})" for y in years])
    c.set_xlim(-0.6, len(years) - 0.4)
    c.set_ylabel("Controls listed as not farmed (%)")
    c.set_ylim(-3, 100)
    c.set_title("Open-sea controls not used in calibration")
    c.legend(loc="upper left", fontsize=6.5, handletextpad=0.3, borderaxespad=0.2)
    panel(c, "c", dx=-0.27)
    p = out / "fig5_transfer.png"
    fig.savefig(p)
    return p, fig


# ---------------- Fig. 6 ----------------
def fig6(par, flags, out: Path):
    style()
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(WIDTH, 2.5), gridspec_kw={"wspace": 0.6,
                                                                          "width_ratios": [1.1, 1, 1]})
    surf = flags[~flags.culture.fillna("").str.contains("底播")]
    p = par[par.year.between(2020, 2025) & par.pid.astype(str).isin(surf.pid.astype(str))]
    tab = pd.crosstab(p.year, p.decision).reindex(columns=["absent", "review", "present"], fill_value=0)
    share = 100 * tab.div(tab.sum(axis=1), axis=0)
    bottom = np.zeros(len(share))
    for k in ("absent", "review", "present"):
        a.bar(share.index, share[k], bottom=bottom, color=DEC_C[k], width=0.7, label=DEC_LABEL[k],
              edgecolor="white", lw=0.4)
        bottom += share[k].to_numpy()
    for x, v in zip(share.index, share["absent"]):
        a.text(x, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=6.5)
    a.set_ylabel(f"Parcels (%, n = {len(surf)})")
    a.set_ylim(0, 100)
    a.set_xticks(share.index, [f"'{str(y)[2:]}" for y in share.index])
    a.set_title("Annual decisions")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=6.5, handlelength=1,
             columnspacing=0.7)
    panel(a, "a", dx=-0.32)
    runs = range(1, 7)
    rec = surf[surf.recovered].groupby("max_consecutive").size().reindex(runs, fill_value=0)
    norec = surf[~surf.recovered & (surf.n_absent > 0)].groupby("max_consecutive").size().reindex(runs, fill_value=0)
    b.bar(list(runs), norec, color=DEC_C["absent"], width=0.7, label="Not farmed again")
    b.bar(list(runs), rec, bottom=norec, color="white", edgecolor=DEC_C["absent"], hatch="////", width=0.7, lw=0.6,
          label="Farmed again later")
    b.set_xticks(list(runs))
    b.set_xlabel("Longest run of not-farmed years")
    b.set_ylabel("Parcels")
    b.set_title(f"Flagged parcels: {int((surf.n_absent > 0).sum())}/{len(surf)}")
    b.set_ylim(0, rec.add(norec).max() * 1.05)
    b.legend(loc="center right", bbox_to_anchor=(1.1, 0.62), fontsize=6.5, handlelength=1.2)
    panel(b, "b", dx=-0.32)
    bot = flags[flags.culture.fillna("").str.contains("底播")]
    for i, g in enumerate((surf, bot)):
        for j, (k, m, cl) in enumerate([(g.n_absent > 0, "o", "≥ 1 year"),
                                        (g.max_consecutive >= 2, "s", "≥ 2 consecutive years")]):
            est, lo, hi = cp(k.sum(), len(g))
            c.errorbar(est, 1 - i + (0.12 if j == 0 else -0.12), xerr=[[est - lo], [hi - est]], fmt=m,
                       color="k" if j == 0 else GREY, ms=4, capsize=0, lw=0.9, label=cl if i == 0 else None)
    c.set_yticks([1, 0], [f"Surface culture\n(n = {len(surf)})", f"Surface + bottom\nsowing (n = {len(bot)})"])
    c.set_xlim(0, 100)
    c.set_ylim(-0.6, 1.6)
    c.set_xlabel("Parcels flagged (%)")
    c.set_title("By registered culture type")
    c.legend(loc="lower right", fontsize=6.5, handletextpad=0.2)
    panel(c, "c", dx=-0.6)
    path = out / "fig6_registry.png"
    fig.savefig(path)
    return path, fig


# ---------------- 主流程 ----------------
def run(out: Path = OUT, only=("1", "2", "3", "4", "5", "6"), project: str | None = None, n_boot: int = 1000):
    out.mkdir(parents=True, exist_ok=True)
    made = []
    par = pd.read_csv(LOCAL_DIR / "jinpu_local_composite.csv")
    par["pid"] = par["pid"].astype(str)
    flags = pd.read_csv(PC_DIR / "registry_parcel_flags.csv")
    flags["pid"] = flags["pid"].astype(str)
    th_d = json.loads((LOCAL_DIR / "jinpu_local_thresholds.json").read_text(encoding="utf-8"))
    th_a, _ = JS.thresholds(AILUN_METRICS)
    if ("1" in only or "2" in only) and not project:
        print("Fig. 1、2 需要 --project（GEE），跳过")
        only = [o for o in only if o not in ("1", "2")]
    if "1" in only:
        from .jinpu_visual import load_geoms
        comp = pd.read_csv(AILUN_COMP)
        comp["pid"] = comp["pid"].astype(str)
        poly = comp.drop_duplicates("pid")[["pid", "kind", "split", "open_sea"]]
        ag = {str(f["properties"]["pid"]): f["geometry"] for f in geo.load_geojson(AILUN_GEOMS)["features"]}
        ag = {k: v for k, v in ag.items() if k in set(poly.pid)}
        dg = load_geoms()
        keep = set(flags.pid) | {p for p in dg if p.startswith("CT")}
        dg = {k: v for k, v in dg.items() if k in keep}
        fetch = make_basemap_fetcher(project)
        bb_a = bounds_of([ag[p] for p in poly[(poly.kind == "farm") | poly.open_sea.astype(bool)].pid if p in ag])
        bb_d = bounds_of(list(dg.values()))
        bb_l = [118.0, 35.5, 124.5, 41.0]
        maps = {"locator": (fetch(bb_l, dims=900), bb_l), "ailun": (fetch(bb_a), bb_a), "dalian": (fetch(bb_d), bb_d)}
        p, fig = fig1(poly, ag, flags, dg, maps, out)
        plt.close(fig)
        made.append(p)
    if "2" in only:
        from .jinpu_visual import load_geoms, load_s2_canonical
        from .visual_sample import best_dates
        dates = best_dates(load_s2_canonical())
        dates["pid"] = dates["pid"].astype(str)
        pid = pick_example(par, flags, dates)
        print("Fig. 2 示例地块：", pid)
        if pid:
            case = par[(par.pid == pid) & par.year.between(2020, 2025)].sort_values("year")
            geom = load_geoms()[pid]
            fetch = make_chip_fetcher(project)
            ab = case.loc[case.decision == "absent", "year"].astype(int).tolist()
            chips = {}
            for y in (int(case.year.min()), ab[-1]):
                dt = dates[(dates.pid == pid) & (dates.year == y)].date.iloc[0]
                chips[y] = fetch(geom, dt)
            p, fig = fig2(case, th_d, chips, geom, out)
            plt.close(fig)
            made.append(p)
            (out / "fig2_example.txt").write_text(f"pid={pid}\n" + case.to_csv(index=False), encoding="utf-8")
    if "3" in only:
        dal = pd.read_csv(LOCAL_DIR / "jinpu_local_cv.csv")
        p, fig = fig3(ailun_sample(), dal, th_a, th_d, out, n_boot=n_boot)
        plt.close(fig)
        made.append(p)
    if "4" in only:
        p, fig = fig4(pd.read_csv(PC_DIR / "ailun_split.csv"), out)
        plt.close(fig)
        made.append(p)
    if "5" in only:
        p, fig = fig5(pd.read_csv(PC_DIR / "dalian_ablation.csv"), pd.read_csv(PC_DIR / "dalian_tradeoff.csv"),
                      pd.read_csv(PC_DIR / "dalian_controls.csv"), out)
        plt.close(fig)
        made.append(p)
    if "6" in only:
        p, fig = fig6(par, flags, out)
        plt.close(fig)
        made.append(p)
    for p in made:
        print("已保存：", p)
    return made


def main() -> None:
    ap = argparse.ArgumentParser(description="论文定稿图 Fig. 1–6")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--only", nargs="+", default=["1", "2", "3", "4", "5", "6"])
    ap.add_argument("--project", default=None, help="GEE 项目（Fig. 1、2 需要）")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    run(Path(a.out), only=a.only, project=a.project, n_boot=a.n_boot)


if __name__ == "__main__":
    main()
