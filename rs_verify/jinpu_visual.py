"""大连目视判读图集（盲判）：对照组到底空不空、名单里的地块是不是真空。

为什么：用爱伦湾门限筛大连时，开阔海对照组 70% 被判"在养"（2021 年 92/93）。两种解释——
对照组里其实有 2019 年后新建/未登记的筏架，或者门限迁移不过来——看图就能分开。

抽样（固定随机种子）：
  control         全部开阔海对照 × 2021、2024 两季（对照判"在养"比例最高 / 最低的两年）
  listed          进两级名单的全部登记地块年（整改通知 + 吊销核查）
  parcel_present  2020–2025 年判"在养"、不在名单里的登记地块年，随机 40 个
  parcel_review   同上判"待复核"的，随机 20 个
每张小图：该地块该海带季（12–5 月）最清晰的一景 Sentinel-2 真彩色，黄框 = 地块，四周留 600 m。
图上只有编号（顺序打乱），不显示分组和系统结论。

输出（outputs/jinpu_visual/）：
  jinpu_visual_page_XX.jpg   每页 36 张
  jinpu_visual_atlas.pdf     全部页合成一个 PDF（给判读人）
  jinpu_visual_sheet.csv     判读表：编号 + 空白 visual 列（yes = 框内有筏 / no = 没有 / unclear）——给判读人
  jinpu_visual_key.csv       编号 → pid、年份、分组、系统结论、指标（答案，不给判读人）
  jinpu_visual_preview.jpg   20 块对照（2021 季）的小预览，≤ 约 150 KB，给 Claude 先看
  jinpu_visual_report.md     各组数量

用法（需要 GEE，先跑完 jinpu_screen）：
  python -m rs_verify.jinpu_visual --project <PROJECT>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config as C  # noqa: E402
from . import geo  # noqa: E402
from . import jinpu_screen as S  # noqa: E402
from . import visual_sample as V  # noqa: E402

OUT = Path(C.OUTPUT_DIR) / "jinpu_visual"
COMPOSITE = S.OUT / "jinpu_composite.csv"
CTL_YEARS = (2021, 2024)
PER_PAGE = 36


def load_s2_canonical(map_path=S.PIDMAP, s2_dir: str = "data/activity_s2") -> pd.DataFrame:
    mapping = {}
    if Path(map_path).exists():
        m = pd.read_csv(map_path, dtype=str)
        mapping = dict(zip(m["old_pid"], m["new_pid"]))
    a = S.read_many([f"{s2_dir}/jinpu_s2_*.csv"])
    if mapping and len(a):
        a["pid"] = S.canon_pid(a["pid"], mapping, False)
        a = a.dropna(subset=["pid"])
    b = S.read_many([f"{s2_dir}/jinpuext_s2_*.csv"])
    if len(b):
        b["pid"] = S.canon_pid(b["pid"], mapping, True)
    return pd.concat([a, b], ignore_index=True)


def load_geoms(v2_path=S.V2, extra_path=S.EXTRA) -> dict[str, dict]:
    g = {str(f["properties"]["pid"]): f["geometry"] for f in geo.load_geojson(v2_path)["features"]}
    if Path(extra_path).exists():
        for f in geo.load_geojson(extra_path)["features"]:
            p = str(f["properties"]["pid"])
            if p.startswith("CT"):
                g[p] = f["geometry"]
    return g


def build_sample(comp: pd.DataFrame, dates: pd.DataFrame, n_present: int = 40, n_review: int = 20,
                 ctl_years=CTL_YEARS, seed: int = C.RANDOM_SEED) -> tuple[pd.DataFrame, dict]:
    c = comp.copy()
    c["pid"] = c["pid"].astype(str)
    c["level"] = c["level"].fillna("") if "level" in c else ""
    par = c["kind"] == "parcel"
    rest = c[par & (c["level"] == "") & (c["year"] >= 2020)]
    pres = rest[rest["decision"] == "present"]
    rev = rest[rest["decision"] == "review"]
    parts = {
        "control": c[(c["kind"] == "control") & c["year"].isin(ctl_years)],
        "listed": c[par & (c["level"] != "")],
        "parcel_present": pres.sample(min(n_present, len(pres)), random_state=seed),
        "parcel_review": rev.sample(min(n_review, len(rev)), random_state=seed),
    }
    s = pd.concat([d.assign(group=k) for k, d in parts.items()], ignore_index=True)
    before = s.groupby("group").size().to_dict()
    d = dates.copy()
    d["pid"] = d["pid"].astype(str)
    s = s.merge(d[["pid", "year", "date"]], on=["pid", "year"], how="inner")
    after = s.groupby("group").size().to_dict()
    s = s.sample(frac=1, random_state=seed).reset_index(drop=True)
    s.insert(0, "no", np.arange(1, len(s) + 1))
    return s, {"before": before, "after": after}


def write_pages(sample: pd.DataFrame, geoms: dict, fetch, od: Path, dpi: int = 100) -> tuple[list[Path], dict]:
    outs, cache = [], {}
    for p0 in range(0, len(sample), PER_PAGE):
        chunk = sample.iloc[p0:p0 + PER_PAGE]
        fig, axes = plt.subplots(6, 6, figsize=(14.4, 15.6))
        axes = axes.ravel()
        for ax, r in zip(axes, chunk.itertuples(index=False)):
            img = fetch(geoms[r.pid], pd.Timestamp(r.date))
            cache[r.no] = img
            if img is not None:
                ax.imshow(img)
            else:
                ax.text(0.5, 0.5, "no image", ha="center", va="center")
            ax.set_title(f"#{r.no}", fontsize=9)
            ax.axis("off")
        for ax in axes[len(chunk):]:
            ax.axis("off")
        fig.suptitle("Is there raft / longline aquaculture inside the yellow box?  "
                     "(Sentinel-2 RGB, clearest Dec–May scene)", fontsize=10)
        fig.tight_layout()
        out = od / f"jinpu_visual_page_{p0 // PER_PAGE + 1:02d}.jpg"
        fig.savefig(out, dpi=dpi, pil_kwargs={"quality": 80})
        plt.close(fig)
        outs.append(out)
        print(f"  第 {len(outs)} 页完成（到 #{int(chunk['no'].max())}）", flush=True)
    return outs, cache


def write_pdf(pages: list[Path], out: Path) -> None:
    from PIL import Image

    imgs = [Image.open(p).convert("RGB") for p in pages]
    if imgs:
        imgs[0].save(out, save_all=True, append_images=imgs[1:], resolution=100.0)


def write_preview(sample: pd.DataFrame, cache: dict, out: Path, n: int = 20, year: int = CTL_YEARS[0]) -> None:
    """对照组 n 张（编号最小的 n 个该年样本），5×4 小图，压到 ~150 KB 以内。"""
    rows = sample[(sample["group"] == "control") & (sample["year"] == year)].sort_values("no").head(n)
    fig, axes = plt.subplots(4, 5, figsize=(10, 8.4))
    axes = axes.ravel()
    for ax, r in zip(axes, rows.itertuples(index=False)):
        img = cache.get(r.no)
        if img is not None:
            ax.imshow(img)
        ax.set_title(f"#{r.no}", fontsize=8)
        ax.axis("off")
    for ax in axes[len(rows):]:
        ax.axis("off")
    fig.tight_layout()
    for q in (70, 55, 40):
        fig.savefig(out, dpi=90, pil_kwargs={"quality": q})
        if out.stat().st_size <= 150_000:
            break
    plt.close(fig)


def run(project: str | None, od: Path = OUT, composite: Path = COMPOSITE, fetch=None, **paths) -> pd.DataFrame:
    comp = pd.read_csv(composite)
    s2 = load_s2_canonical(**{k: v for k, v in paths.items() if k in ("map_path", "s2_dir")})
    dates = V.best_dates(s2)
    sample, cnt = build_sample(comp, dates)
    geoms = load_geoms(**{k: v for k, v in paths.items() if k in ("v2_path", "extra_path")})
    od.mkdir(parents=True, exist_ok=True)
    key_cols = [c for c in ["no", "pid", "year", "date", "group", "decision", "level", "m_sar", "tex_s2", "area_ha",
                            "culture", "street", "clear2km"] if c in sample]
    key = sample[key_cols].copy()
    key["date"] = pd.to_datetime(key["date"]).dt.strftime("%Y-%m-%d")
    key["visual"] = ""
    key.to_csv(od / "jinpu_visual_key.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"no": sample["no"], "visual": "", "note": ""}).to_csv(od / "jinpu_visual_sheet.csv", index=False,
                                                                        encoding="utf-8-sig")
    print(f"样本 {len(sample)} 张：{cnt['after']}（抽样时 {cnt['before']}，缺清晰光学图的已去掉）", flush=True)
    fetch = fetch or V.make_fetcher(project)
    pages, cache = write_pages(sample, geoms, fetch, od)
    write_pdf(pages, od / "jinpu_visual_atlas.pdf")
    write_preview(sample, cache, od / "jinpu_visual_preview.jpg")
    miss = sum(v is None for v in cache.values())
    rep = ["# 大连目视判读图集", "",
           f"- 样本 {len(sample)} 张，{len(pages)} 页；取图失败 {miss} 张",
           f"- 各组（抽样时）：{cnt['before']}",
           f"- 各组（有清晰光学图、进图集）：{cnt['after']}",
           "- 判读表 jinpu_visual_sheet.csv 给判读人；答案 jinpu_visual_key.csv 不给判读人",
           f"- 预览 jinpu_visual_preview.jpg：对照组 {CTL_YEARS[0]} 季前 20 个编号"]
    (od / "jinpu_visual_report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))
    return sample


def main() -> None:
    ap = argparse.ArgumentParser(description="大连目视判读图集（盲判）")
    ap.add_argument("--project", required=True)
    ap.add_argument("--outdir", default=str(OUT))
    a = ap.parse_args()
    run(a.project, Path(a.outdir))


if __name__ == "__main__":
    main()
