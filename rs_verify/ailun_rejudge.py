"""爱伦湾目视真值由人重判：生成盲判图集 + 带下拉的判读表。

为什么：论文表 1 的 226 个目视真值（有筏 114 / 无筏 112）出自 data/visual/ailun_visual_round1/2.csv，
那两轮是 Claude 看图判的（blind2_key.csv 里的 rater1_claude 列）。人工盲判 50 张与它的有/无一致率 97.6%
（Kappa 0.95），标签可靠，但论文的主要真值应当由人判读，Claude 只作为比对。

样本：两轮判读合并（同一地块年以后一轮为准），只取海带季（12–5 月）影像上的——与 fusion.evaluate 的口径相同，
共 253 张（Claude 判 yes 114、no 112、unclear 27）；去掉判读人已在 50 张盲判（blind2_key.csv）里判过的，
其余全部重判（Claude 判 unclear 的也放进来，人能判出有无的可以补进真值）。
每张图用当年判读时的同一景（date 列），这样人和 Claude 的结论直接可比。顺序打乱，编号 A001 起。

输出（outputs/ailun_rejudge/）：
  ailun_rejudge_page_XX.jpg、ailun_rejudge_atlas.pdf   图集（给判读人）
  ailun_rejudge_sheet.xlsx                              判读表：visual / note 都是下拉（给判读人）
                                                        （没有 openpyxl 时改出 ailun_rejudge_sheet.csv）
  ailun_rejudge_key.csv                                 编号 → pid、年份、日期、组别、Claude 原判（答案，不给判读人）
  ailun_rejudge_report.md

用法（需要 GEE 取缩略图）：
  python -m rs_verify.ailun_rejudge --project <PROJECT>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import fusion
from . import geo
from . import jinpu_visual as JV
from . import visual_sample as V

OUT = Path(C.OUTPUT_DIR) / "ailun_rejudge"
ROUNDS = ("data/visual/ailun_visual_round1.csv", "data/visual/ailun_visual_round2.csv")
BLIND = Path("data/visual/blind2_key.csv")
GEOMS = Path("data/claims/ailun_claim_geoms.geojson")
VISUAL_OPTIONS = ["yes", "no", "unclear"]
NOTE_OPTIONS = ["池塘", "港池", "近岸", "框外有筏", "远处有筏", "边缘有筏", "云", "太小", "耀斑", "网箱"]


def build_sample(rounds=ROUNDS, blind=BLIND, seed: int = C.RANDOM_SEED + 3) -> tuple[pd.DataFrame, dict]:
    vis = fusion.load_visual(list(rounds))
    vis["date"] = pd.to_datetime(vis["date"])
    season = vis[vis["date"].dt.month.isin(C.S2_MONTHS)].copy()
    done = pd.read_csv(blind)
    seen = set(zip(done["pid"].astype(str), done["year"]))
    rest = season[[(p, y) not in seen for p, y in zip(season["pid"], season["year"])]]
    s = rest.sample(frac=1, random_state=seed).reset_index(drop=True)
    s = s.rename(columns={"no": "round_no"})  # 原两轮各自的编号，留着便于对照
    s.insert(0, "no", [f"A{i:03d}" for i in range(1, len(s) + 1)])
    s = s.rename(columns={"visual": "claude_visual"})
    info = {"season": len(season), "season_by_label": season["visual"].value_counts().to_dict(),
            "done_in_blind50": len(season) - len(rest), "to_judge": len(s),
            "to_judge_by_claude": s["claude_visual"].value_counts().to_dict(),
            "to_judge_by_group": s["group"].value_counts().to_dict() if "group" in s else {}}
    return s, info


def write_sheet_xlsx(path: Path, numbers: list, atlas: str, save_as: str) -> Path:
    """判读表：visual 下拉（只能 yes/no/unclear），note 下拉（也可手打），带「说明」页。没有 openpyxl 就写 CSV。"""
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
        from openpyxl.worksheet.datavalidation import DataValidation
    except ImportError:
        out = Path(path).with_suffix(".csv")
        pd.DataFrame({"no": numbers, "visual": "", "note": ""}).to_csv(out, index=False, encoding="utf-8-sig")
        return out
    F = "Arial"
    thin = Side(style="thin", color="BFBFBF")
    box = Border(left=thin, right=thin, top=thin, bottom=thin)
    fill_in = PatternFill("solid", start_color="FFF2CC")
    wb = Workbook()
    ws = wb.active
    ws.title = "判读表"
    for j, h in enumerate(["编号 no", "visual（框内有无养殖设施）", "note（特殊情况，可不填）"], 1):
        c = ws.cell(row=1, column=j, value=h)
        c.font = Font(name=F, bold=True)
        c.fill = PatternFill("solid", start_color="D9E1F2")
        c.border = box
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for i, n in enumerate(numbers, 2):
        a = ws.cell(row=i, column=1, value=n)
        a.font, a.border, a.alignment = Font(name=F), box, Alignment(horizontal="center")
        for j in (2, 3):
            c = ws.cell(row=i, column=j)
            c.font, c.fill, c.border, c.alignment = Font(name=F), fill_in, box, Alignment(horizontal="center")
    last = len(numbers) + 1
    for col, w in (("A", 10), ("B", 26), ("C", 26)):
        ws.column_dimensions[col].width = w
    ws.row_dimensions[1].height = 32
    ws.freeze_panes = "A2"
    opt = wb.create_sheet("选项")
    opt["A1"], opt["B1"] = "visual", "note"
    for k, v in enumerate(VISUAL_OPTIONS, 2):
        opt.cell(row=k, column=1, value=v)
    for k, v in enumerate(NOTE_OPTIONS, 2):
        opt.cell(row=k, column=2, value=v)
    opt.sheet_state = "hidden"
    dv1 = DataValidation(type="list", formula1=f"='选项'!$A$2:$A${1 + len(VISUAL_OPTIONS)}", allow_blank=True)
    dv1.error, dv1.errorTitle = "只能选 yes / no / unclear", "visual"
    dv1.prompt, dv1.promptTitle = "yes = 框内有养殖设施；no = 均匀水面；unclear = 看不清", "visual"
    dv1.showErrorMessage = dv1.showInputMessage = True
    dv2 = DataValidation(type="list", formula1=f"='选项'!$B$2:$B${1 + len(NOTE_OPTIONS)}", allow_blank=True)
    dv2.prompt, dv2.promptTitle = "只在特殊情况选；没有就留空。也可以直接打字写别的。", "note"
    dv2.showErrorMessage, dv2.showInputMessage = False, True
    ws.add_data_validation(dv1)
    ws.add_data_validation(dv2)
    dv1.add(f"B2:B{last}")
    dv2.add(f"C2:C{last}")
    lg = wb.create_sheet("说明", 0)
    lines = [
        ("判读说明", True),
        (f"图集：{atlas}（编号 {numbers[0]}–{numbers[-1]}，共 {len(numbers)} 张）", False),
        ("在「判读表」里，只填黄色格子：点一下格子，右边出现下拉箭头，选一项即可。", False),
        ("", False),
        ("每张小图是一块海域在 12–5 月的一景卫星真彩色图（Sentinel-2，10 m 分辨率），黄框是地块，框外留了一圈周边。", False),
        ("只判断：黄框里面有没有海水养殖设施（筏架、吊笼、浮球、网箱等）。看不清时把 PDF 放大到 200–300%。", False),
        ("", False),
        ("visual（必填，三选一）", True),
        ("yes：框里能看到养殖设施，哪怕只占框内一部分（深色长方形块、规整方格、成排平行的细条纹或点列）", False),
        ("no：框里是均匀水面，没有规则结构", False),
        ("unclear：框里有云、云影、雾霾、耀斑，或者框太小看不清，无法判断", False),
        ("", False),
        ("规则", True),
        ("按第一眼的判断填，每张图独立判断，不要回头按「规律」改答案。", False),
        ("框外有筏、框里没有 → no；框里只有边缘一小条压到筏 → no，note 选「边缘有筏」。拿不准是不是筏 → unclear。", False),
        ("", False),
        ("note（可不填，只在特殊情况选；下拉里没有合适的词可以直接打字）", True),
        ("池塘 / 港池 / 近岸 / 框外有筏（紧挨黄框）/ 远处有筏 / 边缘有筏 / 云 / 太小 / 耀斑 / 网箱", False),
        ("", False),
        ("示例（只是格式示范，不是真实答案）：编号 A012 → visual 选 no，note 选 边缘有筏", False),
        ("", False),
        (f"填完后另存为：{save_as}", True),
    ]
    for r, (t, b) in enumerate(lines, 1):
        c = lg.cell(row=r, column=1, value=t)
        c.font = Font(name=F, bold=b, size=12 if r == 1 else 10)
        c.alignment = Alignment(wrap_text=True, vertical="top")
    lg.column_dimensions["A"].width = 120
    wb.active = 1
    wb.save(path)
    return Path(path)


def write_pages(sample: pd.DataFrame, geoms: dict, fetch, od: Path, dpi: int = 100,
                prefix: str = "ailun_rejudge") -> tuple[list[Path], dict]:
    """同 jinpu_visual.write_pages（每页 6×6），编号可以是文字（A001）。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outs, cache = [], {}
    for p0 in range(0, len(sample), JV.PER_PAGE):
        chunk = sample.iloc[p0:p0 + JV.PER_PAGE]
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
        fig.suptitle("Is there raft / longline aquaculture inside the yellow box?  (Sentinel-2 RGB, Dec–May scene)",
                     fontsize=10)
        fig.tight_layout()
        out = od / f"{prefix}_page_{p0 // JV.PER_PAGE + 1:02d}.jpg"
        fig.savefig(out, dpi=dpi, pil_kwargs={"quality": 80})
        plt.close(fig)
        outs.append(out)
        print(f"  第 {len(outs)} 页完成（到 #{chunk['no'].iloc[-1]}）", flush=True)
    return outs, cache


def run(project: str | None, od: Path = OUT, rounds=ROUNDS, blind=BLIND, geoms_path=GEOMS, fetch=None) -> pd.DataFrame:
    s, info = build_sample(rounds, blind)
    geoms = {str(f["properties"]["pid"]): f["geometry"] for f in geo.load_geojson(geoms_path)["features"]}
    miss = sorted(set(s["pid"]) - set(geoms))
    if miss:
        raise SystemExit(f"{len(miss)} 个 pid 在 {geoms_path} 里找不到几何，例如 {miss[:5]}")
    od.mkdir(parents=True, exist_ok=True)
    key = s[[c for c in ["no", "pid", "year", "date", "group", "claude_visual", "round", "round_no"] if c in s]].copy()
    key["date"] = pd.to_datetime(key["date"]).dt.strftime("%Y-%m-%d")
    key.to_csv(od / "ailun_rejudge_key.csv", index=False, encoding="utf-8-sig")
    sheet = write_sheet_xlsx(od / "ailun_rejudge_sheet.xlsx", list(s["no"]), "ailun_rejudge_atlas.pdf",
                             "ailun_rejudge_sheet_r1.xlsx")
    print(f"爱伦湾重判 {len(s)} 张（海带季 {info['season']} 张，已在 50 张盲判里 {info['done_in_blind50']} 张）", flush=True)
    fetch = fetch or V.make_fetcher(project)
    pages, cache = write_pages(s, geoms, fetch, od)
    JV.write_pdf(pages, od / "ailun_rejudge_atlas.pdf")
    nfail = sum(v is None for v in cache.values())
    rep = ["# 爱伦湾目视真值重判图集", "",
           f"- 海带季判读共 {info['season']} 张（Claude 原判：{info['season_by_label']}）",
           f"- 已在 50 张盲判里：{info['done_in_blind50']} 张；本次重判：{info['to_judge']} 张，{len(pages)} 页；取图失败 {nfail} 张",
           f"- 本次各组：{info['to_judge_by_group']}；Claude 原判：{info['to_judge_by_claude']}",
           f"- 判读表：{sheet.name}（给判读人）；答案 ailun_rejudge_key.csv（不给判读人）"]
    (od / "ailun_rejudge_report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description="爱伦湾目视真值由人重判：盲判图集 + 下拉判读表")
    ap.add_argument("--project", required=True)
    ap.add_argument("--outdir", default=str(OUT))
    a = ap.parse_args()
    run(a.project, Path(a.outdir))


if __name__ == "__main__":
    main()
