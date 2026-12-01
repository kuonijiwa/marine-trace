"""大连金普新区：开阔海对照组 + 新解析补出的地块（一次补导用）。

为什么要对照组：爱伦湾的门限（雷达 T/L、光学 T/L）是在爱伦湾"养殖地块 vs 开阔海"上标定的。
搬到大连前要先看大连自己的空海面在两个证人上是什么水平：如果大连空海面也常被判"看到筏"，
说明门限不能直接迁移；如果空海面大多落在"没看到"一侧，说明大连登记地块的高"在养"比例是真的。

对照组怎么生成（与爱伦湾开阔海组同一思路）：
  1. 把每块可筛查的登记地块原样平移 2–5 km（方向随机，每块最多出 2 个候选），形状和面积分布与登记地块一致；
  2. 平移后的多边形外包框必须落在"登记地块外包框外扩 2 km"之内（与雷达海面背景同一范围）；
  3. 外包框外扩 1 km 内不能碰到任何登记地块（新解析的全部 1464 块，不论养殖方式）
     和 Fu 等（2021）参考养殖区（有就用）；同时记录外扩 2 km 是否也干净（clear2km）；
  4. 对照之间互不重叠（外包框留 200 m 间隔）；
  5. 用 GEE 算水体比例（ESA WorldCover 水体，向海收缩 100 m，与雷达导出同一掩膜），≥ 0.95 才保留；
  6. 从合格的里随机抽 --n-control 块（默认 300，固定随机种子；同一块登记地块平移出的对照最多入选 1 个）。
已知局限：Fu 2021 是 2016–2019 年的；之后新建的筏架、扫描件公示里的地块（约 500 宗）避不开。
这类污染只会让对照组看起来"更像有筏"，方向是保守的。

新增地块：registry_v2（字母分块修复后重解析）比本次导出名单多出的地块，按坐标比对找出，
编号前加 N（NDL00240 = 新编号 DL00240），与对照组合在一个 GeoJSON 里一次补导。
同时写出旧编号 → 新编号对照表（本次导出 CSV 用的是旧编号）。

输出（data/registry/dalian_jinpu/control/）：
  jinpu_extra.geojson          对照组 + 新增地块（补导用，属性 pid, kind, area_m2, …）
  jinpu_ctl_candidates.geojson 全部候选（含 water_frac），排查用
  jinpu_pid_map.csv            old_pid → new_pid
  control_report.md            各步数量、对照组面积分布

用法：
  python -m rs_verify.jinpu_control --project <GEE 项目>        # 正式（含 GEE 水体检查）
  python -m rs_verify.jinpu_control --no-water-check            # 只做本地部分（试跑）
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np

from . import config as C
from . import geo

BASE = Path("data/registry/dalian_jinpu")
V2 = BASE / "registry_v2" / "registry_parcels.geojson"
OLD_SCREEN = BASE / "registry" / "jinpu_screen.geojson"
REF = Path(C.DATA_DIR) / "reference" / "jinpu_fu2021_reference.geojson"
OUTD = BASE / "control"
SEED = 20261201
MIN_WATER = 0.95


def gkey(geom: dict) -> str:
    """几何的坐标指纹（6 位小数），用来跨两次解析认出同一块地。"""
    def r(x):
        return [r(v) for v in x] if isinstance(x, list) else round(float(x), 6)
    return json.dumps(r(geom["coordinates"]))


def is_screen(p: dict) -> bool:
    return str(p.get("raft_visible")).lower() in ("true", "1") and p.get("qc") == "ok"


def pid_map(old_gj: dict, v2_gj: dict) -> tuple[dict[str, str], list[dict], list[str]]:
    """旧导出名单 → 新解析：返回 (old_pid → new_pid, 新解析里多出来的可筛查要素, 旧名单里对不上的 pid)。"""
    new_by_key = {gkey(f["geometry"]): f for f in v2_gj["features"]}
    mapping, lost = {}, []
    for f in old_gj["features"]:
        g = new_by_key.get(gkey(f["geometry"]))
        if g is None:
            lost.append(str(f["properties"]["pid"]))
        else:
            mapping[str(f["properties"]["pid"])] = str(g["properties"]["pid"])
    used = set(mapping.values())
    new_only = [f for f in v2_gj["features"] if is_screen(f["properties"]) and str(f["properties"]["pid"]) not in used]
    return mapping, new_only, lost


def padded_bounds(fc: dict, pad_m: float) -> tuple[float, float, float, float]:
    bs = [geo.geometry_bounds(f["geometry"]) for f in fc["features"]]
    w, s = min(b[0] for b in bs), min(b[1] for b in bs)
    e, n = max(b[2] for b in bs), max(b[3] for b in bs)
    dlon, dlat = geo._deg_per_m((s + n) / 2)
    return w - pad_m * dlon, s - pad_m * dlat, e + pad_m * dlon, n + pad_m * dlat


def _dilate(m: np.ndarray, n: int) -> np.ndarray:
    """二值膨胀 n 格（交替 4 邻域 / 8 邻域，近似圆形）。"""
    m = m.copy()
    for i in range(n):
        s = m.copy()
        s[1:, :] |= m[:-1, :]
        s[:-1, :] |= m[1:, :]
        s[:, 1:] |= m[:, :-1]
        s[:, :-1] |= m[:, 1:]
        if i % 2:
            s[1:, 1:] |= m[:-1, :-1]
            s[:-1, :-1] |= m[1:, 1:]
            s[1:, :-1] |= m[:-1, 1:]
            s[:-1, 1:] |= m[1:, :-1]
        m = s
    return m


class Avoid:
    """要避开的区域（登记地块 + 参考养殖区），按若干缓冲距离预先膨胀好。"""

    def __init__(self, fcs: list[dict], bbox, res_m: float = 50.0, buffers=(1000.0, 2000.0)):
        feats = [f for fc in fcs for f in fc["features"] if f.get("geometry")]
        self.rm = geo.RasterMask(geo.feature_collection(feats), bbox, res_m)
        self.masks = {b: _dilate(self.rm.mask, int(round(b / res_m))) for b in buffers}

    def clear(self, geom: dict, buffer_m: float) -> bool:
        """多边形外包框覆盖的格子在"膨胀 buffer_m 后的避让区"里一个都没有 = 干净。"""
        m = self.masks[buffer_m]
        w, s, e, n = geo.geometry_bounds(geom)
        i0, i1 = max(self.rm._col(w), 0), min(self.rm._col(e) + 1, self.rm.nx)
        j0, j1 = max(self.rm._row(s), 0), min(self.rm._row(n) + 1, self.rm.ny)
        if i0 >= i1 or j0 >= j1:
            return True
        return not m[j0:j1, i0:i1].any()


def _inside(b, box) -> bool:
    return box[0] <= b[0] and b[2] <= box[2] and box[1] <= b[1] and b[3] <= box[3]


def _pad(b, pad_m):
    dlon, dlat = geo._deg_per_m((b[1] + b[3]) / 2)
    return b[0] - pad_m * dlon, b[1] - pad_m * dlat, b[2] + pad_m * dlon, b[3] + pad_m * dlat


def _hit(b, others) -> bool:
    return any(not (b[2] < o[0] or o[2] < b[0] or b[3] < o[1] or o[3] < b[1]) for o in others)


def make_candidates(src: list[dict], avoid: Avoid, allowed, seed: int = SEED, dmin: float = 2000.0,
                    dmax: float = 5000.0, tries: int = 30, buffer_m: float = 1000.0, gap_m: float = 200.0,
                    per_src: int = 2) -> list[dict]:
    """每块登记地块最多出 per_src 个候选对照（近岸很多会落到陆地上，被水体检查淘汰，所以多备一些）。"""
    rng = random.Random(seed)
    out, taken = [], []
    for f in src:
        got = 0
        for _ in range(tries):
            if got >= per_src:
                break
            d, brg = rng.uniform(dmin, dmax), rng.uniform(0.0, 360.0)
            g = geo.shift_geometry(f["geometry"], d, brg)
            b = geo.geometry_bounds(g)
            if not _inside(b, allowed) or not avoid.clear(g, buffer_m) or _hit(_pad(b, gap_m), taken):
                continue
            taken.append(b)
            out.append({"type": "Feature", "geometry": g, "properties": {
                "src_pid": str(f["properties"]["pid"]), "shift_m": round(d, 1), "bearing": round(brg, 1),
                "clear2km": bool(avoid.clear(g, 2000.0)) if 2000.0 in avoid.masks else None,
                "area_m2": round(geo.geometry_area_m2(g), 1), "culture_src": f["properties"].get("culture")}})
            got += 1
    for i, f in enumerate(out):
        f["properties"]["pid"] = f"CT{i + 1:04d}"
        f["properties"]["kind"] = "control"
    return out


def water_fraction(feats: list[dict], project: str | None, batch: int = 200) -> dict[str, float]:
    """GEE：每个候选多边形里水体像元比例（与雷达导出同一水体掩膜）。"""
    import ee

    from . import gee_common as G

    G.init(project)
    w = G.water_mask().unmask(0)
    res: dict[str, float] = {}
    for i in range(0, len(feats), batch):
        fc = ee.FeatureCollection([ee.Feature(ee.Geometry(f["geometry"]), {"pid": f["properties"]["pid"]})
                                   for f in feats[i:i + batch]])
        out = w.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=10)
        info = out.select(["pid", "mean"], None, False).getInfo()
        for g in info["features"]:
            v = g["properties"].get("mean")
            res[g["properties"]["pid"]] = float(v) if v is not None else 0.0
    return res


def size_table(areas_ha: list[float]) -> str:
    bins = [0, 1, 3, 10, float("inf")]
    labels = ["<1 ha", "1–3 ha", "3–10 ha", "≥10 ha"]
    c = np.histogram(areas_ha, bins=bins)[0] if areas_ha else [0] * 4
    return "；".join(f"{lab} {n}" for lab, n in zip(labels, c))


def run(v2_path: Path = V2, old_path: Path = OLD_SCREEN, ref_path: Path | None = REF, outd: Path = OUTD,
        n_control: int = 300, seed: int = SEED, project: str | None = None, water_check: bool = True) -> dict:
    v2 = geo.load_geojson(v2_path)
    old = geo.load_geojson(old_path)
    mapping, new_only, lost = pid_map(old, v2)
    screen_v2 = [f for f in v2["features"] if is_screen(f["properties"])]
    rep = ["# 大连对照组与补导地块", "",
           f"- 新解析（{v2_path}）可筛查 {len(screen_v2)} 块；本次导出名单 {len(old['features'])} 块",
           f"- 旧 → 新编号对上 {len(mapping)} 块（编号变了 {sum(k != v for k, v in mapping.items())} 块）；"
           f"旧名单对不上 {len(lost)} 块{('：' + '、'.join(lost)) if lost else ''}",
           f"- 新增需补导 {len(new_only)} 块：" + "、".join(
               f"{f['properties']['pid']}（{float(f['properties']['area_calc_ha']):.2f} ha，"
               f"{f['properties'].get('culture')}）" for f in new_only)]

    avoid_fcs = [v2]
    if ref_path is not None and Path(ref_path).exists():
        avoid_fcs.append(geo.load_geojson(ref_path))
        rep.append(f"- 避让：新解析全部 {len(v2['features'])} 块登记地块 + Fu 2021 参考养殖区"
                   f"（{len(avoid_fcs[-1]['features'])} 个多边形）")
    else:
        rep.append(f"- 避让：新解析全部 {len(v2['features'])} 块登记地块（**没有 Fu 2021 参考养殖区文件 {ref_path}**）")
    allowed = padded_bounds(geo.feature_collection(screen_v2), 2000.0)
    avoid = Avoid(avoid_fcs, padded_bounds(geo.feature_collection(screen_v2), 8000.0))
    src = sorted(screen_v2, key=lambda f: str(f["properties"]["pid"]))
    cands = make_candidates(src, avoid, allowed, seed=seed)
    rep.append(f"- 候选对照（平移 2–5 km、外扩 1 km 无登记/参考养殖区、互不重叠）：{len(cands)} 块")

    if water_check:
        wf = water_fraction(cands, project)
        for f in cands:
            f["properties"]["water_frac"] = wf.get(f["properties"]["pid"])
        ok = [f for f in cands if (f["properties"]["water_frac"] or 0.0) >= MIN_WATER]
        rep.append(f"- 水体比例 ≥ {MIN_WATER}（GEE）：{len(ok)} 块")
    else:
        ok = list(cands)
        rep.append("- **未做 GEE 水体检查（--no-water-check，仅试跑）**")
    rng = random.Random(seed + 1)
    pool = rng.sample(ok, len(ok))
    seen, chosen = set(), []
    for f in pool:  # 先每块源地块各取 1 个，保证空间上分散
        if f["properties"]["src_pid"] not in seen and len(chosen) < n_control:
            seen.add(f["properties"]["src_pid"])
            chosen.append(f)
    chosen = sorted(chosen, key=lambda f: f["properties"]["pid"])
    rep.append(f"- 抽取对照：{len(chosen)} 块；其中外扩 2 km 也干净的 {sum(bool(f['properties']['clear2km']) for f in chosen)} 块")
    rep.append(f"- 对照组面积分布：{size_table([f['properties']['area_m2'] / 1e4 for f in chosen])}")
    rep.append(f"- 登记地块面积分布：{size_table([float(f['properties']['area_calc_ha']) for f in screen_v2])}")

    sup = []
    for f in new_only:
        p = f["properties"]
        sup.append({"type": "Feature", "geometry": f["geometry"], "properties": {
            "pid": "N" + str(p["pid"]), "kind": "parcel", "area_m2": round(float(p["area_calc_ha"]) * 1e4, 1)}})
    outd.mkdir(parents=True, exist_ok=True)
    geo.save_geojson(geo.feature_collection(chosen + sup), outd / "jinpu_extra.geojson")
    geo.save_geojson(geo.feature_collection(cands), outd / "jinpu_ctl_candidates.geojson")
    with open(outd / "jinpu_pid_map.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["old_pid", "new_pid"])
        for k, v in sorted(mapping.items()):
            wr.writerow([k, v])
    rep.append(f"- 补导文件 {outd / 'jinpu_extra.geojson'}：{len(chosen)} 块对照 + {len(sup)} 块新增地块")
    (outd / "control_report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))
    return {"n_control": len(chosen), "n_sup": len(sup), "n_candidates": len(cands), "mapping": mapping}


def main() -> None:
    ap = argparse.ArgumentParser(description="大连开阔海对照组 + 新增地块（补导用）")
    ap.add_argument("--project", default=None)
    ap.add_argument("--v2", default=str(V2))
    ap.add_argument("--old", default=str(OLD_SCREEN))
    ap.add_argument("--reference", default=str(REF))
    ap.add_argument("--out", default=str(OUTD))
    ap.add_argument("--n-control", type=int, default=300)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--no-water-check", action="store_true", help="不连 GEE（只试跑本地部分）")
    a = ap.parse_args()
    run(Path(a.v2), Path(a.old), Path(a.reference), Path(a.out), a.n_control, a.seed, a.project,
        not a.no_water_check)


if __name__ == "__main__":
    main()
