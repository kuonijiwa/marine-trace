"""大连：对照组生成（避让登记地块、编号对照、新增地块）+ 正式筛查（旧编号换新编号、对照组单独统计）。"""
import numpy as np
import pandas as pd

from rs_verify import geo
from rs_verify import jinpu_control as J
from rs_verify import jinpu_screen as S


def _sq(pid, x, y, size_deg=0.003, vis=True, qc="ok", culture="筏吊式", street="杏树街道"):
    ring = [[x, y], [x + size_deg, y], [x + size_deg, y + size_deg], [x, y + size_deg], [x, y]]
    g = {"type": "Polygon", "coordinates": [ring]}
    return {"type": "Feature", "geometry": g, "properties": {
        "pid": pid, "raft_visible": vis, "qc": qc, "area_calc_ha": geo.geometry_area_m2(g) / 1e4,
        "culture": culture, "street": street}}


def _world(tmp_path):
    """旧名单 6 块；新解析在第 3 块前插进 1 块新地（编号整体后移），另有 1 块底播（不可见，也要避让）。"""
    xs = [122.00, 122.01, 122.02, 122.03, 122.04, 122.05]
    old = [_sq(f"DL{i + 1:05d}", x, 39.0) for i, x in enumerate(xs)]
    new = [_sq("DL00001", xs[0], 39.0), _sq("DL00002", xs[1], 39.0), _sq("DL00003", 122.06, 39.0)]
    new += [_sq(f"DL{i + 2:05d}", x, 39.0) for i, x in enumerate(xs) if i >= 2]
    new.append(_sq("DL00008", 122.00, 39.01, size_deg=0.02, vis=False, culture="滩涂底播"))
    v2p, oldp = tmp_path / "v2.geojson", tmp_path / "old.geojson"
    geo.save_geojson(geo.feature_collection(new), v2p)
    geo.save_geojson(geo.feature_collection(old), oldp)
    return v2p, oldp, new


def test_pid_map_finds_renumbered_and_new(tmp_path):
    v2p, oldp, _ = _world(tmp_path)
    mapping, new_only, lost = J.pid_map(geo.load_geojson(oldp), geo.load_geojson(v2p))
    assert lost == [] and len(mapping) == 6
    assert mapping["DL00001"] == "DL00001" and mapping["DL00003"] == "DL00004" and mapping["DL00006"] == "DL00007"
    assert [f["properties"]["pid"] for f in new_only] == ["DL00003"]


def test_controls_keep_clear_of_registry(tmp_path):
    v2p, oldp, new = _world(tmp_path)
    res = J.run(v2p, oldp, None, tmp_path / "ctl", n_control=50, water_check=False)
    ex = geo.load_geojson(tmp_path / "ctl" / "jinpu_extra.geojson")
    ctl = [f for f in ex["features"] if f["properties"]["kind"] == "control"]
    sup = [f for f in ex["features"] if f["properties"]["kind"] == "parcel"]
    assert res["n_control"] == len(ctl) > 0
    assert [f["properties"]["pid"] for f in sup] == ["NDL00003"] and sup[0]["properties"]["area_m2"] > 0
    dlon, dlat = geo._deg_per_m(39.0)
    reg_b = [geo.geometry_bounds(f["geometry"]) for f in new]
    for f in ctl:
        p = f["properties"]
        assert p["pid"].startswith("CT") and 2000 <= p["shift_m"] <= 5000 and p["area_m2"] > 0
        w, s, e, n = geo.geometry_bounds(f["geometry"])
        for rw, rs, re_, rn in reg_b:  # 外包框之间至少隔 ~1 km（栅格 50 m，留一格余量）
            gap_x = max(rw - e, w - re_) / dlon
            gap_y = max(rs - n, s - rn) / dlat
            assert max(gap_x, gap_y) >= 950
    bs = [geo.geometry_bounds(f["geometry"]) for f in ctl]
    for i in range(len(bs)):
        for j in range(i + 1, len(bs)):
            a, b = bs[i], bs[j]
            assert a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1]
    m = pd.read_csv(tmp_path / "ctl" / "jinpu_pid_map.csv", dtype=str)
    assert len(m) == 6 and (tmp_path / "ctl" / "control_report.md").exists()


def _radar(pids, year, level, rng):
    dates = pd.date_range(f"{year}-01-05", f"{year}-12-25", freq="12D")
    rows = []
    for pid in pids:
        for d in dates:
            bg = -21.0
            m = level(pid) + rng.normal(0, 0.2)
            rows.append(dict(pid=pid, date=d.strftime("%Y-%m-%d"), lin_ratio=1 + m / (10 ** (bg / 10) * 1000),
                             bright_frac=0.0, bg_db=bg, n_pix=300, orbit_pass="ASCENDING", rel_orbit=98,
                             platform="A", water_frac=1.0, area_m2=30000))
    return pd.DataFrame(rows)


def _optical(pids, year, level, rng):
    dates = [d for d in pd.date_range(f"{year}-01-03", f"{year}-12-30", freq="7D") if d.month in (12, 1, 2, 3, 4, 5)]
    rows = [dict(pid=pid, date=d.strftime("%Y-%m-%d"), tex=level(pid) + rng.normal(0, 0.001), clear=1.0,
                 b2=rng.uniform(0.03, 0.08), n_pix=300, area_m2=30000, tile="51SVD")
            for pid in pids for d in dates]
    return pd.DataFrame(rows)


def _screened(tmp_path):
    """对照组 + 补导 + 筛查跑一遍，返回 (筛查结果, 各路径)。"""
    v2p, oldp, _ = _world(tmp_path)
    J.run(v2p, oldp, None, tmp_path / "ctl", n_control=5, water_check=False)
    ex = geo.load_geojson(tmp_path / "ctl" / "jinpu_extra.geojson")
    extra_ids = [f["properties"]["pid"] for f in ex["features"]]
    act_dir, s2_dir = tmp_path / "act", tmp_path / "s2"
    act_dir.mkdir()
    s2_dir.mkdir()
    rng = np.random.default_rng(0)
    old_ids = [f"DL{i:05d}" for i in range(1, 7)]
    # 旧编号 DL00006（= 新 DL00007）是空地：两个证人都低；对照组也全是空海面
    sar = lambda p: 0.3 if p in ("DL00006",) or p.startswith("CT") else 3.0  # noqa: E731
    opt = lambda p: 0.010 if p in ("DL00006",) or p.startswith("CT") else 0.035  # noqa: E731
    for y in range(2019, 2026):
        _radar(old_ids, y, sar, rng).to_csv(act_dir / f"jinpu_activity_{y}.csv", index=False)
        _optical(old_ids, y, opt, rng).to_csv(s2_dir / f"jinpu_s2_{y}.csv", index=False)
        _radar(extra_ids, y, sar, rng).to_csv(act_dir / f"jinpuext_activity_{y}.csv", index=False)
        _optical(extra_ids, y, opt, rng).to_csv(s2_dir / f"jinpuext_s2_{y}.csv", index=False)
    f = S.run(tmp_path / "out", metrics=tmp_path / "none.json", v2_path=v2p,
              extra_path=tmp_path / "ctl" / "jinpu_extra.geojson", map_path=tmp_path / "ctl" / "jinpu_pid_map.csv",
              act_dir=str(act_dir), s2_dir=str(s2_dir))
    paths = dict(v2_path=v2p, extra_path=tmp_path / "ctl" / "jinpu_extra.geojson",
                 map_path=tmp_path / "ctl" / "jinpu_pid_map.csv", s2_dir=str(s2_dir))
    return f, paths


def test_screen_maps_ids_and_reports_controls(tmp_path):
    f, _ = _screened(tmp_path)
    par = f[f["kind"] == "parcel"]
    assert set(par["pid"]) == {f"DL{i:05d}" for i in range(1, 8)}  # 7 块可见地块（含新增 DL00003），底播不算
    assert (par.loc[par["pid"] == "DL00003", "decision"].iloc[1:] == "present").all()  # 新增地块来自补导
    idle = par[par["pid"] == "DL00007"].set_index("year")
    assert idle.loc[2019, "decision"] == "review"  # 2019 季没有光学
    assert (idle.loc[2020:, "decision"] == "absent").all()
    assert idle.loc[2020, "level"] == "整改通知" and idle.loc[2021, "level"] == "吊销核查"
    ctl = f[f["kind"] == "control"]
    assert len(ctl) == 5 * 7 and (ctl.loc[ctl["year"] >= 2020, "decision"] == "absent").all()
    assert (ctl["level"] == "").all()
    md = (tmp_path / "out" / "jinpu_screen.md").read_text(encoding="utf-8")
    assert "开阔海对照组" in md and "按面积分档" in md and "DL00007" in md


def test_visual_atlas_is_blind_and_complete(tmp_path):
    from rs_verify import jinpu_visual as JV

    _, paths = _screened(tmp_path)
    calls = []

    def fake_fetch(geom, date):
        calls.append(date)
        return np.full((64, 64, 3), 0.5)

    od = tmp_path / "vis"
    s = JV.run(None, od, tmp_path / "out" / "jinpu_composite.csv", fetch=fake_fetch, **paths)
    cnt = s.groupby("group").size().to_dict()
    assert cnt["control"] == 5 * 2 and cnt["listed"] == 6  # 空地 DL00007：2020 整改通知 + 2021–2025 吊销核查
    assert cnt["parcel_present"] == 36  # 6 块在养地块 × 2020–2025 季，全部抽到（不足 40）
    assert sorted(s["no"]) == list(range(1, len(s) + 1)) and len(calls) == len(s)
    sheet = pd.read_csv(od / "jinpu_visual_sheet.csv")
    assert list(sheet.columns) == ["no", "visual", "note"]  # 判读表里没有分组和结论
    key = pd.read_csv(od / "jinpu_visual_key.csv")
    assert {"pid", "group", "decision"} <= set(key.columns) and len(key) == len(s)
    assert (od / "jinpu_visual_atlas.pdf").stat().st_size > 0
    assert (od / "jinpu_visual_preview.jpg").stat().st_size <= 150_000
    assert len(list(od.glob("jinpu_visual_page_*.jpg"))) == -(-len(s) // 36)


def test_visual_batch2_random_plus_repeats(tmp_path):
    from rs_verify import jinpu_visual as JV

    _, paths = _screened(tmp_path)
    fake = lambda geom, date: np.full((32, 32, 3), 0.5)  # noqa: E731
    JV.run(None, tmp_path / "vis", tmp_path / "out" / "jinpu_composite.csv", fetch=fake, **paths)
    # 测试小世界里第一批已把全部登记地块年用完；只留对照 + 前 6 个登记地块年，给第二批留出随机池
    k1 = pd.read_csv(tmp_path / "vis" / "jinpu_visual_key.csv", encoding="utf-8-sig")
    k1 = pd.concat([k1[k1.group == "control"], k1[k1.group != "control"].head(6)])
    k1.to_csv(tmp_path / "key1.csv", index=False, encoding="utf-8-sig")
    s1 = k1
    od = tmp_path / "vis2"
    s2 = JV.run2(None, od, tmp_path / "out" / "jinpu_composite.csv", batch1_key=tmp_path / "key1.csv",
                 n=5, n_repeat=3, fetch=fake, **paths)
    rnd, rp = s2[s2.group == "random"], s2[s2.group == "repeat"]
    assert len(rp) == 3 and len(rnd) <= 5 and s2["no"].min() == 301
    assert set(rnd["kind"]) == {"parcel"} and rnd["year"].between(2020, 2025).all()
    seen = set(zip(s1["pid"].astype(str), s1["year"]))
    assert not any((p, y) in seen for p, y in zip(rnd["pid"], rnd["year"]))  # 不和第一批重复
    b1 = s1.set_index("no")
    for r in rp.itertuples():  # 重判用的是第一批的同一张图
        assert b1.loc[int(r.repeat_of), "pid"] == r.pid and str(b1.loc[int(r.repeat_of), "date"])[:10] == str(r.date)[:10]
    sheet = pd.read_csv(od / "jinpu_visual2_sheet.csv")
    assert list(sheet.columns) == ["no", "visual", "note"]
    assert (od / "jinpu_visual2_atlas.pdf").exists() and "repeat_of" in pd.read_csv(od / "jinpu_visual2_key.csv").columns
