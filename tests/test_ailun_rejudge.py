"""爱伦湾重判图集：口径与 fusion.evaluate 一致（海带季、两轮合并），去掉 50 张盲判，判读表不含答案。"""
import numpy as np
import pandas as pd

from rs_verify import ailun_rejudge as A
from rs_verify import geo


def _square(x, y, s=0.004):
    return {"type": "Polygon", "coordinates": [[[x, y], [x + s, y], [x + s, y + s], [x, y + s], [x, y]]]}


def test_rejudge_set_excludes_blind50_and_is_blind(tmp_path):
    s, info = A.build_sample()
    assert info["season"] == 253 and info["done_in_blind50"] == 50 and len(s) == 203
    assert info["season_by_label"].get("yes") == 114 and info["season_by_label"].get("no") == 112  # 论文表 1 的口径
    blind = pd.read_csv(A.BLIND)
    assert not set(zip(s.pid, s.year)) & set(zip(blind.pid.astype(str), blind.year))
    assert s["no"].tolist() == [f"A{i:03d}" for i in range(1, 204)] and s["date"].dt.month.isin([12, 1, 2, 3, 4, 5]).all()
    feats = [{"type": "Feature", "properties": {"pid": p}, "geometry": _square(122.4 + i * 0.001, 37.0)}
             for i, p in enumerate(sorted(set(s.pid)))]
    gp = tmp_path / "g.geojson"
    geo.save_geojson(geo.feature_collection(feats), gp)
    out = A.run(None, tmp_path / "out", geoms_path=gp, fetch=lambda g, d: np.full((16, 16, 3), 0.5))
    assert len(out) == 203
    key = pd.read_csv(tmp_path / "out" / "ailun_rejudge_key.csv")
    assert {"no", "pid", "year", "date", "claude_visual"} <= set(key.columns)
    sheet = tmp_path / "out" / "ailun_rejudge_sheet.xlsx"
    if sheet.exists():
        from openpyxl import load_workbook
        wb = load_workbook(sheet)
        ws = wb["判读表"]
        assert wb.sheetnames == ["说明", "判读表", "选项"] and ws.max_row == 204 and ws["A2"].value == "A001"
        assert [c.value for c in ws[1]][:3] == ["编号 no", "visual（框内有无养殖设施）", "note（特殊情况，可不填）"]
        assert all(ws.cell(r, 2).value is None for r in range(2, 205))  # 判读表里没有答案
        assert len(ws.data_validations.dataValidation) == 2
    else:
        assert (tmp_path / "out" / "ailun_rejudge_sheet.csv").exists()
    assert (tmp_path / "out" / "ailun_rejudge_atlas.pdf").stat().st_size > 0
