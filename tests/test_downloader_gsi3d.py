"""Tests for the GSI 3D Basic Map (3次元電子国土基本図) building reader.

Fixtures are synthetic sheets that mimic the published GML and Shapefile
layout (see GSI's 地図情報 3次元データ ファイル仕様書); no GSI data is
committed to the repository.
"""
import os
import zipfile

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Polygon, box

from voxcity.downloader.gsi3d import (
    GSI3D_HEIGHT_STATS,
    find_gsi3d_building_files,
    load_gdf_from_gsi3d,
    read_gsi3d_building_gml,
)

# Rectangle covering buildings A and B, not C.
VERTS = [(139.800, 38.730), (139.810, 38.730), (139.810, 38.740), (139.800, 38.740)]

# (rID, ftCode, type, (lon0, lat0, lon1, lat1), outElv, maxElv, upQrt, med, loQrt, grElv)
BUILDINGS = [
    ("A", "3101", "普通建物", (139.8010, 38.7310, 139.8012, 38.7312), -9999.0, 20.0, 19.0, 18.0, 17.0, 10.0),
    ("B", "3102", "堅ろう建物", (139.8050, 38.7350, 139.8053, 38.7353), 45.5, 40.0, 38.0, 36.0, 34.0, 12.0),
    ("C", "3101", "普通建物", (139.8200, 38.7500, 139.8202, 38.7502), -9999.0, 15.0, 14.0, 13.0, 12.0, 11.0),
    # D: inside the rectangle but has no point-cloud heights.
    ("D", "3111", "普通無壁舎", (139.8070, 38.7370, 139.8071, 38.7371), -9999.0, -9999.0, -9999.0, -9999.0, -9999.0, 11.5),
]

_ELV_TAGS = ["outElv", "maxElv", "upQrtElv", "medElv", "loQrtElv", "grElv"]


def _ring_poslist(lon0, lat0, lon1, lat1):
    # GSI GML writes lat lon order, ring closed.
    pts = [(lat0, lon0), (lat0, lon1), (lat1, lon1), (lat1, lon0), (lat0, lon0)]
    return " ".join(f"{la:.9f} {lo:.9f}" for la, lo in pts)


def _gml_text(buildings, hole_for=None):
    parts = [
        "<?xml version='1.0' encoding='utf-8'?>",
        '<dkgd3d:Dataset xmlns:dkgd3d="http://dkgd.gsi.go.jp/spec/2025/DKGD3D_GMLSchema" '
        'xmlns:gml="http://www.opengis.net/gml/3.2" '
        'xmlns:dkgd="http://dkgd.gsi.go.jp/spec/2012/DKGD_GMLSchema" gml:id="D">',
    ]
    for i, (rid, ft, typ, bb, *elv) in enumerate(buildings):
        interior = ""
        if rid == hole_for:
            lon0, lat0, lon1, lat1 = bb
            dx, dy = (lon1 - lon0) / 4, (lat1 - lat0) / 4
            interior = (
                "<gml:interior><gml:Ring><gml:curveMember><gml:Curve><gml:segments>"
                "<gml:LineStringSegment><gml:posList>"
                + _ring_poslist(lon0 + dx, lat0 + dy, lon1 - dx, lat1 - dy)
                + "</gml:posList></gml:LineStringSegment></gml:segments></gml:Curve>"
                "</gml:curveMember></gml:Ring></gml:interior>"
            )
        parts.append(
            f'<dkgd3d:BldA3d gml:id="b{i}"><dkgd:rID>{rid}</dkgd:rID>'
            f"<dkgd:ftCode>{ft}</dkgd:ftCode>"
            '<dkgd:area><gml:Surface srsName="fguuid:jgd2024.bl"><gml:patches><gml:PolygonPatch>'
            "<gml:exterior><gml:Ring><gml:curveMember><gml:Curve><gml:segments>"
            f"<gml:LineStringSegment><gml:posList>\n{_ring_poslist(*bb)}</gml:posList>"
            "</gml:LineStringSegment></gml:segments></gml:Curve></gml:curveMember></gml:Ring>"
            f"</gml:exterior>{interior}</gml:PolygonPatch></gml:patches></gml:Surface></dkgd:area>"
            f"<dkgd:type>{typ}</dkgd:type>"
            + "".join(f"<dkgd3d:{t}>{v}</dkgd3d:{t}>" for t, v in zip(_ELV_TAGS, elv))
            + "</dkgd3d:BldA3d>"
        )
    parts.append("</dkgd3d:Dataset>")
    return "\n".join(parts)


def _write_gml(path, buildings, **kw):
    with open(path, "w", encoding="utf-8") as f:
        f.write(_gml_text(buildings, **kw))
    return path


def _write_shp(path, buildings):
    rows = []
    for rid, ft, typ, bb, *elv in buildings:
        row = {"rID": rid, "ftCode": ft, "type": typ, "geometry": box(*bb)}
        row.update(dict(zip(_ELV_TAGS, elv)))
        rows.append(row)
    gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326").to_file(path, encoding="utf-8")
    return path


def _by_rid(gdf):
    return {r.gsi_rid: r for r in gdf.itertuples()}


# ---------------------------------------------------------------------------
# GML parsing
# ---------------------------------------------------------------------------

def test_gml_parse_swaps_lat_lon_and_reads_attributes(tmp_path):
    p = _write_gml(tmp_path / "DKG3D-GML-583906-BldA3d-20260317.xml", BUILDINGS[:1])
    gdf = read_gsi3d_building_gml(str(p))
    assert len(gdf) == 1
    minx, miny, maxx, maxy = gdf.geometry.iloc[0].bounds
    assert minx == pytest.approx(139.8010) and maxx == pytest.approx(139.8012)
    assert miny == pytest.approx(38.7310) and maxy == pytest.approx(38.7312)
    row = gdf.iloc[0]
    assert row["rID"] == "A" and row["type"] == "普通建物" and row["ftCode"] == "3101"
    assert row["maxElv"] == 20.0 and row["grElv"] == 10.0


def test_gml_parse_keeps_interior_rings(tmp_path):
    p = _write_gml(tmp_path / "DKG3D-GML-1-BldA3d-1.xml", BUILDINGS[:1], hole_for="A")
    geom = read_gsi3d_building_gml(str(p)).geometry.iloc[0]
    assert len(geom.interiors) == 1
    assert geom.area < Polygon(geom.exterior).area


# ---------------------------------------------------------------------------
# Heights, clipping, file discovery
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fmt", ["gml", "shp"])
def test_load_clips_to_rectangle_and_computes_height(tmp_path, fmt):
    if fmt == "gml":
        _write_gml(tmp_path / "DKG3D-GML-583906-BldA3d-20260317.xml", BUILDINGS)
    else:
        _write_shp(tmp_path / "DKG3D-SHP-583906-BldA3d-20260317.shp", BUILDINGS)
    gdf = load_gdf_from_gsi3d(str(tmp_path), VERTS)
    rows = _by_rid(gdf)
    assert set(rows) == {"A", "B", "D"}  # C is outside the rectangle
    assert rows["A"].height == pytest.approx(10.0)  # maxElv - grElv
    assert rows["B"].height == pytest.approx(28.0)
    assert np.isnan(rows["D"].height)  # -9999 -> unknown, left for complement
    assert (gdf["min_height"] == 0).all()
    assert gdf.crs.to_epsg() == 4326
    assert list(gdf["id"]) == list(range(len(gdf)))


@pytest.mark.parametrize("stat,expected_a,expected_b", [
    ("max", 10.0, 28.0),
    ("upper_quartile", 9.0, 26.0),
    ("median", 8.0, 24.0),
    ("lower_quartile", 7.0, 22.0),
])
def test_height_stat_selects_roof_elevation(tmp_path, stat, expected_a, expected_b):
    _write_gml(tmp_path / "DKG3D-GML-1-BldA3d-1.xml", BUILDINGS)
    rows = _by_rid(load_gdf_from_gsi3d(str(tmp_path), VERTS, height_stat=stat))
    assert rows["A"].height == pytest.approx(expected_a)
    assert rows["B"].height == pytest.approx(expected_b)


def test_absolute_max_falls_back_to_nan_when_unknown(tmp_path):
    _write_gml(tmp_path / "DKG3D-GML-1-BldA3d-1.xml", BUILDINGS)
    rows = _by_rid(load_gdf_from_gsi3d(str(tmp_path), VERTS, height_stat="absolute_max"))
    assert rows["B"].height == pytest.approx(33.5)
    assert np.isnan(rows["A"].height)


def test_invalid_height_stat_raises(tmp_path):
    _write_gml(tmp_path / "DKG3D-GML-1-BldA3d-1.xml", BUILDINGS)
    with pytest.raises(ValueError, match="height_stat"):
        load_gdf_from_gsi3d(str(tmp_path), VERTS, height_stat="mean")
    assert "max" in GSI3D_HEIGHT_STATS


def test_negative_height_becomes_nan(tmp_path):
    bad = [("N", "3101", "普通建物", (139.8010, 38.7310, 139.8012, 38.7312), -9999.0, 9.0, 9.0, 9.0, 9.0, 10.0)]
    _write_gml(tmp_path / "DKG3D-GML-1-BldA3d-1.xml", bad)
    gdf = load_gdf_from_gsi3d(str(tmp_path), VERTS)
    assert np.isnan(gdf["height"].iloc[0])


def test_same_sheet_in_gml_and_shp_is_read_once(tmp_path):
    _write_gml(tmp_path / "DKG3D-GML-583906-BldA3d-20260317.xml", BUILDINGS)
    _write_shp(tmp_path / "DKG3D-SHP-583906-BldA3d-20260317.shp", BUILDINGS)
    assert len(find_gsi3d_building_files(str(tmp_path))) == 1
    assert len(load_gdf_from_gsi3d(str(tmp_path), VERTS)) == 3


def test_multiple_sheets_and_nested_zips(tmp_path):
    """Delivered data are zips (possibly nested); road/rail files are ignored."""
    src = tmp_path / "src"
    src.mkdir()
    a = _write_gml(src / "DKG3D-GML-583906-BldA3d-20260317.xml", BUILDINGS[:1])
    b = _write_gml(src / "DKG3D-GML-583907-BldA3d-20260317.xml", BUILDINGS[1:2])
    road = src / "DKG3D-GML-583906-RdCL3d-20260317.xml"
    road.write_text("<x/>", encoding="utf-8")
    inner = src / "inner.zip"
    with zipfile.ZipFile(inner, "w") as z:
        z.write(b, "GML/583907/" + b.name)
    data = tmp_path / "data"
    data.mkdir()
    with zipfile.ZipFile(data / "FG-GML-583906-ALL.zip", "w") as z:
        z.write(a, "GML/583906/" + a.name)
        z.write(road, road.name)
        z.write(inner, inner.name)
    gdf = load_gdf_from_gsi3d(str(data), VERTS)
    assert set(gdf["gsi_rid"]) == {"A", "B"}


def test_single_file_path_is_accepted(tmp_path):
    p = _write_gml(tmp_path / "DKG3D-GML-1-BldA3d-1.xml", BUILDINGS)
    assert set(load_gdf_from_gsi3d(str(p), VERTS)["gsi_rid"]) == {"A", "B", "D"}


def test_missing_path_and_no_files_raise(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_gdf_from_gsi3d(str(tmp_path / "nope"), VERTS)
    with pytest.raises(FileNotFoundError, match="BldA3d"):
        load_gdf_from_gsi3d(str(tmp_path), VERTS)


def test_no_buildings_in_rectangle_returns_empty_frame(tmp_path):
    _write_gml(tmp_path / "DKG3D-GML-1-BldA3d-1.xml", BUILDINGS[2:3])
    gdf = load_gdf_from_gsi3d(str(tmp_path), VERTS)
    assert len(gdf) == 0
    assert {"geometry", "height", "min_height", "id"} <= set(gdf.columns)


# ---------------------------------------------------------------------------
# Generator wiring
# ---------------------------------------------------------------------------

def test_generator_base_source_builds_height_grid(tmp_path):
    from voxcity.generator.grids import get_building_height_grid

    data = tmp_path / "gsi3d"
    data.mkdir()
    _write_gml(data / "DKG3D-GML-1-BldA3d-1.xml", BUILDINGS)
    height, _, _, gdf = get_building_height_grid(
        VERTS, 5, "GSI 3D Basic Map", str(tmp_path / "out"),
        gsi3d_path=str(data), gridvis=False, quiet=True,
    )
    assert np.nanmax(height) == pytest.approx(28.0)
    assert set(gdf["gsi_rid"]) >= {"A", "B"}


def test_generator_base_source_requires_path(tmp_path):
    from voxcity.generator.grids import get_building_height_grid

    with pytest.raises(ValueError, match="gsi3d_path"):
        get_building_height_grid(VERTS, 5, "GSI 3D Basic Map", str(tmp_path), gridvis=False, quiet=True)


def test_generator_complementary_source_fills_heights(tmp_path):
    from voxcity.generator.grids import get_building_height_grid

    data = tmp_path / "gsi3d"
    data.mkdir()
    _write_gml(data / "DKG3D-GML-1-BldA3d-1.xml", BUILDINGS)
    # Base footprint over building B with no height.
    base = gpd.GeoDataFrame(
        {"height": [np.nan], "min_height": [0.0], "id": [0]},
        geometry=[box(*BUILDINGS[1][3])], crs="EPSG:4326",
    )
    height, _, _, _ = get_building_height_grid(
        VERTS, 5, "GeoDataFrame", str(tmp_path / "out"), building_gdf=base,
        building_complementary_source="GSI 3D Basic Map", gsi3d_path=str(data),
        gridvis=False, quiet=True,
    )
    assert np.nanmax(height) == pytest.approx(28.0)


def test_source_registered_for_japan():
    from voxcity.generator.api import _BUILDING_SOURCE_COVERAGE, _SOURCE_URLS

    assert _SOURCE_URLS["GSI 3D Basic Map"].startswith("https://www.gsi.go.jp/")
    assert _BUILDING_SOURCE_COVERAGE["GSI 3D Basic Map"]({"is_japan": True})
    assert not _BUILDING_SOURCE_COVERAGE["GSI 3D Basic Map"]({"is_japan": False})
