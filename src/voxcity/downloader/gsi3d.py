"""
Reader for GSI's 3D Basic Map (3次元電子国土基本図) building data.

The Geospatial Information Authority of Japan (GSI / 国土地理院) distributes
building footprints with roof and ground elevations as part of
数値地図（国土基本情報）. The data are sold per 2次メッシュ sheet through the
Japan Map Center and need a 測量法 Article 29/30 application, so VoxCity
cannot download them: this module reads sheets the user already has.

Each building (``BldA3d``) is a 2D polygon with elevation attributes in meters
above Tokyo Bay mean sea level, derived from point clouds (DSM) and a DEM:

* ``outElv``   - 極大標高: absolute maximum (may include trees / power lines)
* ``maxElv``   - 最大標高: maximum after dropping the top 5% of points
* ``upQrtElv`` - 75% elevation, ``medElv`` - median, ``loQrtElv`` - 25%
* ``grElv``    - 接地面標高: lowest ground elevation under the footprint

``-9999`` marks an unknown value. Building height is ``<roof stat> - grElv``.

Files are found by name (``DKG3D-{GML|SHP}-<mesh>-BldA3d-<date>``) in a file,
folder, or zip (nested zips included). GML coordinates are JGD2024 latitude /
longitude; they are used as EPSG:4326 (the datums differ by centimeters).

Example:
    >>> verts = [(139.80, 38.73), (139.81, 38.73), (139.81, 38.74), (139.80, 38.74)]
    >>> gdf = load_gdf_from_gsi3d("gsi3d_sheets/", verts, height_stat="max")
"""

import os
import re
import shutil
import tempfile
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import MultiPolygon, Polygon, box

from ..utils.logging import get_logger

__all__ = [
    "GSI3D_HEIGHT_STATS",
    "find_gsi3d_building_files",
    "read_gsi3d_building_gml",
    "load_gdf_from_gsi3d",
]

_logger = get_logger(__name__)

GSI3D_NODATA = -9999.0

# height_stat option -> roof elevation attribute.
GSI3D_HEIGHT_STATS = {
    "max": "maxElv",
    "upper_quartile": "upQrtElv",
    "median": "medElv",
    "lower_quartile": "loQrtElv",
    "absolute_max": "outElv",
}

_ELV_FIELDS = ["outElv", "maxElv", "upQrtElv", "medElv", "loQrtElv", "grElv"]
_TEXT_FIELDS = ["rID", "ftCode", "type"]

_GML_NS = "{http://www.opengis.net/gml/3.2}"
# DKG3D-GML-583906-BldA3d-20260317.xml / DKG3D-SHP-583906-BldA3d-20260317.shp
_NAME_RE = re.compile(r"^DKG3D-(GML|SHP)-(.+-BldA3d-.+)\.(xml|shp)$", re.IGNORECASE)
_MAX_ZIP_DEPTH = 4


# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------

def _extract_zip(zip_path, dest):
    """Extract BldA3d files and inner zips of ``zip_path`` flat into ``dest``."""
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            # Flatten to the basename: guards against path traversal, and GSI
            # file names are unique per sheet anyway.
            name = os.path.basename(member.filename)
            lower = name.lower()
            if not name or not (lower.endswith(".zip") or "blda3d" in lower):
                continue
            with zf.open(member) as src, open(os.path.join(dest, name), "wb") as out:
                shutil.copyfileobj(src, out)


def find_gsi3d_building_files(path, _workdir=None, _depth=0):
    """Return BldA3d sheet files under ``path`` (file, folder, or zip).

    A sheet present in both GML and Shapefile form is returned once (the
    Shapefile, which is faster to read). Zips, including nested ones, are
    extracted into ``_workdir``, which is required when ``path`` has zips.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"GSI 3D Basic Map path does not exist: {path}")

    candidates = []
    if os.path.isfile(path):
        candidates.append(path)
    else:
        for root, _dirs, files in os.walk(path):
            candidates.extend(os.path.join(root, f) for f in sorted(files))

    found = {}
    for f in candidates:
        if not f.lower().endswith(".zip"):
            _add_sheet(found, f)
            continue
        if _depth >= _MAX_ZIP_DEPTH:
            _logger.warning("Skipping %s: zips nested deeper than %d levels", f, _MAX_ZIP_DEPTH)
            continue
        if _workdir is None:
            raise ValueError("_workdir is required to read zipped GSI 3D data")
        dest = tempfile.mkdtemp(dir=_workdir)
        _extract_zip(f, dest)
        for sub in find_gsi3d_building_files(dest, _workdir=_workdir, _depth=_depth + 1):
            _add_sheet(found, sub)
    return sorted(found.values())


def _add_sheet(found, f):
    m = _NAME_RE.match(os.path.basename(f))
    if not m:
        return
    key = m.group(2).lower()
    if key not in found or m.group(1).upper() == "SHP":
        found[key] = f


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------

def _poslist_ring(ring_el):
    """Coordinates (lon, lat) of a gml:Ring, joining all its segments."""
    coords = []
    for pl in ring_el.iter(f"{_GML_NS}posList"):
        vals = np.array(pl.text.split(), dtype=float)
        pts = vals.reshape(-1, 2)[:, ::-1]  # lat lon -> lon lat
        if coords and len(pts) and tuple(pts[0]) == coords[-1]:
            pts = pts[1:]
        coords.extend(map(tuple, pts))
    return coords


def _surface_geometry(area_el):
    polys = []
    for patch in area_el.iter(f"{_GML_NS}PolygonPatch"):
        ext = patch.find(f"{_GML_NS}exterior")
        if ext is None:
            continue
        shell = _poslist_ring(ext)
        holes = [_poslist_ring(i) for i in patch.findall(f"{_GML_NS}interior")]
        if len(shell) >= 3:
            polys.append(Polygon(shell, [h for h in holes if len(h) >= 3]))
    if not polys:
        return None
    return polys[0] if len(polys) == 1 else MultiPolygon(polys)


def read_gsi3d_building_gml(path):
    """Read a ``DKG3D-GML-*-BldA3d-*.xml`` sheet into a GeoDataFrame (EPSG:4326)."""
    records, geoms = [], []
    for _event, el in ET.iterparse(path, events=("end",)):
        if not el.tag.endswith("}BldA3d"):
            continue
        rec = {}
        geom = None
        for child in el:
            local = child.tag.rsplit("}", 1)[-1]
            if local == "area":
                geom = _surface_geometry(child)
            elif local in _ELV_FIELDS:
                rec[local] = float(child.text) if child.text else GSI3D_NODATA
            elif local in _TEXT_FIELDS:
                rec[local] = (child.text or "").strip()
        if geom is not None:
            records.append(rec)
            geoms.append(geom)
        el.clear()
    df = pd.DataFrame.from_records(records, columns=_TEXT_FIELDS + _ELV_FIELDS)
    return gpd.GeoDataFrame(df, geometry=geoms, crs="EPSG:4326")


def _read_sheet(path, bbox):
    if path.lower().endswith(".shp"):
        gdf = gpd.read_file(path, bbox=bbox, encoding="utf-8")
        gdf = gdf.set_crs(epsg=4326, allow_override=True)
        if "ftCode" in gdf.columns:
            gdf["ftCode"] = gdf["ftCode"].astype(str)
    else:
        gdf = read_gsi3d_building_gml(path)
    for col in _ELV_FIELDS:
        if col not in gdf.columns:
            gdf[col] = GSI3D_NODATA
    for col in _TEXT_FIELDS:
        if col not in gdf.columns:
            gdf[col] = None
    return gdf[_TEXT_FIELDS + _ELV_FIELDS + ["geometry"]]


def load_gdf_from_gsi3d(path, rectangle_vertices, height_stat="max"):
    """Load GSI 3D Basic Map buildings inside ``rectangle_vertices``.

    Args:
        path: A BldA3d file, a folder of sheets, or a zip as delivered
            (folders are searched recursively, nested zips are opened).
        rectangle_vertices: (lon, lat) vertices of the area of interest.
        height_stat: Roof elevation to use: ``"max"`` (default, 最大標高),
            ``"upper_quartile"``, ``"median"``, ``"lower_quartile"``, or
            ``"absolute_max"`` (極大標高, can include trees and power lines).

    Returns:
        GeoDataFrame (EPSG:4326) with ``height`` (roof minus ground, NaN when
        unknown or negative), ``min_height`` (0), ``id``, and the source
        attributes ``gsi_rid``, ``gsi_type``, ``gsi_ftcode``, ``gsi_ground_elv``.
    """
    if height_stat not in GSI3D_HEIGHT_STATS:
        raise ValueError(
            f"Unknown gsi3d height_stat {height_stat!r}; choose one of {sorted(GSI3D_HEIGHT_STATS)}"
        )
    roof_field = GSI3D_HEIGHT_STATS[height_stat]

    lons = [v[0] for v in rectangle_vertices]
    lats = [v[1] for v in rectangle_vertices]
    bbox = (min(lons), min(lats), max(lons), max(lats))
    roi = Polygon(rectangle_vertices) if len(rectangle_vertices) >= 3 else box(*bbox)

    workdir = tempfile.mkdtemp(prefix="voxcity_gsi3d_")
    try:
        files = find_gsi3d_building_files(path, _workdir=workdir)
        if not files:
            raise FileNotFoundError(
                f"No GSI 3D Basic Map building files (DKG3D-*-BldA3d-*.xml/.shp) found in {path}"
            )
        frames = []
        for f in files:
            gdf = _read_sheet(f, bbox)
            gdf = gdf[gdf.geometry.intersects(roi)]
            if len(gdf):
                frames.append(gdf)
            _logger.debug("GSI 3D sheet %s: %d buildings in area", os.path.basename(f), len(gdf))
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    if frames:
        gdf = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), geometry="geometry", crs="EPSG:4326")
    else:
        gdf = gpd.GeoDataFrame(columns=_TEXT_FIELDS + _ELV_FIELDS + ["geometry"], geometry="geometry", crs="EPSG:4326")

    roof = gdf[roof_field].astype(float).where(gdf[roof_field].astype(float) > GSI3D_NODATA)
    ground = gdf["grElv"].astype(float).where(gdf["grElv"].astype(float) > GSI3D_NODATA)
    height = roof - ground
    height = height.where(height >= 0)

    out = gpd.GeoDataFrame(
        {
            "height": height.astype(float).to_numpy(),
            "min_height": np.zeros(len(gdf)),
            "id": np.arange(len(gdf)),
            "gsi_rid": gdf["rID"].to_numpy(),
            "gsi_type": gdf["type"].to_numpy(),
            "gsi_ftcode": gdf["ftCode"].to_numpy(),
            "gsi_ground_elv": ground.to_numpy(),
        },
        geometry=gdf.geometry.to_numpy(),
        crs="EPSG:4326",
    )
    _logger.info(
        "GSI 3D Basic Map: %d buildings from %d sheet(s); %d without height (%s - grElv)",
        len(out), len(files), int(out["height"].isna().sum()), roof_field,
    )
    return out
