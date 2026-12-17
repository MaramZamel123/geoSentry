"""Central configuration for GeoSentry Japan (Kujukuri) ROIs, paths, and constants."""

from pathlib import Path
import geopandas as gpd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

for _d in (DATA_RAW, DATA_PROCESSED, OUTPUTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Input Raw Files
RASTER_PATH = DATA_RAW / "UD.geo.tif"

CLUSTER14_AOI_PATH = DATA_RAW / "cluster14_aoi.geojson.gpkg"
CLUSTER14_BUILDINGS_RAW = DATA_RAW / "cluster14_buildings.gpkg"

CLUSTER12_AOI_PATH = DATA_RAW / "cluster12_aoi.geojson.gpkg"
CLUSTER12_BUILDINGS_RAW = DATA_RAW / "kujukuri_cluster12_buildings.geojson"

CLUSTER7_AOI_PATH = DATA_RAW / "cluster7_aoi.geojson.gpkg"
CLUSTER7_BUILDINGS_RAW = DATA_RAW / "kujukuri_cluster7_buildings.geojson"

# Coordinate Reference Systems
CRS_WGS84 = "EPSG:4326"
CRS_UTM_JAPAN = "EPSG:32654"  # WGS 84 / UTM Zone 54N (meters)
KUJUKURI_BROAD_BBOX = (140.0, 35.3, 140.6, 35.8)


def _load_aoi_from_file(aoi_path: Path) -> tuple[tuple[float, float, float, float], tuple[float, float]]:
    gdf = gpd.read_file(aoi_path).to_crs(CRS_WGS84)
    minx, miny, maxx, maxy = gdf.total_bounds
    centroid = gdf.to_crs(CRS_UTM_JAPAN).geometry.union_all().centroid
    c_wgs = gpd.GeoSeries([centroid], crs=CRS_UTM_JAPAN).to_crs(CRS_WGS84).iloc[0]
    bbox = (round(float(minx), 6), round(float(miny), 6), round(float(maxx), 6), round(float(maxy), 6))
    center = (round(float(c_wgs.x), 6), round(float(c_wgs.y), 6))
    return bbox, center


_c14_bbox, _c14_center = (
    _load_aoi_from_file(CLUSTER14_AOI_PATH)
    if CLUSTER14_AOI_PATH.exists()
    else ((140.30, 35.45, 140.33, 35.48), (140.315, 35.465))
)

_c12_bbox, _c12_center = (
    _load_aoi_from_file(CLUSTER12_AOI_PATH)
    if CLUSTER12_AOI_PATH.exists()
    else ((140.35, 35.70, 140.38, 35.72), (140.36315, 35.71075))
)

_c7_bbox, _c7_center = (
    _load_aoi_from_file(CLUSTER7_AOI_PATH)
    if CLUSTER7_AOI_PATH.exists()
    else ((140.30, 35.50, 140.33, 35.53), (140.315, 35.515))
)

ROIS = {
    "kujukuri_cluster14": {
        "name": "Kujukuri Cluster 14 (Target AOI)",
        "center": _c14_center,
        "bbox": _c14_bbox,
        "start_date": "2014-01-01",
        "end_date": "2020-12-31",
        "prefix": "KJ14",
        "aoi_file": CLUSTER14_AOI_PATH,
        "raw_buildings_file": CLUSTER14_BUILDINGS_RAW,
    },
    "kujukuri_cluster12": {
        "name": "Kujukuri Cluster 12 (Target AOI)",
        "center": _c12_center,
        "bbox": _c12_bbox,
        "start_date": "2014-01-01",
        "end_date": "2020-12-31",
        "prefix": "KJ12",
        "aoi_file": CLUSTER12_AOI_PATH,
        "raw_buildings_file": CLUSTER12_BUILDINGS_RAW,
    },
    "kujukuri_cluster7": {
        "name": "Kujukuri Cluster 7 (Target AOI)",
        "center": _c7_center,
        "bbox": _c7_bbox,
        "start_date": "2014-01-01",
        "end_date": "2020-12-31",
        "prefix": "KJ07",
        "aoi_file": CLUSTER7_AOI_PATH,
        "raw_buildings_file": CLUSTER7_BUILDINGS_RAW,
    },
}

DEFAULT_ROI = "kujukuri_cluster7"