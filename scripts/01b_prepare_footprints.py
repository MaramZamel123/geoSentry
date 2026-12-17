"""Step 1B: Ingest, clean, and standardize building footprints for GeoSentry Japan ROIs."""

import argparse
from pathlib import Path
import geopandas as gpd
from shapely.geometry import Polygon
from shapely.validation import make_valid

from scripts.config import CRS_UTM_JAPAN, CRS_WGS84, DATA_RAW, DEFAULT_ROI, ROIS


def prepare_buildings(roi_key: str) -> Path:
    roi = ROIS[roi_key]
    raw_path = roi["raw_buildings_file"]
    aoi_path = roi.get("aoi_file")

    if not raw_path.exists():
        raise FileNotFoundError(f"Raw buildings file not found: {raw_path}")

    print(f"[Step 1B] Reading building footprints from {raw_path.name}...")
    gdf = gpd.read_file(raw_path)
    raw_count = len(gdf)

    gdf = gdf[gdf.geometry.notna()].copy()
    gdf["geometry"] = gdf.geometry.apply(lambda g: make_valid(g) if not g.is_valid else g)
    gdf = gdf.explode(index_parts=False).reset_index(drop=True)
    gdf = gdf[gdf.geometry.type.isin(["Polygon", "MultiPolygon"])].copy().reset_index(drop=True)

    gdf = gdf.set_crs(CRS_WGS84) if gdf.crs is None else gdf.to_crs(CRS_WGS84)

    if aoi_path and aoi_path.exists():
        aoi_poly = gpd.read_file(aoi_path).to_crs(CRS_WGS84).geometry.union_all()
        gdf = gdf[gdf.geometry.intersects(aoi_poly)].copy().reset_index(drop=True)

    gdf_utm = gdf.to_crs(CRS_UTM_JAPAN)
    gdf_utm["area_m2"] = gdf_utm.geometry.area
    gdf_utm = gdf_utm[gdf_utm["area_m2"] >= 10.0].copy().reset_index(drop=True)

    gdf_utm["area_m2"] = gdf_utm.geometry.area.round(2)
    gdf_utm["perimeter_m"] = gdf_utm.geometry.length.round(2)
    ext_area = gdf_utm.geometry.apply(lambda g: Polygon(g.exterior).area if g.geom_type == "Polygon" else g.area)
    mrr_area = gdf_utm.geometry.minimum_rotated_rectangle().area.replace(0, 1e-6)
    gdf_utm["rectangularity"] = (ext_area / mrr_area).clip(0.0, 1.0).round(3)

    centroids_wgs = gpd.GeoSeries(gdf_utm.geometry.centroid, crs=CRS_UTM_JAPAN).to_crs(CRS_WGS84)

    gdf_clean = gdf_utm.to_crs(CRS_WGS84)
    gdf_clean["building_id"] = [f"{roi['prefix']}_{i+1:05d}" for i in range(len(gdf_clean))]
    gdf_clean["roi"] = roi_key
    gdf_clean["primary_source"] = "Manual"
    gdf_clean["footprint_source"] = "gpkg"
    gdf_clean["centroid_lon"] = centroids_wgs.x.round(6)
    gdf_clean["centroid_lat"] = centroids_wgs.y.round(6)

    keep_cols = [
        "building_id", "roi", "primary_source", "footprint_source",
        "area_m2", "perimeter_m", "rectangularity",
        "centroid_lat", "centroid_lon", "geometry",
    ]
    for extra in ("height", "num_floors", "building", "name", "building:levels"):
        if extra in gdf_clean.columns:
            keep_cols.insert(-1, extra)

    gdf_clean = gdf_clean[keep_cols]
    out_path = DATA_RAW / f"{roi_key}_buildings.geojson"
    gdf_clean.to_file(out_path, driver="GeoJSON")

    print(f"[Step 1B] Raw features: {raw_count} -> Cleaned polygons: {len(gdf_clean)}")
    print(f"          Median Area: {gdf_clean['area_m2'].median():.1f} m^2 | Median Rectangularity: {gdf_clean['rectangularity'].median():.3f}")
    print(f"          Saved -> {out_path}")
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 1B: Prepare building footprints for GeoSentry ROI.")
    parser.add_argument("--roi", choices=list(ROIS.keys()), default=DEFAULT_ROI)
    args = parser.parse_args()
    prepare_buildings(args.roi)