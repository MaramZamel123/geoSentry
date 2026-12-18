"""One-time utility to shrink existing uncropped HyP3 products/ from ~25 GB to ~300 MB."""

import math
from pathlib import Path
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.windows import from_bounds
from scripts.config import DATA_PROCESSED, ROIS


def shrink_roi(roi_key: str, crop_buffer_deg: float = 0.045) -> None:
    products_dir = DATA_PROCESSED / roi_key / "hyp3" / "products"
    if not products_dir.exists():
        return

    west, south, east, north = ROIS[roi_key]["bbox"]
    lon_min, lat_min = west - crop_buffer_deg, south - crop_buffer_deg
    lon_max, lat_max = east + crop_buffer_deg, north + crop_buffer_deg

    folders = sorted([p for p in products_dir.iterdir() if p.is_dir()])
    kept_geom = False

    for folder in folders:
        has_dem = any(folder.glob("*_dem.tif"))
        keep_geom_here = (not kept_geom) and has_dem
        if keep_geom_here:
            kept_geom = True

        for fpath in list(folder.iterdir()):
            name = fpath.name
            if name.endswith(".rsc") or name.endswith(".README.md.txt"):
                fpath.unlink(missing_ok=True)
                continue
            if name.endswith(".txt"):
                continue

            is_ifg = name.endswith(("_unw_phase.tif", "_corr.tif"))
            is_geom = name.endswith(("_dem.tif", "_lv_theta.tif", "_lv_phi.tif", "_water_mask.tif"))

            if not (is_ifg or (keep_geom_here and is_geom)):
                fpath.unlink(missing_ok=True)
                continue

            with rasterio.open(fpath) as src:
                transformer = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
                xs, ys = transformer.transform(
                    [lon_min, lon_max, lon_min, lon_max],
                    [lat_min, lat_min, lat_max, lat_max],
                )
                res_x, res_y = abs(src.transform.a), abs(src.transform.e)
                origin_x, origin_y = src.transform.c, src.transform.f

                snap_min_x = origin_x + math.floor((min(xs) - origin_x) / res_x) * res_x
                snap_max_x = origin_x + math.ceil((max(xs) - origin_x) / res_x) * res_x
                snap_max_y = origin_y - math.floor((origin_y - max(ys)) / res_y) * res_y
                snap_min_y = origin_y - math.ceil((origin_y - min(ys)) / res_y) * res_y

                window = from_bounds(
                    snap_min_x, snap_min_y, snap_max_x, snap_max_y, src.transform
                ).round_offsets().round_lengths()

                fill_val = 0 if np.issubdtype(src.dtypes[0], np.integer) else np.nan
                data = src.read(1, window=window, boundless=True, fill_value=fill_val)
                profile = src.profile.copy()
                profile.update(
                    height=data.shape[0],
                    width=data.shape[1],
                    transform=src.window_transform(window),
                    compress="deflate",
                )

            tmp_out = fpath.with_suffix(".crop.tif")
            with rasterio.open(tmp_out, "w", **profile) as dst:
                dst.write(data, 1)
            tmp_out.replace(fpath)

    print(f"[{roi_key}] Shrunk {len(folders)} product folders successfully.")


if __name__ == "__main__":
    for key in ROIS:
        shrink_roi(key)
