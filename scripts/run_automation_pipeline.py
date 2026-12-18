"""Automated incremental GeoSentry pipeline for ALL Kujukuri clusters (7, 12, 14).

Crops HyP3 GeoTIFFs on the fly during extraction and deletes .zip files immediately
to save ~98.8% disk space (~300 MB total for all 3 clusters instead of ~25 GB),
so MintPy (02c) can maintain a continuous time series from 2015 onward on GitHub Actions.

Usage:
1. Preview new pairs for ALL 3 clusters (dry run):
       python -m scripts.run_automation_pipeline --roi all --mode submit --dry-run

2. Submit new HyP3 jobs for ALL 3 clusters:
       python -m scripts.run_automation_pipeline --roi all --mode submit

3. Download finished jobs (auto-crop & delete .zip), then run 02c -> 03a -> 03b for ALL 3 clusters:
       python -m scripts.run_automation_pipeline --roi all --mode process

4. Run a single cluster (if needed):
       python -m scripts.run_automation_pipeline --roi kujukuri_cluster14 --mode submit --dry-run
"""

import argparse
import importlib
import json
import math
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import asf_search as asf
import geopandas as gpd
import hyp3_sdk as sdk
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.windows import from_bounds
from shapely.geometry import box, shape

from scripts.config import CRS_WGS84, DATA_PROCESSED, ROIS

# Import existing untouched pipeline steps (02c, 03a, 03b)
step_02c = importlib.import_module("scripts.02c_run_mintpy")
step_03a = importlib.import_module("scripts.03a_spatial_join")
step_03b = importlib.import_module("scripts.03b_decompose_and_features")


def get_last_processed_date(roi_key: str, default_start: str) -> str:
    """Find the latest date present in building_timeseries or submitted manifest."""
    out_dir = DATA_PROCESSED / roi_key
    ts_parquet = out_dir / f"building_timeseries_{roi_key}.parquet"
    ts_csv = out_dir / f"building_timeseries_{roi_key}.csv"
    manifest_path = out_dir / "hyp3" / f"{roi_key}_submitted_pairs.json"

    if ts_parquet.exists():
        df = pd.read_parquet(ts_parquet)
        date_cols = sorted([c for c in df.columns if c.startswith("d_")])
        if date_cols:
            last_str = date_cols[-1][2:]  # YYYYMMDD
            return f"{last_str[:4]}-{last_str[4:6]}-{last_str[6:8]}"

    if ts_csv.exists():
        df = pd.read_csv(ts_csv, nrows=1)
        date_cols = sorted([c for c in df.columns if c.startswith("d_")])
        if date_cols:
            last_str = date_cols[-1][2:]
            return f"{last_str[:4]}-{last_str[4:6]}-{last_str[6:8]}"

    if manifest_path.exists():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        jobs = data.get("jobs", data.get("pairs", []))
        if jobs:
            return max(j["sec_date"] for j in jobs)

    return default_start


def load_manifest(manifest_path: Path) -> dict:
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    return {"burst_id": None, "job_names": [], "jobs": []}


def get_existing_pairs(manifest: dict) -> set[tuple[str, str]]:
    jobs = manifest.get("jobs", manifest.get("pairs", []))
    return {(j["ref_date"], j["sec_date"]) for j in jobs}


def extract_and_crop_hyp3_zip(
    zip_path: Path,
    extract_dir: Path,
    roi_bbox_wgs84: tuple[float, float, float, float],
    crop_buffer_deg: float = 0.045,
) -> Path:
    """Extract only MintPy-required files from a HyP3 .zip and crop GeoTIFFs in-place.

    Keeps crop_buffer_deg (0.045 deg) slightly wider than 02c_run_mintpy.py's
    context_buffer_deg (0.03 deg) and snaps to the native UTM pixel grid so every
    pair aligns identically while saving ~98.8% disk space.
    """
    product_folder = extract_dir / zip_path.stem
    product_folder.mkdir(parents=True, exist_ok=True)

    # MintPy reads geometry files (_dem, _lv_theta, _lv_phi, _water_mask) from index [0] only
    has_existing_geom = any(extract_dir.glob("*/*_dem.tif"))
    required_ifg_suffixes = ("_unw_phase.tif", "_corr.tif")
    geom_suffixes = ("_dem.tif", "_lv_theta.tif", "_lv_phi.tif", "_water_mask.tif")

    west, south, east, north = roi_bbox_wgs84
    lon_min, lat_min = west - crop_buffer_deg, south - crop_buffer_deg
    lon_max, lat_max = east + crop_buffer_deg, north + crop_buffer_deg
    temp_tif = product_folder / "_tmp_extract.tif"

    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            fname = Path(member.filename).name

            # 1. Keep the HyP3 product metadata .txt file (~1 KB) required by prep_hyp3
            if fname.endswith(".txt") and not fname.endswith(".README.md.txt"):
                (product_folder / fname).write_bytes(zf.read(member))
                continue

            # 2. Skip unused rasters (_amp, _wrapped_phase, _los_rdr, duplicate DEMs)
            keep_tif = fname.endswith(required_ifg_suffixes) or (
                not has_existing_geom and fname.endswith(geom_suffixes)
            )
            if not keep_tif:
                continue

            temp_tif.write_bytes(zf.read(member))
            out_tif = product_folder / fname

            with rasterio.open(temp_tif) as src:
                transformer = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
                xs, ys = transformer.transform(
                    [lon_min, lon_max, lon_min, lon_max],
                    [lat_min, lat_min, lat_max, lat_max],
                )
                res_x, res_y = abs(src.transform.a), abs(src.transform.e)
                origin_x, origin_y = src.transform.c, src.transform.f

                # Snap crop bounds to exact native pixel grid coordinates
                snap_min_x = origin_x + math.floor((min(xs) - origin_x) / res_x) * res_x
                snap_max_x = origin_x + math.ceil((max(xs) - origin_x) / res_x) * res_x
                snap_max_y = origin_y - math.floor((origin_y - max(ys)) / res_y) * res_y
                snap_min_y = origin_y - math.ceil((origin_y - min(ys)) / res_y) * res_y

                window = (
                    from_bounds(snap_min_x, snap_min_y, snap_max_x, snap_max_y, src.transform)
                    .round_offsets()
                    .round_lengths()
                )

                fill_val = 0 if np.issubdtype(src.dtypes[0], np.integer) else np.nan
                data = src.read(1, window=window, boundless=True, fill_value=fill_val)
                profile = src.profile.copy()
                profile.update(
                    height=data.shape[0],
                    width=data.shape[1],
                    transform=src.window_transform(window),
                    compress="deflate",
                )
                with rasterio.open(out_tif, "w", **profile) as dst:
                    dst.write(data, 1)

            temp_tif.unlink(missing_ok=True)

    return product_folder


def select_best_burst_incremental(
    roi_key: str,
    start_date: str,
    end_date: str,
    path_number: int,
    direction: str,
) -> tuple[str, list]:
    roi = ROIS[roi_key]
    west, south, east, north = roi["bbox"]
    aoi_geom = (
        gpd.read_file(roi["aoi_file"]).to_crs(CRS_WGS84).geometry.union_all()
        if roi.get("aoi_file") and Path(roi["aoi_file"]).exists()
        else box(west, south, east, north)
    )
    wkt_aoi = f"POLYGON(({west} {south}, {east} {south}, {east} {north}, {west} {north}, {west} {south}))"

    print(f"[{roi_key}] Searching S1 Bursts ({start_date} -> {end_date})...")
    results = asf.geo_search(
        platform=[asf.PLATFORM.SENTINEL1],
        processingLevel=[asf.PRODUCT_TYPE.BURST],
        flightDirection=direction,
        relativeOrbit=path_number,
        polarization=[asf.POLARIZATION.VV],
        intersectsWith=wkt_aoi,
        start=f"{start_date}T00:00:00Z",
        end=f"{end_date}T23:59:59Z",
    )

    if not results:
        print(f"[{roi_key}] No new bursts found in this window.")
        return "", []

    by_burst: dict[str, list] = {}
    coverage_ratio: dict[str, float] = {}
    for r in results:
        bid = r.properties.get("burst", {}).get("fullBurstID")
        if not bid:
            continue
        by_burst.setdefault(bid, []).append(r)
        if bid not in coverage_ratio:
            b_geom = shape(r.geometry)
            coverage_ratio[bid] = b_geom.intersection(aoi_geom).area / max(aoi_geom.area, 1e-12)

    best_bid = max(by_burst.keys(), key=lambda b: (round(coverage_ratio[b], 3), len(by_burst[b])))
    burst_list = sorted(by_burst[best_bid], key=lambda r: r.properties["startTime"])

    seen_dates = set()
    unique_bursts = []
    for r in burst_list:
        d = r.properties["startTime"][:10]
        if d not in seen_dates:
            seen_dates.add(d)
            unique_bursts.append(r)

    print(f"[{roi_key}] Selected Burst ID: {best_bid} ({len(unique_bursts)} unique dates)")
    return best_bid, unique_bursts


def build_sbas_pairs(bursts: list, max_temporal_days: int = 48, neighbors: int = 3) -> list[tuple]:
    pairs = []
    n = len(bursts)
    for i in range(n):
        t1 = datetime.fromisoformat(bursts[i].properties["startTime"].replace("Z", "+00:00"))
        for k in range(1, neighbors + 1):
            if i + k >= n:
                break
            t2 = datetime.fromisoformat(bursts[i + k].properties["startTime"].replace("Z", "+00:00"))
            dt = (t2 - t1).days
            if 6 <= dt <= max_temporal_days:
                pairs.append((bursts[i], bursts[i + k], dt))
    return pairs


def mode_submit(
    roi_key: str,
    path_number: int,
    direction: str,
    max_days: int,
    neighbors: int,
    dry_run: bool,
) -> None:
    roi = ROIS[roi_key]
    work_dir = DATA_PROCESSED / roi_key / "hyp3"
    work_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = work_dir / f"{roi_key}_submitted_pairs.json"

    manifest = load_manifest(manifest_path)
    last_date_str = get_last_processed_date(roi_key, roi["start_date"])
    # Overlap by max_days to keep the SBAS network connected across runs
    search_start = (datetime.strptime(last_date_str, "%Y-%m-%d") - timedelta(days=max_days)).strftime("%Y-%m-%d")
    search_end = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    print(f"[{roi_key}] Last known date: {last_date_str} | Search window: {search_start} to {search_end}")
    best_bid, bursts = select_best_burst_incremental(roi_key, search_start, search_end, path_number, direction)
    if not bursts:
        return

    all_pairs = build_sbas_pairs(bursts, max_temporal_days=max_days, neighbors=neighbors)
    existing_pairs = get_existing_pairs(manifest)
    new_pairs = [
        p for p in all_pairs
        if (p[0].properties["startTime"][:10], p[1].properties["startTime"][:10]) not in existing_pairs
    ]

    print(f"[{roi_key}] Found {len(all_pairs)} pairs | {len(new_pairs)} NEW (skipping {len(all_pairs) - len(new_pairs)} duplicates).")
    if not new_pairs:
        print(f"[{roi_key}] Already up to date!")
        return

    if dry_run:
        print(f"[{roi_key}] DRY RUN — first 5 new pairs:")
        for r1, r2, dt in new_pairs[:5]:
            print(f"  {r1.properties['startTime'][:10]} -> {r2.properties['startTime'][:10]} ({dt}d)")
        return

    hyp3 = sdk.HyP3()
    quota = hyp3.my_info()
    print(f"[{roi_key}] HyP3 user: '{quota['user_id']}' | Remaining credits: {quota['remaining_credits']}")

    run_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
    job_name = f"geosentry_{roi_key}_p{path_number}_{run_tag}"

    submitted_records = []
    batch_size = 50
    for idx in range(0, len(new_pairs), batch_size):
        chunk = new_pairs[idx : idx + batch_size]
        batch_jobs = sdk.Batch()
        for ref_r, sec_r, _ in chunk:
            batch_jobs += hyp3.submit_insar_isce_burst_job(
                granule1=ref_r.properties["sceneName"],
                granule2=sec_r.properties["sceneName"],
                name=job_name,
                looks="20x4",
            )
        for job, (ref_r, sec_r, dt) in zip(batch_jobs, chunk):
            submitted_records.append(
                {
                    "job_id": job.job_id,
                    "job_name": job_name,
                    "burst_id": best_bid,
                    "ref_granule": ref_r.properties["sceneName"],
                    "sec_granule": sec_r.properties["sceneName"],
                    "ref_date": ref_r.properties["startTime"][:10],
                    "sec_date": sec_r.properties["startTime"][:10],
                    "temporal_baseline_days": dt,
                }
            )
        print(f"  [{roi_key}] Submitted batch {idx + 1}..{idx + len(chunk)} / {len(new_pairs)}")

    # Append new jobs to manifest instead of overwriting old history
    manifest["burst_id"] = best_bid
    manifest.setdefault("job_names", []).append(job_name)
    manifest.setdefault("jobs", []).extend(submitted_records)
    manifest["total_jobs"] = len(manifest["jobs"])
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[{roi_key}] Done! Submitted {len(submitted_records)} new jobs under '{job_name}'.")


def mode_process(
    roi_key: str,
    min_coherence: float,
    neighbor_radius_m: float,
    skip_download: bool = False,
) -> None:
    out_dir = DATA_PROCESSED / roi_key
    work_dir = out_dir / "hyp3"
    manifest_path = work_dir / f"{roi_key}_submitted_pairs.json"
    zip_dir = work_dir / "zips"
    extract_dir = work_dir / "products"
    mintpy_dir = out_dir / "mintpy"
    for d in (zip_dir, extract_dir, mintpy_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Download finished jobs from the latest batch, crop on the fly, and delete .zip immediately
    if not skip_download:
        if not manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")
        manifest = load_manifest(manifest_path)
        job_names = manifest.get("job_names", [])
        if not job_names and manifest.get("job_name"):
            job_names = [manifest["job_name"]]
        if not job_names:
            raise ValueError(f"No HyP3 job_name found in manifest for {roi_key}.")

        latest_job_name = job_names[-1]
        hyp3 = sdk.HyP3()
        batch = hyp3.find_jobs(name=latest_job_name)
        succeeded = [j for j in batch if j.succeeded()]
        running = [j for j in batch if not j.complete()]
        failed = [j for j in batch if j.failed()]
        print(
            f"[{roi_key}] Batch '{latest_job_name}': "
            f"{len(succeeded)}/{len(batch)} SUCCEEDED | {len(running)} RUNNING | {len(failed)} FAILED"
        )

        if running:
            print(f"[{roi_key}] Some jobs are still running on HyP3. Skipping for now.")
            return

        downloaded_new = 0
        for job in succeeded:
            file_info = job.files[0]
            zip_path = zip_dir / file_info["filename"]
            target_folder = extract_dir / zip_path.stem
            if target_folder.exists() and any(target_folder.glob("*_unw_phase.tif")):
                continue
            if not zip_path.exists():
                job.download_files(location=zip_dir)
            extract_and_crop_hyp3_zip(zip_path, extract_dir, ROIS[roi_key]["bbox"])
            if zip_path.exists():
                zip_path.unlink()
            downloaded_new += 1

        if downloaded_new == 0 and (out_dir / f"building_timeseries_{roi_key}.csv").exists():
            print(f"[{roi_key}] Latest batch already processed. Skipping MintPy re-run.")
            return

    # 2. Run MintPy (02c)
    print(f"[{roi_key}] Running Step 2C (MintPy)...")
    cfg_path = step_02c.build_mintpy_config(roi_key, extract_dir, mintpy_dir)
    step_02c.smallbaselineApp.main([str(cfg_path), "--dir", str(mintpy_dir)])
    step_02c.export_ps_table(roi_key, mintpy_dir, out_dir, min_coherence=min_coherence)

    # 3. Run Spatial Join (03a) -> produces building_timeseries_{roi}.csv & .parquet
    print(f"[{roi_key}] Running Step 3A (Spatial Join)...")
    _, ts_parquet = step_03a.run_spatial_join(roi_key=roi_key, min_coherence=min_coherence)

    # 4. Run STL & Feature Extraction (03b) -> produces building_features_{roi}.csv & .parquet
    print(f"[{roi_key}] Running Step 3B (STL & Features)...")
    _, feat_parquet = step_03b.run_feature_extraction(roi_key=roi_key, neighbor_radius_m=neighbor_radius_m)

    ts_csv = out_dir / f"building_timeseries_{roi_key}.csv"
    feat_csv = out_dir / f"building_features_{roi_key}.csv"

    print(f"\n[{roi_key}] Complete! Key outputs ready for the ML model:")
    print(f"  - Building Time Series (CSV)     : {ts_csv}")
    print(f"  - Building Features (CSV)        : {feat_csv}")
    print(f"  - Building Time Series (Parquet) : {ts_parquet}")
    print(f"  - Building Features (Parquet)    : {feat_parquet}")


def main() -> None:
    parser = argparse.ArgumentParser(description="GeoSentry Automated Incremental Pipeline (3 Clusters)")
    parser.add_argument(
        "--roi",
        choices=["all"] + list(ROIS.keys()),
        default="all",
        help="Target ROI key, or 'all' to run clusters 7, 12, and 14 together (default: all).",
    )
    parser.add_argument("--mode", choices=["submit", "process"], required=True)
    parser.add_argument("--path", type=int, default=141)
    parser.add_argument("--direction", default="ASCENDING")
    parser.add_argument("--max-days", type=int, default=48)
    parser.add_argument("--neighbors", type=int, default=3)
    parser.add_argument("--min-coherence", type=float, default=0.65)
    parser.add_argument("--neighbor-radius-m", type=float, default=150.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    target_rois = list(ROIS.keys()) if args.roi == "all" else [args.roi]
    print(f"=== Running GeoSentry Automation | mode={args.mode} | ROIs={target_rois} ===")

    for roi_key in target_rois:
        print(f"\n{'=' * 60}\n>>> Processing ROI: {roi_key}\n{'=' * 60}")
        try:
            if args.mode == "submit":
                mode_submit(roi_key, args.path, args.direction, args.max_days, args.neighbors, args.dry_run)
            else:
                mode_process(roi_key, args.min_coherence, args.neighbor_radius_m, args.skip_download)
        except Exception as exc:
            print(f"[ERROR] {roi_key} failed: {exc}")
            print(f"        Continuing with remaining ROIs...")

    print("\n=== All requested ROIs finished ===")


if __name__ == "__main__":
    main()
