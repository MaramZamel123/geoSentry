"""Step 2A: Query Sentinel-1 Bursts for Kujukuri Cluster 14 & submit ALL SBAS InSAR jobs to ASF HyP3."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import asf_search as asf
import geopandas as gpd
import hyp3_sdk as sdk
from shapely.geometry import box, shape

from scripts.config import CRS_WGS84, DATA_PROCESSED, DEFAULT_ROI, ROIS


def select_best_burst(roi_key: str, path_number: int, direction: str) -> tuple[str, list]:
    roi = ROIS[roi_key]
    west, south, east, north = roi["bbox"]
    aoi_geom = (
        gpd.read_file(roi["aoi_file"]).to_crs(CRS_WGS84).geometry.union_all()
        if roi.get("aoi_file") and Path(roi["aoi_file"]).exists()
        else box(west, south, east, north)
    )
    wkt_aoi = f"POLYGON(({west} {south}, {east} {south}, {east} {north}, {west} {north}, {west} {south}))"

    print(f"[Step 2A] Searching S1 Bursts for {roi['name']} (Path {path_number} {direction})...")
    results = asf.geo_search(
        platform=[asf.PLATFORM.SENTINEL1],
        processingLevel=[asf.PRODUCT_TYPE.BURST],
        flightDirection=direction,
        relativeOrbit=path_number,
        polarization=[asf.POLARIZATION.VV],
        intersectsWith=wkt_aoi,
        start=f"{roi['start_date']}T00:00:00Z",
        end=f"{roi['end_date']}T23:59:59Z",
    )

    if not results:
        raise RuntimeError("No bursts found. Check path_number, direction, or date range.")

    # Group granules by fullBurstID and check spatial coverage over Cluster 14 AOI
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

    print("[Step 2A] Burst coverage over Cluster 14 AOI:")
    for bid, recs in sorted(by_burst.items()):
        print(f"          - {bid}: {len(recs)} acquisitions | AOI coverage = {coverage_ratio[bid]*100:.1f}%")

    # Pick burst with highest AOI coverage, breaking ties by acquisition count
    best_bid = max(by_burst.keys(), key=lambda b: (round(coverage_ratio[b], 3), len(by_burst[b])))
    burst_list = sorted(by_burst[best_bid], key=lambda r: r.properties["startTime"])
    seen_dates = set()
    unique_bursts = []
    for r in burst_list:
        d = r.properties["startTime"][:10]
        if d not in seen_dates:
            seen_dates.add(d)
            unique_bursts.append(r)

    print(f"[Step 2A] Selected Burst ID: {best_bid} ({len(unique_bursts)} unique dates)")
    return best_bid, unique_bursts


def build_sbas_pairs(bursts: list, max_temporal_days: int = 48, neighbors: int = 3) -> list[tuple]:
    """Build Small Baseline Subset (SBAS) interferogram pairs (each date paired with next `neighbors` dates)."""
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


def submit_jobs(
    roi_key: str,
    path_number: int = 141,
    direction: str = "ASCENDING",
    max_days: int = 48,
    neighbors: int = 3,
    max_jobs: int | None = None,
    dry_run: bool = False,
) -> None:
    best_bid, bursts = select_best_burst(roi_key, path_number, direction)
    pairs = build_sbas_pairs(bursts, max_temporal_days=max_days, neighbors=neighbors)

    if max_jobs is not None and len(pairs) > max_jobs:
        print(f"[Step 2A] Trimming pairs from {len(pairs)} to max_jobs={max_jobs}...")
        pairs = pairs[:max_jobs]

    print(f"[Step 2A] Prepared ALL {len(pairs)} SBAS interferogram pairs (temporal baseline <= {max_days} days).")

    work_dir = DATA_PROCESSED / roi_key / "hyp3"
    work_dir.mkdir(parents=True, exist_ok=True)
    pairs_file = work_dir / f"{roi_key}_submitted_pairs.json"

    if dry_run:
        preview = [
            {
                "ref_granule": p[0].properties["sceneName"],
                "sec_granule": p[1].properties["sceneName"],
                "ref_date": p[0].properties["startTime"][:10],
                "sec_date": p[1].properties["startTime"][:10],
                "temporal_baseline_days": p[2],
            }
            for p in pairs
        ]
        pairs_file.write_text(json.dumps({"burst_id": best_bid, "total_pairs": len(preview), "pairs": preview}, indent=2))
        print(f"[Step 2A] DRY RUN complete. Saved all {len(preview)} pairs -> {pairs_file}")
        return

    # Authenticate using ~/.netrc (NASA Earthdata credentials)
    hyp3 = sdk.HyP3()
    quota = hyp3.my_info()
    print(f"[Step 2A] Connected to ASF HyP3 as '{quota['user_id']}' | Remaining credits: {quota['remaining_credits']}")

    job_name = f"geosentry_{roi_key}_p{path_number}"
    submitted_records = []

    # Submit in batches of 50
    batch_size = 50
    for idx in range(0, len(pairs), batch_size):
        chunk = pairs[idx : idx + batch_size]
        batch_jobs = sdk.Batch()
        for ref_r, sec_r, _ in chunk:
            batch_jobs += hyp3.submit_insar_isce_burst_job(
                granule1=ref_r.properties["sceneName"],
                granule2=sec_r.properties["sceneName"],
                name=job_name,
                looks="20x4",  # ~80m ground posting, clean phase & MintPy-ready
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
        print(f"          Submitted batch {idx + 1}..{idx + len(chunk)} / {len(pairs)}")

    pairs_file.write_text(json.dumps({"burst_id": best_bid, "job_name": job_name, "total_jobs": len(submitted_records), "jobs": submitted_records}, indent=2))
    print(f"[Step 2A] All {len(submitted_records)} HyP3 jobs submitted! Manifest -> {pairs_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 2A: Submit ALL HyP3 Burst InSAR jobs for Kujukuri.")
    parser.add_argument("--roi", choices=list(ROIS.keys()), default=DEFAULT_ROI)
    parser.add_argument("--path", type=int, default=141)
    parser.add_argument("--direction", default="ASCENDING")
    parser.add_argument("--max-days", type=int, default=48)
    parser.add_argument("--neighbors", type=int, default=3)
    parser.add_argument("--max-jobs", type=int, default=None, help="Optional cap on number of pairs (default: ALL pairs).")
    parser.add_argument("--dry-run", action="store_true", help="Preview burst coverage & pairs without submitting.")
    args = parser.parse_args()
    submit_jobs(args.roi, args.path, args.direction, args.max_days, args.neighbors, args.max_jobs, args.dry_run)