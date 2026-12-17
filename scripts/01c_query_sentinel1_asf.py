"""Step 1C: Query ASF API for Sentinel-1 Level-1 SLC & Burst metadata over Kujukuri."""

import argparse
import asf_search as asf
import pandas as pd

from scripts.config import DATA_RAW, DEFAULT_ROI, ROIS


def query_sentinel1(roi_key: str, start_date: str | None = None, end_date: str | None = None) -> None:
    roi = ROIS[roi_key]
    west, south, east, north = roi["bbox"]
    start = start_date or roi["start_date"]
    end = end_date or roi["end_date"]

    wkt_aoi = (
        f"POLYGON(({west} {south}, {east} {south}, "
        f"{east} {north}, {west} {north}, {west} {south}))"
    )

    print("[Step 1C] Querying ASF for Sentinel-1 SLC scenes...")
    print(f"          ROI: {roi['name']} | Window: {start} to {end}")

    results = asf.geo_search(
        platform=[asf.PLATFORM.SENTINEL1],
        processingLevel=[asf.PRODUCT_TYPE.SLC],
        beamMode=[asf.BEAMMODE.IW],
        polarization=[asf.POLARIZATION.VV, asf.POLARIZATION.VV_VH],
        intersectsWith=wkt_aoi,
        start=f"{start}T00:00:00Z",
        end=f"{end}T23:59:59Z",
    )

    if not results:
        raise RuntimeError("No Sentinel-1 SLC granules found for the given ROI and dates.")

    rows = []
    for r in results:
        p = r.properties
        rows.append(
            {
                "granule_id": p.get("sceneName"),
                "file_id": p.get("fileID"),
                "platform": p.get("platform"),
                "start_time": p.get("startTime"),
                "flight_direction": p.get("flightDirection"),
                "path_number": p.get("pathNumber"),
                "frame_number": p.get("frameNumber"),
                "polarization": p.get("polarization"),
                "bytes": p.get("bytes"),
                "size_gb": round((p.get("bytes") or 0) / (1024**3), 2),
                "url": p.get("url"),
            }
        )

    df = pd.DataFrame(rows).sort_values("start_time").reset_index(drop=True)
    catalog_path = DATA_RAW / f"{roi_key}_sentinel1_slc_catalog.csv"
    df.to_csv(catalog_path, index=False)

    print(f"[Step 1C] Found {len(df)} total SLC granules -> {catalog_path}")
    print("\n--- Orbit / Track Summary (Pick ONE consistent Path + Frame) ---")
    summary = (
        df.groupby(["flight_direction", "path_number", "frame_number"])
        .agg(
            scene_count=("granule_id", "count"),
            first_date=("start_time", "min"),
            last_date=("start_time", "max"),
            total_gb_if_local=("size_gb", "sum"),
        )
        .reset_index()
        .sort_values("scene_count", ascending=False)
    )
    print(summary.to_string(index=False))

    # Query Burst IDs covering the AOI for HyP3 Step 2A
    best = summary.iloc[0]
    burst_res = asf.geo_search(
        platform=[asf.PLATFORM.SENTINEL1],
        processingLevel=[asf.PRODUCT_TYPE.BURST],
        flightDirection=best["flight_direction"],
        relativeOrbit=int(best["path_number"]),
        polarization=[asf.POLARIZATION.VV],
        intersectsWith=wkt_aoi,
        start=f"{start}T00:00:00Z",
        end=f"{end}T23:59:59Z",
    )
    burst_ids = sorted({r.properties.get("burst", {}).get("fullBurstID") for r in burst_res if r.properties.get("burst")})
    print(f"\n[Step 1C] Best Track: {best['flight_direction']} Path {best['path_number']} / Frame {best['frame_number']}")
    print(f"[Step 1C] Covering Full Burst ID(s) for Step 2A: {burst_ids}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Query Sentinel-1 SLC & Burst metadata via ASF API.")
    parser.add_argument("--roi", choices=list(ROIS.keys()), default=DEFAULT_ROI)
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    args = parser.parse_args()
    query_sentinel1(args.roi, args.start, args.end)