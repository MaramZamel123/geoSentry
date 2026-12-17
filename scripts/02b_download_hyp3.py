"""Step 2B: Monitor ASF HyP3 InSAR jobs and download/extract finished GeoTIFF products."""

import argparse
import json
import time
import zipfile
from pathlib import Path

import hyp3_sdk as sdk

from scripts.config import DATA_PROCESSED, DEFAULT_ROI, ROIS


def download_hyp3_products(
    roi_key: str,
    poll_seconds: int = 60,
    no_wait: bool = False,
) -> None:
    work_dir = DATA_PROCESSED / roi_key / "hyp3"
    manifest_path = work_dir / f"{roi_key}_submitted_pairs.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}. Run Step 2A first.")

    manifest = json.loads(manifest_path.read_text())
    job_name = manifest.get("job_name")
    if not job_name:
        raise ValueError("No 'job_name' in manifest. Make sure you ran Step 2A without --dry-run.")

    zip_dir = work_dir / "zips"
    extract_dir = work_dir / "products"
    zip_dir.mkdir(parents=True, exist_ok=True)
    extract_dir.mkdir(parents=True, exist_ok=True)

    hyp3 = sdk.HyP3()
    print(f"[Step 2B] Checking HyP3 batch '{job_name}'...")

    while True:
        batch = hyp3.find_jobs(name=job_name)
        total = len(batch)
        succeeded = [j for j in batch if j.succeeded()]
        failed = [j for j in batch if j.failed()]
        running = [j for j in batch if not j.complete()]

        print(
            f"[Step 2B] Status: {len(succeeded)}/{total} SUCCEEDED | "
            f"{len(running)} RUNNING/PENDING | {len(failed)} FAILED"
        )

        if not running or no_wait:
            break

        print(f"          Waiting {poll_seconds}s before next check (Ctrl+C to stop safely)...")
        time.sleep(poll_seconds)

    if not succeeded:
        print("[Step 2B] No succeeded jobs ready to download yet.")
        return

    print(f"[Step 2B] Downloading & extracting {len(succeeded)} finished interferograms...")
    downloaded_count = 0
    for idx, job in enumerate(succeeded, start=1):
        file_info = job.files[0]
        zip_path = zip_dir / file_info["filename"]
        folder_name = zip_path.stem
        target_folder = extract_dir / folder_name

        if target_folder.exists() and any(target_folder.glob("*.tif")):
            continue

        if not zip_path.exists():
            job.download_files(location=zip_dir)

        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

        downloaded_count += 1
        if downloaded_count % 25 == 0 or idx == len(succeeded):
            print(f"          Processed {idx}/{len(succeeded)} products...")

    print(f"[Step 2B] Done! Extracted products ready for MintPy -> {extract_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 2B: Monitor & download HyP3 InSAR products.")
    parser.add_argument("--roi", choices=list(ROIS.keys()), default=DEFAULT_ROI)
    parser.add_argument("--poll-seconds", type=int, default=60, help="Seconds between status checks.")
    parser.add_argument("--no-wait", action="store_true", help="Download currently finished jobs and exit.")
    args = parser.parse_args()
    download_hyp3_products(args.roi, args.poll_seconds, args.no_wait)