import argparse
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np
import rasterio
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds
from scipy import ndimage

from scripts.config import (
    CRS_WGS84,
    DEFAULT_ROI,
    KUJUKURI_BROAD_BBOX,
    OUTPUTS_DIR,
    RASTER_PATH,
    ROIS,
)


def inspect_and_detect_clusters(
    velocity_threshold: float = -5.0,
    min_cluster_pixels: int = 10,
    top_n: int = 15,
) -> list[dict]:
    """Inspect broad Kujukuri region and detect top subsidence clusters."""
    if not RASTER_PATH.exists():
        raise FileNotFoundError(f"Input raster not found at {RASTER_PATH}")

    west, south, east, north = KUJUKURI_BROAD_BBOX

    with rasterio.open(RASTER_PATH) as src:
        window = from_bounds(west, south, east, north, transform=src.transform)
        data = src.read(1, window=window, masked=True)
        transform = src.window_transform(window)

    values = data.filled(np.nan)
    valid_values = values[np.isfinite(values)]

    print("===== [Step 1A] KUJUKURI BROAD REGION =====")
    print(f"Shape: {data.shape} | Valid pixels: {data.count()}")
    print(
        f"Min: {np.min(valid_values):.2f} | "
        f"Median: {np.median(valid_values):.2f} | "
        f"Max: {np.max(valid_values):.2f}"
    )

    # Detect negative-velocity clusters
    mask = np.isfinite(values) & (values < velocity_threshold)
    labels, num_features = ndimage.label(mask)

    clusters = []
    for label_id in range(1, num_features + 1):
        rows, cols = np.where(labels == label_id)
        if len(rows) < min_cluster_pixels:
            continue

        c_row, c_col = int(np.mean(rows)), int(np.mean(cols))
        lon, lat = rasterio.transform.xy(transform, c_row, c_col)
        c_vals = values[rows, cols]

        clusters.append(
            {
                "id": label_id,
                "pixels": len(rows),
                "longitude": lon,
                "latitude": lat,
                "mean": float(np.mean(c_vals)),
                "minimum": float(np.min(c_vals)),
            }
        )

    clusters.sort(key=lambda x: x["pixels"], reverse=True)
    top_clusters = clusters[:top_n]

    print(f"\n===== TOP {len(top_clusters)} SUBSIDENCE CLUSTERS =====")
    for rank, c in enumerate(top_clusters, start=1):
        print(
            f"Cluster {rank:2d}: Pixels={c['pixels']:4d} | "
            f"Center=({c['longitude']:.5f}, {c['latitude']:.5f}) | "
            f"Mean={c['mean']:.2f} | Min={c['minimum']:.2f}"
        )

    # Plot overview + top clusters
    cluster_map = np.zeros(labels.shape, dtype=np.uint8)
    for rank, c in enumerate(top_clusters, start=1):
        cluster_map[labels == c["id"]] = rank
    cluster_map = np.ma.masked_where(cluster_map == 0, cluster_map)

    colors = plt.get_cmap("tab20").colors[: max(len(top_clusters), 1)]
    cluster_cmap = ListedColormap(colors)
    cluster_norm = BoundaryNorm(np.arange(0.5, len(top_clusters) + 1.5, 1), cluster_cmap.N)

    height, width = data.shape
    left, bottom, right, top = rasterio.transform.array_bounds(height, width, transform)
    vmin, vmax = np.percentile(valid_values, [2, 98])

    fig, ax = plt.subplots(figsize=(13, 9), dpi=200)
    bg = ax.imshow(data, extent=[left, right, bottom, top], origin="upper", cmap="RdBu_r", vmin=vmin, vmax=vmax)
    plt.colorbar(bg, ax=ax, label="Vertical Deformation Velocity (UD)")

    ax.imshow(
        cluster_map,
        extent=[left, right, bottom, top],
        origin="upper",
        cmap=cluster_cmap,
        norm=cluster_norm,
        alpha=0.85,
        interpolation="nearest",
    )

    for rank, c in enumerate(top_clusters, start=1):
        ax.scatter(c["longitude"], c["latitude"], color="black", marker="x", s=50)
        ax.annotate(
            str(rank),
            (c["longitude"], c["latitude"]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=9,
            fontweight="bold",
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="black", pad=1.5),
        )

    ax.set_title(f"Top {len(top_clusters)} Subsidence Clusters — Kujukuri", fontsize=14)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(alpha=0.3)
    plt.tight_layout()

    overview_path = OUTPUTS_DIR / "step1a_kujukuri_top_clusters.png"
    plt.savefig(overview_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[Step 1A] Saved clusters overview -> {overview_path}")
    return top_clusters


def plot_target_aoi(roi_key: str) -> None:
    """Crop and plot the target AOI window defined in config.py."""
    roi = ROIS[roi_key]
    west, south, east, north = roi["bbox"]
    center_lon, center_lat = roi["center"]

    print(f"\n===== [Step 1A] TARGET AOI: {roi['name']} =====")
    print(f"BBox (W, S, E, N): {west}, {south}, {east}, {north}")

    with rasterio.open(RASTER_PATH) as src:
        if src.crs is None:
            raise ValueError("Raster has no CRS.")
        bounds = transform_bounds(CRS_WGS84, src.crs, west, south, east, north)
        window = from_bounds(*bounds, transform=src.transform)
        data = src.read(1, window=window).astype("float32")
        if src.nodata is not None:
            data[data == src.nodata] = np.nan

    fig, ax = plt.subplots(figsize=(9, 8), dpi=250)
    im = ax.imshow(data, cmap="RdBu_r", extent=[west, east, south, north], origin="upper")
    ax.scatter(center_lon, center_lat, color="yellow", edgecolor="black", s=100, label="AOI Center")
    ax.set_title(f"{roi['name']}")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    plt.colorbar(im, ax=ax, label="UD Velocity")
    ax.legend()
    ax.grid(alpha=0.25)
    plt.tight_layout()

    aoi_fig_path = OUTPUTS_DIR / f"step1a_{roi_key}_aoi.png"
    plt.savefig(aoi_fig_path, dpi=250)
    plt.close(fig)
    print(f"[Step 1A] Saved target AOI plot   -> {aoi_fig_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 1A: Inspect Kujukuri raster & plot AOI.")
    parser.add_argument("--roi", choices=list(ROIS.keys()), default=DEFAULT_ROI)
    parser.add_argument("--threshold", type=float, default=-5.0)
    args = parser.parse_args()

    inspect_and_detect_clusters(velocity_threshold=args.threshold)
    plot_target_aoi(args.roi)