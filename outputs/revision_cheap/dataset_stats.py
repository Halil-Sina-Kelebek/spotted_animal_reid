"""Dataset statistics table (reviewer 1: images per camera, spatial spread, time span), multi-animal crops left out.

    outputs/fig4_revision/run_in_docker.sh outputs/revision_cheap/dataset_stats.py
Writes results/dataset_stats.{json,md,tex}.
"""

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull

from spotted.config import load_config
from spotted.data import load_dataset
from spotted.location import camera_distances, load_camera_positions

OUT = Path(__file__).resolve().parent / "results"
ENCOUNTER_S = 3600  # same camera, chained gaps <= 1 h


def hull_area_km2(latlon: np.ndarray) -> float:
    if len(latlon) < 3:
        return 0.0
    lat0 = np.radians(latlon[:, 0].mean())
    xy = np.c_[latlon[:, 1] * 111.32 * np.cos(lat0), latlon[:, 0] * 110.57]  # equirectangular, km
    return float(ConvexHull(xy).volume)


def stats(cfg, name: str) -> dict:
    dc = cfg.dataset(name)
    ds = load_dataset(dc.images, drop_multi_animal_crops=cfg.drop_multi_animal_crops)
    n = len(ds)
    ids, per_id = np.unique(ds.labels, return_counts=True)
    cams, per_cam = np.unique(ds.cameras, return_counts=True)
    pos = load_camera_positions(dc.locations)
    cam_dist = camera_distances(list(cams), pos)
    off = ~np.eye(len(cams), dtype=bool)
    cam = np.array(ds.cameras)
    same_cam = cam[:, None] == cam[None, :]
    secs = np.abs(ds.timestamps[:, None] - ds.timestamps[None, :]) * 86400
    _, enc = connected_components(same_cam & (secs <= ENCOUNTER_S), directed=False)
    enc_sizes = np.bincount(enc)
    same_id = ds.labels[:, None] == ds.labels[None, :]
    iu = np.triu_indices(n, 1)
    match = same_id[iu]
    cams_per_id = [len(set(cam[ds.labels == i])) for i in ids]
    first, last = (datetime(1970, 1, 1) + timedelta(days=float(t)) for t in (ds.timestamps.min(), ds.timestamps.max()))
    return {
        "dataset": name,
        "images": n,
        "multi_animal_crops_left_out": len(ds.dropped),
        "identities": int(len(ids)),
        "identities_one_image": int((per_id == 1).sum()),
        "images_per_identity_median": float(np.median(per_id)),
        "images_per_identity_max": int(per_id.max()),
        "matching_pairs": int(match.sum()),
        "matching_pairs_same_camera_share": float(same_cam[iu][match].mean()),
        "identities_at_2plus_cameras": int(sum(c >= 2 for c in cams_per_id)),
        "cameras": int(len(cams)),
        "images_per_camera_median": float(np.median(per_cam)),
        "images_per_camera_min": int(per_cam.min()),
        "images_per_camera_max": int(per_cam.max()),
        "max_camera_distance_km": float(cam_dist.max()),
        "median_nearest_camera_km": float(np.median(np.where(off, cam_dist, np.inf).min(1))) if len(cams) > 1 else 0.0,
        "camera_hull_area_km2": hull_area_km2(np.array([pos[c] for c in cams])),
        "first_image": first.strftime("%Y-%m-%d"),
        "last_image": last.strftime("%Y-%m-%d"),
        "time_span_days": float(ds.timestamps.max() - ds.timestamps.min()),
        "encounters": int(len(enc_sizes)),
        "encounters_2plus_images": int((enc_sizes >= 2).sum()),
        "largest_encounter": int(enc_sizes.max()),
    }


ROWS = [  # key, label, format
    ("images", "Images", "{:d}"),
    ("multi_animal_crops_left_out", "Multi-animal crops left out", "{:d}"),
    ("identities", "Identities", "{:d}"),
    ("identities_one_image", "Identities with one image", "{:d}"),
    ("images_per_identity_median", "Images per identity, median", "{:g}"),
    ("images_per_identity_max", "Images per identity, max", "{:d}"),
    ("matching_pairs", "Matching pairs", "{:d}"),
    ("matching_pairs_same_camera_share", "Matching pairs at the same camera", "{:.0%}"),
    ("identities_at_2plus_cameras", "Identities seen at >= 2 cameras", "{:d}"),
    ("cameras", "Cameras", "{:d}"),
    ("images_per_camera_median", "Images per camera, median", "{:g}"),
    ("images_per_camera_range", "Images per camera, range", "{}"),
    ("max_camera_distance_km", "Largest camera distance (km)", "{:.1f}"),
    ("median_nearest_camera_km", "Nearest-camera distance, median (km)", "{:.2f}"),
    ("camera_hull_area_km2", "Camera convex-hull area (km^2)", "{:.0f}"),
    ("period", "Period", "{}"),
    ("time_span_days", "Time span (days)", "{:.0f}"),
    ("encounters", "Encounters (same camera, gaps <= 1 h)", "{:d}"),
    ("encounters_2plus_images", "Encounters with >= 2 images", "{:d}"),
    ("largest_encounter", "Largest encounter (images)", "{:d}"),
]


def main():
    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    res = [stats(cfg, d) for d in cfg.datasets]
    for r in res:
        r["images_per_camera_range"] = f"{r['images_per_camera_min']}-{r['images_per_camera_max']}"
        r["period"] = f"{r['first_image']} to {r['last_image']}"
    (OUT / "dataset_stats.json").write_text(json.dumps(res, indent=1))
    names = [r["dataset"] for r in res]
    md = ["| | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    tex = [r"\begin{tabular}{l" + "r" * len(names) + "}", r"\toprule", " & " + " & ".join(names) + r" \\",
           r"\midrule"]
    for key, label, fmt in ROWS:
        cells = [fmt.format(r[key]) for r in res]
        md.append(f"| {label} | " + " | ".join(cells) + " |")
        tex.append(label.replace(">=", r"$\geq$").replace("km^2", r"km$^2$").replace("%", r"\%") + " & "
                   + " & ".join(c.replace("%", r"\%") for c in cells) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "dataset_stats.md").write_text("\n".join(md) + "\n")
    (OUT / "dataset_stats.tex").write_text("\n".join(tex) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
