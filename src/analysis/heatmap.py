"""
robot_heatmaps.py  ->  e.g. src/postprocessing/robot_heatmaps.py

One heatmap PNG per robot (canonical_id), drawn on the field using the same
homography as your radar view, plus a combined sheet.

    python robot_heatmaps.py
or
    from src.postprocessing.robot_heatmaps import make_heatmaps
    make_heatmaps("outputs/detections/robot_data.npz")
"""

from pathlib import Path

import cv2
import numpy as np

try:
    from src.config import FIELD_SIZE, HOMOGRAPHY_CSV_PATH
except Exception:  # standalone use
    FIELD_SIZE = (1657, 800)
    HOMOGRAPHY_CSV_PATH = "src/homography/initiation/homography.csv"


def field_positions(boxes, csv_path, field_size):
    """Bottom-centre of each box (where the robot touches the floor) -> field coords."""
    w, h = field_size
    src = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    dst = np.array(
        [[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32
    )  # same as FieldTransformer
    H, _ = cv2.findHomography(src, dst)
    feet = np.column_stack(((boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]))
    return cv2.perspectiveTransform(
        feet.reshape(-1, 1, 2).astype(np.float32), H
    ).reshape(-1, 2)


def _density(points, field_size, cell, sigma):
    """Smoothed 2D histogram, shape (H//cell, W//cell), in frames per cell."""
    w, h = field_size
    hist, _, _ = np.histogram2d(
        points[:, 0], points[:, 1], bins=[w // cell, h // cell], range=[[0, w], [0, h]]
    )
    return cv2.GaussianBlur(hist.T.astype(np.float32), (0, 0), sigma / cell)


def _render(density, vmax, field_size, background, alpha, label):
    w, h = field_size
    heat = cv2.resize(density / max(vmax, 1e-9), (w, h), interpolation=cv2.INTER_LINEAR)
    heat = np.clip(heat, 0, 1)
    color = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET).astype(
        np.float32
    )
    bg = background.astype(np.float32)
    weight = (alpha * np.sqrt(heat))[
        ..., None
    ]  # sqrt: low density still visible, fades to 0
    out = (bg * (1 - weight) + color * weight).astype(np.uint8)
    cv2.rectangle(out, (0, 0), (w - 1, h - 1), (0, 0, 0), 2)
    cv2.putText(out, label, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    return out


def make_heatmaps(
    npz_path="outputs/detections/robot_data.npz",
    out_dir="outputs/heatmaps",
    csv_path=HOMOGRAPHY_CSV_PATH,
    field_size=FIELD_SIZE,
    background_path=None,  # optional top-down field image; resized to field_size
    cell=5,  # field cm per histogram cell
    sigma=30,  # blur radius in cm (bigger = smoother)
    shared_scale=False,  # True: same colour scale for every robot (compare time spent)
    alpha=0.8,
):
    data = np.load(npz_path)
    ids = data["canonical_id"] if "canonical_id" in data else data["tracker_id"]
    fps = float(data["fps"]) if "fps" in data else 60.0
    w, h = field_size

    if background_path:
        background = cv2.resize(cv2.imread(background_path), (w, h))
    else:
        background = np.full((h, w, 3), 255, np.uint8)

    pts_by_id = {}
    for rid in np.unique(ids[ids >= 0]):
        m = ids == rid
        pts = field_positions(data["box"][m], csv_path, field_size)
        inside = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
        pts_by_id[int(rid)] = pts[inside]
        print(
            f"robot {rid}: {m.sum()} rows, {m.sum() - inside.sum()} outside field (dropped)"
        )

    dens = {
        rid: _density(p, field_size, cell, sigma)
        for rid, p in pts_by_id.items()
        if len(p)
    }
    shared_max = max((d.max() for d in dens.values()), default=1.0)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tiles = []
    for rid, d in dens.items():
        seconds = len(pts_by_id[rid]) / fps
        label = f"robot {rid}  ({seconds:.1f}s on field)"
        img = _render(
            d,
            shared_max if shared_scale else d.max(),
            field_size,
            background,
            alpha,
            label,
        )
        cv2.imwrite(str(out / f"robot_{rid}.png"), img)
        tiles.append(img)

    if tiles:  # combined sheet, two columns
        if len(tiles) % 2:
            tiles.append(np.full_like(tiles[0], 255))
        rows = [np.hstack(tiles[i : i + 2]) for i in range(0, len(tiles), 2)]
        cv2.imwrite(str(out / "all_robots.png"), np.vstack(rows))
    print(f"saved {len(dens)} heatmaps to {out}")
    return dens


if __name__ == "__main__":
    make_heatmaps()
