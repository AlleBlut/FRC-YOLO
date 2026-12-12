from collections import defaultdict
import numpy as np


from src.config import (
    MIN_SHOOTING_FUEL,
    MIN_TRAJECTORY_COS,
    SHOOTING_MARGIN,
    SHOOTING_WINDOW,
    CORE_FRACTION,
)


def is_point_near_box(px, py, box_xyxy, margin=SHOOTING_MARGIN):
    """Return True if point (px, py) lies inside or within `margin` pixels of `box_xyxy`."""
    x1, y1, x2, y2 = box_xyxy
    margin_x, margin_y = SHOOTING_MARGIN
    return (x1 - margin_x <= px <= x2 + margin_x) and (
        y1 - margin_y <= py <= y2 + margin_y
    )


def is_point_in_core(px, py, box_xyxy, core_frac=CORE_FRACTION):
    x1, y1, x2, y2 = box_xyxy
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    half_w = (x2 - x1) * core_frac / 2.0
    half_h = (y2 - y1) * core_frac / 2.0
    return abs(px - cx) <= half_w and abs(py - cy) <= half_h


def _group_indices_by_frame(frames):
    by_frame = defaultdict(list)
    for idx, frame_idx in enumerate(frames):
        by_frame[int(frame_idx)].append(idx)
    return by_frame


def _find_shooting_robot_row(gx, gy, vx, vy, robot_rows, robot_boxes, margin):
    """Return the row index of the closest robot box that the gamepiece is moving away from."""
    best_row = None
    best_dist = float("inf")

    for r_idx in robot_rows:
        box = robot_boxes[r_idx]
        if not is_point_near_box(gx, gy, box, margin=margin):
            continue
        if is_point_in_core(
            gx, gy, box, CORE_FRACTION
        ):  # NEW: dismiss held/occluded balls
            continue

        cx = (box[0] + box[2]) / 2.0
        cy = (box[1] + box[3]) / 2.0
        dx = gx - cx
        dy = gy - cy

        # Positive dot product means the gamepiece is moving away from this robot's center.
        if (dx * vx + dy * vy) <= 0:
            continue

        dist = float(np.hypot(dx, dy))
        if dist < best_dist:
            best_dist = dist
            best_row = r_idx

    return best_row


def _has_similar_trajectory_cluster(
    velocities, min_fuel=MIN_SHOOTING_FUEL, min_cos=MIN_TRAJECTORY_COS
):
    """Return True if at least `min_fuel` velocity vectors share a similar direction."""
    if len(velocities) < min_fuel:
        return False

    vecs = np.asarray(velocities, dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    valid = norms[:, 0] > 0
    if int(valid.sum()) < min_fuel:
        return False

    unit = vecs[valid] / norms[valid]
    cos_matrix = unit @ unit.T
    return bool((cos_matrix >= min_cos).sum(axis=1).max() >= min_fuel)


def detect_shooting(
    robot_npz_path="outputs/detections/data.npz",
    gp_npz_path="outputs/detections/gamepiece_data.npz",
    margin=SHOOTING_MARGIN,
    min_fuel=MIN_SHOOTING_FUEL,
    min_cos=MIN_TRAJECTORY_COS,
    window=SHOOTING_WINDOW,
):
    """Cross-reference robot and gamepiece tracks to update `is_shooting` in the robot .npz."""
    with np.load(robot_npz_path) as data:
        robot_data = {key: data[key] for key in data.files}

    with np.load(gp_npz_path) as data:
        gp_frames = data["frame"]
        gp_ids = data["gp_track_id"]
        gp_pos = data["pos"]
        gp_vel = data["velocity"]

    robot_frames = robot_data["frame"]
    robot_boxes = robot_data["box"]
    robot_ids = (
        robot_data["canonical_id"]
        if "canonical_id" in robot_data
        else robot_data["tracker_id"]
    )
    is_shooting = np.zeros(len(robot_frames), dtype=bool)

    robot_by_frame = _group_indices_by_frame(robot_frames)
    gp_by_frame = _group_indices_by_frame(gp_frames)

    row_hits = defaultdict(dict)
    id_frame_hits = defaultdict(lambda: defaultdict(dict))

    for frame_idx, gp_rows in gp_by_frame.items():
        robot_rows = robot_by_frame.get(frame_idx)
        if not robot_rows:
            continue

        for g_idx in gp_rows:
            gx, gy = gp_pos[g_idx]
            vx, vy = gp_vel[g_idx]

            best_row = _find_shooting_robot_row(
                gx, gy, vx, vy, robot_rows, robot_boxes, margin
            )
            if best_row is None:
                continue

            gp_id = int(gp_ids[g_idx])
            vel = (float(vx), float(vy))
            row_hits[best_row][gp_id] = vel

            rid = int(robot_ids[best_row])
            if rid >= 0:
                id_frame_hits[rid][frame_idx][gp_id] = vel

    for r_idx in range(len(robot_frames)):
        rid = int(robot_ids[r_idx])
        frame_idx = int(robot_frames[r_idx])
        if window <= 0 or rid < 0:
            gp_map = row_hits.get(r_idx, {})
        else:
            gp_map = {}
            for wf in range(frame_idx - window, frame_idx + window + 1):
                gp_map.update(id_frame_hits[rid].get(wf, {}))

        if _has_similar_trajectory_cluster(
            list(gp_map.values()), min_fuel=min_fuel, min_cos=min_cos
        ):
            is_shooting[r_idx] = True

    np.savez_compressed(
        robot_npz_path,
        **{key: val for key, val in robot_data.items() if key != "is_shooting"},
        is_shooting=is_shooting,
    )
    return int(is_shooting.sum())
