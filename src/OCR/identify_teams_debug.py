import os
from collections import Counter, defaultdict

import cv2
import numpy as np

from src.config import VIDEO_PATH
from src.OCR.bumper_ocr import (
    BumperOCR,
    TrackIdentityManager,
    get_alliance_color,
)

# same limits the PARSeq training crops were filtered with
MIN_STRIP_W, MIN_STRIP_H = 24, 12
MIN_BLUR_VAR = 35.0
DEBUG_DIR = None  # set to e.g. "outputs/ocr_debug" to dump every strip with its read


def identify_teams(
    npz_path,
    red_teams,
    blue_teams,
    video_path=VIDEO_PATH,
    every_n=10,
    min_box_height=60,
    ckpt_path=None,
):
    """Reads bumper numbers for every canonical robot id and writes them to the npz.

    Run after stitch() (needs canonical_id). Adds two per-detection arrays:
        alliance: 0.0 = red, 1.0 = blue, NaN = unknown
        team:     team number, -1 = unknown

    Args:
        npz_path: robot npz produced by track_detect.run + embed + stitch
        red_teams / blue_teams: team numbers of each alliance (e.g. from TBA)
        every_n: only read every n-th frame (reading every frame adds nothing)
        min_box_height: skip robots smaller than this many pixels (digits unreadable)
    Returns:
        {canonical_id: team number string}
    """
    data = np.load(npz_path)
    frames, boxes, canon = data["frame"], data["box"], data["canonical_id"]

    by_frame = defaultdict(list)
    for i in range(len(frames)):
        if (
            canon[i] >= 0
            and frames[i] % every_n == 0
            and (boxes[i, 3] - boxes[i, 1]) >= min_box_height
        ):
            by_frame[int(frames[i])].append(i)
    if not by_frame:
        return {}
    sorted_frames = sorted(by_frame)

    ocr = BumperOCR(ckpt_path)
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, sorted_frames[0])
    current_cap_frame = sorted_frames[0]

    readings = []  # (frame_idx, canonical_id, pred, conf)
    color_votes = defaultdict(Counter)  # canonical_id -> Counter of "red"/"blue"
    stats, blur_vals = Counter(), []  # DEBUG
    if DEBUG_DIR:
        os.makedirs(DEBUG_DIR, exist_ok=True)
    for frame_idx in sorted_frames:
        while current_cap_frame < frame_idx:  # skip frames we don't sample
            cap.grab()
            current_cap_frame += 1
        ok, frame = cap.read()
        current_cap_frame += 1
        if not ok:
            continue
        frame = frame[:716]  # same crop as track_detect / resolve (todo: make dynamic)

        for i in by_frame[frame_idx]:
            x1, y1, x2, y2 = boxes[i].astype(int)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
            if x2 <= x1 or y2 <= y1:
                continue

            tid = int(canon[i])
            stats["robots sampled"] += 1
            color = get_alliance_color(frame[y1:y2, x1:x2])
            if color is None:
                stats["no red/blue found"] += 1
                continue
            color_votes[tid][color] += 1

            # cut the same strip the PARSeq training crops were cut with
            rw, rh = x2 - x1, y2 - y1
            pad_x = int(rw * 0.05)
            strip = frame[
                max(0, y1 + int(rh * 0.58)) : min(frame.shape[0], y2 + int(rh * 0.04)),
                max(0, x1 - pad_x) : min(frame.shape[1], x2 + pad_x),
            ]
            if strip.shape[1] < MIN_STRIP_W or strip.shape[0] < MIN_STRIP_H:
                stats["strip too small"] += 1
                continue
            gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
            blur = cv2.Laplacian(gray, cv2.CV_64F).var()
            blur_vals.append(blur)
            if blur < MIN_BLUR_VAR:
                stats["too blurry"] += 1
                if DEBUG_DIR:
                    cv2.imwrite(
                        f"{DEBUG_DIR}/blurry_{frame_idx}_r{tid}_{blur:.0f}.jpg", strip
                    )
                continue  # blurrier than anything the model was trained on

            pred, conf = ocr.predict_batch([strip])[0]
            stats["sent to PARSeq"] += 1
            if DEBUG_DIR:
                cv2.imwrite(
                    f"{DEBUG_DIR}/{frame_idx}_r{tid}_{pred or 'none'}_{conf:.2f}.jpg",
                    strip,
                )
            if pred:
                readings.append((frame_idx, tid, pred, conf))
    cap.release()
    print("funnel:", dict(stats))  # DEBUG
    if blur_vals:
        print(
            "blur variance p10/p50/p90:",
            np.percentile(blur_vals, [10, 50, 90]).round(1),
            "| gate:",
            MIN_BLUR_VAR,
        )

    # one alliance colour per robot (majority vote), so a single bad frame can't flip it
    track_color = {
        tid: votes.most_common(1)[0][0] for tid, votes in color_votes.items()
    }

    manager = TrackIdentityManager(red_teams, blue_teams)
    for tid, color in track_color.items():
        manager.record(sorted_frames[0], tid, color, "", 0.0)  # register robot + colour
    for frame_idx, tid, pred, conf in readings:
        manager.record(frame_idx, tid, track_color[tid], pred, conf)
    assignments = manager.solve_global()
    for tid in sorted(track_color):  # DEBUG
        rs = [(p, c) for _, t, p, c in readings if t == tid]
        ok_n = sum(
            manager._match_roster(p, c, track_color[tid]) is not None for p, c in rs
        )
        top = Counter(p for p, _ in rs).most_common(4)
        print(
            f"robot {tid} {track_color[tid]}: reads={len(rs)} matched roster={ok_n} top={top} -> {assignments.get(tid)}"
        )

    alliance = np.full(len(frames), np.nan, dtype=np.float32)
    team = np.full(len(frames), -1, dtype=np.int32)
    for tid, color in track_color.items():
        rows = canon == tid
        alliance[rows] = 0.0 if color == "red" else 1.0
        if tid in assignments:
            team[rows] = int(assignments[tid])

    np.savez_compressed(
        npz_path,
        **{k: data[k] for k in data.files if k not in ("alliance", "team")},
        alliance=alliance,
        team=team,
    )
    print("teams:", assignments)
    return assignments
