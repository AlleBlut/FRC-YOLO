from collections import defaultdict

import numpy as np

# Defaults chosen from the gaps in robot_data.npz (60 fps):
MAX_GAP = 100  # frames (1.7 s at 60 fps). Longer gaps are mostly robots out of view
MAX_SPEED = 25.0  # px/frame centre speed implied across the gap (robots stay < ~16)
EDGE_MARGIN = 0  # px: a box this close to the frame edge means the robot left the view
FRAME_SIZE = (1920, 716)  # (w, h) of the cropped frame used everywhere else
ADOPT_IOU = (
    0.5  # min IoU to hand an unconfirmed detection to a robot (real matches: 0.89-1.0)
)


def _touches_edge(box, frame_size, margin):
    w, h = frame_size
    x1, y1, x2, y2 = box
    return x1 <= margin or y1 <= margin or x2 >= w - margin or y2 >= h - margin


def _adopt_unassigned(frames, boxes, canon, min_iou):
    """Gives canonical ids to detections the tracker had not confirmed yet.

    OC-SORT emits tracker_id = -1 for a track's first frame(s), so those rows have
    canonical_id = -1 even though they are real detections of a robot. Walking back
    from each robot's first confirmed row, an unassigned row in the previous frame
    is adopted when its box overlaps the robot's last box (IoU >= min_iou); each
    row goes to one robot only. Returns the new canonical ids and the changed rows.
    """
    canon = canon.copy()
    chain = {}  # cid -> (frame, box) of the earliest row linked so far
    for cid in np.unique(canon[canon >= 0]):
        rows = np.where(canon == cid)[0]
        r = rows[np.argmin(frames[rows])]
        chain[int(cid)] = (int(frames[r]), boxes[r])

    free = defaultdict(list)
    for i in np.where(canon < 0)[0]:
        free[int(frames[i])].append(i)

    adopted = []
    for fr in sorted(free, reverse=True):
        robots = [
            c for c, (f0, _) in chain.items() if f0 == fr + 1
        ]  # chain reaches this frame
        if not robots:
            continue
        cand = np.array(free[fr])
        rb = np.stack([chain[c][1] for c in robots])
        cb = boxes[cand]
        ix1 = np.maximum(cb[:, None, 0], rb[None, :, 0])
        iy1 = np.maximum(cb[:, None, 1], rb[None, :, 1])
        ix2 = np.minimum(cb[:, None, 2], rb[None, :, 2])
        iy2 = np.minimum(cb[:, None, 3], rb[None, :, 3])
        inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
        area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
        iou = inter / (area(cb)[:, None] + area(rb)[None, :] - inter + 1e-9)
        used_rows, used_robots = set(), set()
        for ci, ri in sorted(
            np.ndindex(*iou.shape), key=lambda p: -iou[p]
        ):  # best pairs first
            if iou[ci, ri] < min_iou:
                break
            if ci in used_rows or ri in used_robots:
                continue
            used_rows.add(ci)
            used_robots.add(ri)
            row, cid = int(cand[ci]), robots[ri]
            canon[row] = cid
            chain[cid] = (fr, boxes[row])
            adopted.append(row)
    return canon, np.array(adopted, dtype=int)


def _print_report(report, span, skipped, added, adopted=0):
    total = len(report) * span
    seen = sum(r["seen"] for r in report.values())
    print(
        f"interpolation: +{added} rows, {adopted} unconfirmed detections assigned to robots | robot-frames covered "
        f"{seen / total:.1%} -> {(seen + added) / total:.1%} | skipped gaps: {dict(skipped)}"
    )
    for cid, r in sorted(report.items()):
        missing = span - r["seen"] - r["filled"]
        print(
            f"  robot {cid}: seen {r['seen']}/{span} | filled +{r['filled']} | "
            f"still missing {missing}: before first sighting {r['lead_in']}, "
            f"after last {r['lead_out']}, gaps > max_gap {r['gap too long']} "
            f"(longest {r['longest']}), left frame {r['left frame']}, too fast {r['too fast']}"
        )


def interpolate_robots(
    npz_path,
    max_gap=MAX_GAP,
    max_speed=MAX_SPEED,
    frame_size=FRAME_SIZE,
    edge_margin=EDGE_MARGIN,
    adopt_iou=ADOPT_IOU,
):
    """Fills short gaps in each robot's track by linearly interpolating its box.

    Run after stitch() / identify_teams() (needs canonical_id) and BEFORE
    detect_shooting() and any other analysis. Adds rows to the npz and a bool
    array `interpolated` (True for the added rows). Interpolated rows have
    conf=0, tracker_id=-1, clean=False, zero emb, is_shooting=False; everything
    else (cls, alliance, team, canonical_id) is copied from the robot's last
    real detection. A gap is only filled when:
        - it is at most `max_gap` frames long,
        - neither end of it touches the frame edge (the robot left the view),
        - the robot would not have to move faster than `max_speed` px/frame.
    Before filling gaps, detections the tracker had not confirmed yet (tracker_id -1,
    e.g. every robot on the first frame) are given their robot's canonical_id, and
    its alliance/team, when they line up with the robot's first confirmed box. This
    edits `canonical_id` of those rows in the npz.
    Re-running is safe: rows from a previous run are dropped first.

    Returns the number of rows added.
    """
    data = np.load(npz_path)
    arrays = {k: data[k] for k in data.files}
    n = len(arrays["frame"])

    if "interpolated" in arrays:  # drop the previous run's rows -> idempotent
        keep = ~arrays["interpolated"]
        arrays = {
            k: (v[keep] if v.ndim >= 1 and len(v) == n else v)
            for k, v in arrays.items()
            if k != "interpolated"
        }
        n = int(keep.sum())

    frames, boxes = arrays["frame"], arrays["box"]
    canon, adopted = _adopt_unassigned(frames, boxes, arrays["canonical_id"], adopt_iou)
    for i in adopted:  # carry the robot's alliance / team over to the adopted rows
        donor = np.where(arrays["canonical_id"] == canon[i])[0][0]
        for key in ("alliance", "team"):
            if key in arrays:
                arrays[key][i] = arrays[key][donor]
    arrays["canonical_id"] = canon

    src_rows, new_frames, new_boxes = [], [], []
    skipped = defaultdict(int)
    lo, hi = int(frames.min()), int(frames.max())
    span = hi - lo + 1
    report = {}  # per robot: where its missing frames are
    for cid in np.unique(canon[canon >= 0]):
        rows = np.where(canon == cid)[0]
        rows = rows[np.argsort(frames[rows], kind="stable")]
        _, first = np.unique(frames[rows], return_index=True)  # one row per frame
        rows = rows[first]
        f = frames[rows]
        r = report[int(cid)] = defaultdict(
            int, seen=len(f), lead_in=int(f[0]) - lo, lead_out=hi - int(f[-1])
        )

        for j in np.where(np.diff(f) > 1)[0]:
            a, b = rows[j], rows[j + 1]
            gap = int(f[j + 1] - f[j] - 1)
            if gap > max_gap:
                skipped["gap too long"] += 1
                r["gap too long"] += gap
                r["longest"] = max(r["longest"], gap)
                continue
            if _touches_edge(boxes[a], frame_size, edge_margin) or _touches_edge(
                boxes[b], frame_size, edge_margin
            ):
                skipped["robot left the frame"] += 1
                r["left frame"] += gap
                continue
            ca = (boxes[a, :2] + boxes[a, 2:]) / 2
            cb = (boxes[b, :2] + boxes[b, 2:]) / 2
            if np.hypot(*(cb - ca)) / (gap + 1) > max_speed:
                skipped["implausible speed"] += 1
                r["too fast"] += gap
                continue

            t = (np.arange(1, gap + 1) / (gap + 1))[:, None]
            new_boxes.append(boxes[a] + (boxes[b] - boxes[a]) * t)
            new_frames.append(np.arange(f[j] + 1, f[j + 1]))
            src_rows.append(np.full(gap, a))
            r["filled"] += gap

    if not src_rows:
        _print_report(report, span, skipped, 0, len(adopted))
        if len(adopted):
            np.savez_compressed(npz_path, **arrays)
        return 0
    src = np.concatenate(src_rows)
    m = len(src)

    added = {k: v[src].copy() for k, v in arrays.items() if v.ndim >= 1 and len(v) == n}
    added["frame"] = np.concatenate(new_frames).astype(arrays["frame"].dtype)
    added["box"] = np.concatenate(new_boxes).astype(arrays["box"].dtype)
    for key, value in (
        ("conf", 0.0),
        ("tracker_id", -1),
        ("clean", False),
        ("emb", 0),
        ("is_shooting", False),
    ):
        if key in added:
            added[key][...] = value

    out = {}
    for k, v in arrays.items():
        out[k] = np.concatenate([v, added[k]]) if k in added else v
    out["interpolated"] = np.r_[np.zeros(n, bool), np.ones(m, bool)]

    order = np.argsort(out["frame"], kind="stable")  # keep rows sorted by frame
    out = {
        k: (v[order] if v.ndim >= 1 and len(v) == n + m else v) for k, v in out.items()
    }
    np.savez_compressed(npz_path, **out)

    _print_report(report, span, skipped, m, len(adopted))
    return m
