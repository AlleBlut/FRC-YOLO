from collections import defaultdict

import numpy as np

MAX_GAP = 100  # frames (1.7 s at 60 fps). Longer gaps are mostly robots out of view
MAX_SPEED = 25.0  # px/frame centre speed implied across the gap (robots stay < ~16)
EDGE_MARGIN = 0  # px: a box this close to an edge counts as touching it
# The bottom of the cropped frame (row 716) is where the crop cuts the field, not where
# a robot leaves it: robots parked there have a clipped box the whole match.
EDGE_SIDES = ("left", "right", "top")
FRAME_SIZE = (1920, 716)  # (w, h) of the cropped frame used everywhere else
VELOCITY_POINTS = 6  # real detections used on each side of a gap to estimate its velocity
VELOCITY_WINDOW = 12  # ...but only those within this many frames of the gap
# VELOCITY_POINTS = 0 gives plain linear interpolation.


def _touches_edge(boxes, frame_size, margin, sides):
    w, h = frame_size
    hit = np.zeros(len(boxes), bool)
    if "left" in sides:
        hit |= boxes[:, 0] <= margin
    if "top" in sides:
        hit |= boxes[:, 1] <= margin
    if "right" in sides:
        hit |= boxes[:, 2] >= w - margin
    if "bottom" in sides:
        hit |= boxes[:, 3] >= h - margin
    return hit


def _end_velocity(P, f, c, J, direction, n_points, window):
    """Least-squares velocity (per frame) of [cx, cy, w, h] from the real detections
    right before (direction=-1, ending at row J) or right after (direction=+1,
    starting at row J+1) each gap. NaN where fewer than 2 detections are close enough."""
    N, G = len(f), len(J)
    anchor = J if direction < 0 else J + 1
    off = np.arange(n_points)[None, :] * direction
    idx = anchor[:, None] + off  # (G, V)
    inside = (idx >= 0) & (idx < N)
    idx = np.clip(idx, 0, N - 1)
    ok = inside & (c[idx] == c[anchor][:, None]) & (np.abs(f[idx] - f[anchor][:, None]) <= window)
    t = f[idx].astype(float)
    n = ok.sum(1)
    tm = (ok * t).sum(1) / np.maximum(n, 1)
    dt = np.where(ok, t - tm[:, None], 0.0)
    den = (dt**2).sum(1)
    vel = np.full((G, 4), np.nan)
    good = (n >= 2) & (den > 0)
    for d in range(4):
        y = P[idx, d]
        ym = (ok * y).sum(1) / np.maximum(n, 1)
        num = (dt * np.where(ok, y - ym[:, None], 0.0)).sum(1)
        vel[good, d] = num[good] / den[good]
    return vel


def _print_report(report, span, skipped, added):
    total = len(report) * span
    seen = sum(r["seen"] for r in report.values())
    print(
        f"interpolation: +{added} rows | robot-frames covered "
        f"{seen / total:.1%} -> {(seen + added) / total:.1%} | skipped gaps: {dict(skipped)}"
    )
    for cid, r in sorted(report.items()):
        missing = span - r["seen"] - r["filled"]
        print(
            f"  robot {cid}: seen {r['seen']}/{span} | filled +{r['filled']} | "
            f"still missing {missing}: before first sighting {r['lead_in']}, "
            f"after last {r['lead_out']}, gaps > max_gap {r['gap too long']} "
            f"(longest {r['longest']}), at frame edge {r['left frame']}, too fast {r['too fast']}"
        )


def interpolate_robots(
    npz_path,
    max_gap=MAX_GAP,
    max_speed=MAX_SPEED,
    frame_size=FRAME_SIZE,
    edge_margin=EDGE_MARGIN,
    edge_sides=EDGE_SIDES,
    velocity_points=VELOCITY_POINTS,
    velocity_window=VELOCITY_WINDOW,
):
    """Fills gaps in each robot's track by interpolating its box between real detections.

    Run after stitch() / identify_teams() (needs canonical_id) and BEFORE
    detect_shooting() and any other analysis. Rows with canonical_id -1 are ignored.

    All rows are sorted once by (canonical_id, frame) and every pair of consecutive
    detections of the same canonical id with frames missing in between is checked at
    the same time (no frame-by-frame or robot-by-robot walk). A gap is filled when:
        - it is at most `max_gap` frames long,
        - neither end touches one of `edge_sides` of the frame (the robot left the view),
        - the robot would not have to move faster than `max_speed` px/frame.
    Filled boxes follow a cubic Hermite curve whose end velocities come from the
    `velocity_points` real detections next to the gap (so a moving robot keeps its
    momentum). On held-out real detections this cut the centre error at 40 frames from
    9.6 to 5.1 px and at 80 frames from 22.8 to 12.5 px compared with a straight line,
    and was the same for short gaps. velocity_points=0 gives the straight line.

    Adds the rows to the npz plus a bool array `interpolated` (True for added rows).
    Added rows have conf=0, tracker_id=-1, clean=False, zero emb, is_shooting=False; the
    other fields (cls, alliance, team, canonical_id) are copied from the robot's last
    real detection before the gap. Re-running is safe: rows from a previous run are
    dropped first. Returns the number of rows added.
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

    frames, boxes, canon = arrays["frame"], arrays["box"], arrays["canonical_id"]
    lo, hi = int(frames.min()), int(frames.max())
    span = hi - lo + 1

    # ---- one global pass: sort by (canonical id, frame), skip canonical id -1 ----
    rows = np.where(canon >= 0)[0]
    rows = rows[np.lexsort((frames[rows], canon[rows]))]
    c, f = canon[rows], frames[rows].astype(np.int64)
    first = np.r_[True, (c[1:] != c[:-1]) | (f[1:] != f[:-1])]  # one row per (robot, frame)
    rows, c, f = rows[first], c[first], f[first]
    b = boxes[rows].astype(np.float64)
    P = np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1)

    report = {}
    for cid in np.unique(c):
        fr = f[c == cid]
        report[int(cid)] = defaultdict(
            int, seen=len(fr), lead_in=int(fr[0]) - lo, lead_out=hi - int(fr[-1])
        )

    # ---- every gap between consecutive detections of the same robot, checked at once ----
    J = np.where((c[1:] == c[:-1]) & (f[1:] - f[:-1] > 1))[0]  # pair (J, J+1)
    gap = f[J + 1] - f[J] - 1
    too_long = gap > max_gap
    at_edge = _touches_edge(b[J], frame_size, edge_margin, edge_sides) | _touches_edge(
        b[J + 1], frame_size, edge_margin, edge_sides
    )
    too_fast = np.hypot(*(P[J + 1, :2] - P[J, :2]).T) / (gap + 1) > max_speed
    reason = np.where(too_long, 1, np.where(at_edge, 2, np.where(too_fast, 3, 0)))
    names = {1: "gap too long", 2: "robot at frame edge", 3: "implausible speed"}
    key = {1: "gap too long", 2: "left frame", 3: "too fast"}
    skipped = defaultdict(int)
    for code in (1, 2, 3):
        sel = reason == code
        if sel.any():
            skipped[names[code]] = int(sel.sum())
        for cid in np.unique(c[J[sel]]):
            m = sel & (c[J] == cid)
            report[int(cid)][key[code]] += int(gap[m].sum())
            if code == 1:
                report[int(cid)]["longest"] = int(gap[m].max())

    ok = reason == 0
    J, gap = J[ok], gap[ok]
    for cid in np.unique(c[J]):
        report[int(cid)]["filled"] = int(gap[c[J] == cid].sum())

    if len(J) == 0:
        _print_report(report, span, skipped, 0)
        return 0

    # ---- Hermite curves for all passing gaps at once ----
    T = (gap + 1).astype(float)
    p0, p1 = P[J], P[J + 1]
    secant = (p1 - p0) / T[:, None]
    if velocity_points >= 2:
        v0 = _end_velocity(P, f, c, J, -1, velocity_points, velocity_window)
        v1 = _end_velocity(P, f, c, J, +1, velocity_points, velocity_window)
        v0 = np.where(np.isnan(v0), secant, v0)  # too few nearby detections -> straight line
        v1 = np.where(np.isnan(v1), secant, v1)
        v0, v1 = np.clip(v0, -max_speed, max_speed), np.clip(v1, -max_speed, max_speed)
    else:
        v0 = v1 = secant

    gid = np.repeat(np.arange(len(J)), gap)
    k = np.arange(len(gid)) - np.repeat(np.cumsum(gap) - gap, gap) + 1  # 1..gap within each gap
    s = (k / T[gid])[:, None]
    h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
    Q = h00 * p0[gid] + h10 * T[gid, None] * v0[gid] + h01 * p1[gid] + h11 * T[gid, None] * v1[gid]
    wh = np.maximum(Q[:, 2:], 1.0)
    new_boxes = np.stack(
        [Q[:, 0] - wh[:, 0] / 2, Q[:, 1] - wh[:, 1] / 2, Q[:, 0] + wh[:, 0] / 2, Q[:, 1] + wh[:, 1] / 2], 1
    )
    new_boxes[:, [0, 2]] = np.clip(new_boxes[:, [0, 2]], 0, frame_size[0])
    new_boxes[:, [1, 3]] = np.clip(new_boxes[:, [1, 3]], 0, frame_size[1])
    new_frames = f[J][gid] + k
    src = rows[J][gid]  # real detection before the gap: its fields are copied
    m = len(src)

    added = {key_: v[src].copy() for key_, v in arrays.items() if v.ndim >= 1 and len(v) == n}
    added["frame"] = new_frames.astype(arrays["frame"].dtype)
    added["box"] = new_boxes.astype(arrays["box"].dtype)
    for key_, value in (
        ("conf", 0.0),
        ("tracker_id", -1),
        ("clean", False),
        ("emb", 0),
        ("is_shooting", False),
    ):
        if key_ in added:
            added[key_][...] = value

    out = {}
    for key_, v in arrays.items():
        out[key_] = np.concatenate([v, added[key_]]) if key_ in added else v
    out["interpolated"] = np.r_[np.zeros(n, bool), np.ones(m, bool)]

    order = np.argsort(out["frame"], kind="stable")  # keep rows sorted by frame
    out = {key_: (v[order] if v.ndim >= 1 and len(v) == n + m else v) for key_, v in out.items()}
    np.savez_compressed(npz_path, **out)

    _print_report(report, span, skipped, m)
    return m