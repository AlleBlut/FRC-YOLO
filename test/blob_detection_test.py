import os
import sys
from collections import deque

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

VIDEO_PATH = "/Users/itouch/Documents/FRC-YOLO-1/unannotated_vids/Einstein Final Tiebreaker - FIRST Championship - FIRST Robotics Competition_j8wz5vw5XfE.mp4"
OUTPUT_PATH = os.path.join("outputs", "test_blob.mp4")
START_FRAME = 300
END_FRAME = 700

# Blob / Watershed Settings (tuned to avoid watershed explosions)
MIN_PEAK_DISTANCE = 8
PEAK_THRESHOLD_RATIO = 0.4
LOWER_HSV = (20, 50, 20)
UPPER_HSV = (70, 255, 255)
MORPH_KERNEL_SIZE = 3
MIN_CONTOUR_AREA = 150
MAX_CONTOUR_AREA = 800
MIN_CIRCULARITY = 0.25

# Tracker Settings
MAX_MATCH_DISTANCE = 65.0
MAX_AGE = 8
MIN_HITS = 2
TRAIL_LENGTH = 15


def _id_color(track_id):
    if track_id not in _COLOR_CACHE:
        rng = np.random.default_rng(track_id * 977)
        _COLOR_CACHE[track_id] = tuple(int(c) for c in rng.integers(80, 255, size=3))
    return _COLOR_CACHE[track_id]


def _create_video_writer(output_path, fps, width, height):
    """Creates a macOS-safe H.264 writer, falling back to MJPG .avi if needed."""
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # Try macOS hardware H.264 first (plays cleanly in QuickTime & browsers)
    for fourcc_str in ("avc1", "H264", "mp4v"):
        writer = cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc(*fourcc_str),
            fps,
            (width, height),
        )
        if writer.isOpened():
            return writer, output_path
        writer.release()

    # Guaranteed fallback: MJPG inside .avi
    avi_path = os.path.splitext(output_path)[0] + ".avi"
    writer = cv2.VideoWriter(
        avi_path,
        cv2.VideoWriter_fourcc(*"MJPG"),
        fps,
        (width, height),
    )
    if writer.isOpened():
        return writer, avi_path

    raise OSError(f"Could not initialize any VideoWriter for: {output_path}")


class BlobTrack:
    def __init__(self, track_id, x, y, area):
        self.id = track_id
        self.area = area
        self.hits = 1
        self.time_since_update = 0
        self.history = deque(maxlen=TRAIL_LENGTH)
        self.history.append((int(x), int(y)))

        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.transitionMatrix = np.array(
            [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]],
            dtype=np.float32,
        )
        self.kf.measurementMatrix = np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0]],
            dtype=np.float32,
        )
        self.kf.processNoiseCov = np.diag([4.0, 4.0, 15.0, 15.0]).astype(np.float32)
        self.kf.measurementNoiseCov = np.diag([6.0, 6.0]).astype(np.float32)
        self.kf.errorCovPost = np.eye(4, dtype=np.float32) * 50.0
        self.kf.statePost = np.array([[x], [y], [0.0], [0.0]], dtype=np.float32)

    def predict(self):
        pred = (
            self.kf.predict()
        )  # uses measurement matrix to make a predict about position. Asssumes velocities stay same. Also increases
        self.time_since_update += 1  # increase missed* time
        return float(pred[0, 0]), float(pred[1, 0])

    def update(self, x, y, area):
        measurement = np.array([[np.float32(x)], [np.float32(y)]])
        est = self.kf.correct(measurement)

        self.area = area
        self.hits += 1
        self.time_since_update = 0
        self.history.append((int(est[0, 0]), int(est[1, 0])))

    @property
    def position(self):
        return float(self.kf.statePost[0, 0]), float(
            self.kf.statePost[1, 0]
        )  # returns the current state post


class MultiBlobTracker:
    def __init__(
        self, max_distance=MAX_MATCH_DISTANCE, max_age=MAX_AGE, min_hits=MIN_HITS
    ):
        self.max_distance = max_distance
        self.max_age = max_age
        self.min_hits = min_hits
        self.tracks = []
        self.next_id = 1

    def update(self, detections):
        predicted_positions = [track.predict() for track in self.tracks]
        matched_det_indices = set()

        if self.tracks and detections:
            preds = np.array(predicted_positions, dtype=np.float32)
            dets = np.array([(d[0], d[1]) for d in detections], dtype=np.float32)
            cost_matrix = np.linalg.norm(preds[:, None, :] - dets[None, :, :], axis=2)

            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            for t_idx, d_idx in zip(row_ind, col_ind):
                if cost_matrix[t_idx, d_idx] <= self.max_distance:
                    dx, dy, area = detections[d_idx]
                    self.tracks[t_idx].update(dx, dy, area)
                    matched_det_indices.add(d_idx)

        for d_idx, (dx, dy, area) in enumerate(detections):
            if d_idx not in matched_det_indices:
                self.tracks.append(BlobTrack(self.next_id, dx, dy, area))
                self.next_id += 1

        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]
        return [t for t in self.tracks if t.hits >= self.min_hits]


def _component_contours(frame, component_mask):
    padded_mask = cv2.copyMakeBorder(
        component_mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0
    )  # pads the outside black
    distance = cv2.distanceTransform(padded_mask, cv2.DIST_L2, 5)  #
    peak_floor = distance.max() * PEAK_THRESHOLD_RATIO
    dilated_distance = cv2.dilate(distance, np.ones((3, 3), np.uint8))
    local_maxima = (distance >= dilated_distance - 1e-6) & (distance >= peak_floor)
    local_maxima &= padded_mask > 0

    peak_count, peak_labels = cv2.connectedComponents(local_maxima.astype(np.uint8))
    if peak_count <= 2:  # 0 is background, 1 means only a single peak
        contours, _ = cv2.findContours(
            component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        return contours

    peaks = []
    for peak_label in range(1, peak_count):
        ys, xs = np.where(peak_labels == peak_label)
        if len(xs) == 0:
            continue
        strongest = np.argmax(distance[ys, xs])
        peaks.append(
            (
                int(xs[strongest]),
                int(ys[strongest]),
                float(distance[ys[strongest], xs[strongest]]),
                peak_labels == peak_label,
            )
        )

    peaks.sort(key=lambda p: p[2], reverse=True)
    separated_peaks = []
    for peak in peaks:
        if all(
            np.hypot(peak[0] - chosen[0], peak[1] - chosen[1]) >= MIN_PEAK_DISTANCE
            for chosen in separated_peaks
        ):
            separated_peaks.append(peak)
        if len(separated_peaks) >= 8:  # Cap peaks per cluster so watershed stays fast
            break

    if len(separated_peaks) < 2:
        contours, _ = cv2.findContours(
            component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        return contours

    markers = np.ones(padded_mask.shape, dtype=np.int32)
    markers[padded_mask > 0] = 0
    for marker_id, peak in enumerate(separated_peaks, start=2):
        markers[peak[3]] = marker_id

    padded_frame = cv2.copyMakeBorder(frame, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
    watershed_labels = cv2.watershed(padded_frame, markers)
    split_contours = []
    for marker_id in range(2, len(separated_peaks) + 2):
        segment = np.uint8((watershed_labels == marker_id) & (padded_mask > 0)) * 255
        segment = segment[1:-1, 1:-1]
        contours, _ = cv2.findContours(
            segment, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        split_contours.extend(contours)

    return split_contours


def yellow_candidates(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, LOWER_HSV, UPPER_HSV)
    kernel = np.ones((MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    candidates = []
    max_cluster_area = MAX_CONTOUR_AREA * 6

    for component_id in range(1, component_count):
        x, y, width, height, comp_area = stats[component_id]

        # Fast reject: skip tiny speckles and huge background banners/robots BEFORE watershed
        if comp_area < MIN_CONTOUR_AREA or comp_area > max_cluster_area:
            continue
        if width > 250 or height > 250:
            continue

        component_mask = (
            np.uint8(labels[y : y + height, x : x + width] == component_id) * 255
        )
        component_frame = frame[y : y + height, x : x + width]
        contours = _component_contours(component_frame, component_mask)

        for contour in contours:
            area = cv2.contourArea(contour)
            if not (MIN_CONTOUR_AREA <= area <= MAX_CONTOUR_AREA):
                continue
            perimeter = cv2.arcLength(contour, True)
            circularity = 4 * np.pi * area / (perimeter * perimeter + 1e-6)
            if circularity < MIN_CIRCULARITY:
                continue
            (center_x, center_y), _ = cv2.minEnclosingCircle(contour)
            candidates.append((center_x + x, center_y + y, area))
    return candidates


def run_detection_video(video_path=VIDEO_PATH, output_path=OUTPUT_PATH):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise OSError(f"Could not open video: {video_path}")

    writer = None
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(
                f"Could not determine a valid frame rate for: {video_path}"
            )
        if not 0 <= START_FRAME <= END_FRAME < frame_count:
            raise ValueError(
                f"Requested frames {START_FRAME}-{END_FRAME}; video has {frame_count} frames"
            )

        cap.set(cv2.CAP_PROP_POS_FRAMES, START_FRAME)
        ok, frame = cap.read()
        if not ok:
            raise OSError(f"Could not read video frame {START_FRAME}")

        height, width = frame.shape[:2]
        writer, actual_output_path = _create_video_writer(
            output_path, fps, width, height
        )
        tracker = MultiBlobTracker()

        for frame_index in range(START_FRAME, END_FRAME + 1):
            if frame_index > START_FRAME:
                ok, frame = cap.read()
                if not ok:
                    raise OSError(f"Could not read video frame {frame_index}")

            detections = yellow_candidates(frame)
            active_tracks = tracker.update(detections)

            for track in active_tracks:
                x, y = track.position
                color = _id_color(track.id)
                radius = max(5, int(np.sqrt(track.area / np.pi)))

                pts = list(track.history)
                for i in range(1, len(pts)):
                    cv2.line(frame, pts[i - 1], pts[i], color, 2)

                thickness = 2 if track.time_since_update == 0 else 1
                cv2.circle(frame, (int(x), int(y)), radius, color, thickness)
                cv2.putText(
                    frame,
                    f"#{track.id}",
                    (int(x) + radius + 3, int(y) + 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2,
                )

            cv2.putText(
                frame,
                f"Frame {frame_index} | Detections: {len(detections)} | Tracked: {len(active_tracks)}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )
            writer.write(frame)

            processed = frame_index - START_FRAME + 1
            if processed % 100 == 0 or frame_index == END_FRAME:
                print(f"Processing frames: {processed}/{END_FRAME - START_FRAME + 1}")

        print(f"Saved tracked video: {actual_output_path}")
    finally:
        cap.release()
        if writer is not None:
            writer.release()


if __name__ == "__main__":
    input_video = sys.argv[1] if len(sys.argv) > 1 else VIDEO_PATH
    output_video = sys.argv[2] if len(sys.argv) > 2 else OUTPUT_PATH
    run_detection_video(input_video, output_video)
