import os
import sys
from collections import deque
import warnings


import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
)
import src.utils as utils
from src.config import (
    VIDEO_PATH,
    DEFAULT_FPS,
    START_FRAME_COUNT,
    END_FRAME_COUNT,
    LOWER_HSV,
    UPPER_HSV,
    MORPH_KERNEL_SIZE,
    PEAK_THRESHOLD_RATIO,
    MIN_PEAK_DISTANCE,
    MIN_CONTOUR_AREA,
    MAX_CONTOUR_AREA,
    MIN_CIRCULARITY,
    MAX_MATCH_DISTANCE,
    MAX_AGE,
    MIN_HITS,
    TRAIL_LENGTH,
    MAX_WIDTH,
    MAX_HEIGHT,
    MIN_SPEED,
    MAX_SPEED,
)

OUTPUT_PATH = os.path.join("outputs", "test_blob.mp4")


# TODO ask ai to check comments validity

_COLOR_CACHE = {}


def _id_color(track_id):  # assigns random unique color to each id
    if track_id not in _COLOR_CACHE:
        rng = np.random.default_rng(track_id * 977)
        _COLOR_CACHE[track_id] = tuple(int(c) for c in rng.integers(80, 255, size=3))
    return _COLOR_CACHE[track_id]


class BlobTrack:
    # the tracker instantiated for each blob. Upon initiation sets Kalman filter weights. Has predict and update functions to calculate tracking and position to return the results
    def __init__(self, track_id, x, y, area):
        self.id = track_id  # permanent unique id
        self.area = area  # last known area
        self.hits = 1  # how many frames it has been matched to a real detection
        self.time_since_update = 0  # how many frames have passed without
        self.history = deque(
            maxlen=TRAIL_LENGTH
        )  # a list with a set length, adding elements when the list is already full deletes the oldest element
        self.history.append((int(x), int(y)))  # append first coordinates to history

        self.kf = cv2.KalmanFilter(
            4, 2
        )  # 4 state variables and 2 measurement variables.
        # measurement variable is what the detector measures [x,y]
        # state variables are the things that are tracked by the tracker [x,y, vx,vy]
        self.kf.transitionMatrix = np.array(
            [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]],
            dtype=np.float32,
        )
        # new  x is x+vx since the time interval is 1. First one gives x + vx = x current
        # new  y is y+vy since the time interval is 1. Second one gives y + vy = y current
        # assumes velocity stays the same for vx and vy
        self.kf.measurementMatrix = np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0]],
            dtype=np.float32,
        )  # used for measurement variables
        self.kf.processNoiseCov = np.diag([4.0, 4.0, 15.0, 15.0]).astype(
            np.float32
        )  # how unpredictable -tracking- are x,y,vx,vy. Lower is more strict(predictable), higher is flexible.
        # Velocity can change more unexpectedly compared to position usually.
        self.kf.measurementNoiseCov = np.diag([6.0, 6.0]).astype(
            np.float32
        )  # how unpredictable measurements are
        # compared to process noise cov to decide on whether it stickts to the detection or tracking result
        self.kf.errorCovPost = (
            np.eye(4, dtype=np.float32) * 50.0
        )  # calculates current confidence of the tracker
        self.kf.statePost = np.array(
            [[x], [y], [0.0], [0.0]], dtype=np.float32
        )  # the current best guess. In the first frame it's velocities are unknown so we assign 0

    def predict(self):
        pred = (
            self.kf.predict()
        )  # uses measurement matrix to make a predict about position. Asssumes velocities stay same. Also increases
        self.time_since_update += (
            1  # increment missed*(no detections, only prediction) time
        )
        return float(pred[0, 0]), float(
            pred[1, 0]
        )  # outputs x and y (statepost is a 2d (4,1) matrix)

    def update(self, x, y, area):
        measurement = np.array(
            [[np.float32(x)], [np.float32(y)]]
        )  # measurement variables in 2d (2,1) matrix
        est = self.kf.correct(measurement)
        # compares detected measurement to what the prediction was to update it's state variables
        # blends both of them together with Kalman Gain to get the estimated result that will be used
        # shrinks internal uncertainty because a real detection was found

        self.area = area  # update area
        self.hits += (
            1  # increments how many hits(matches with real detections) the track had
        )
        self.time_since_update = 0  # resets time since last update
        self.history.append(
            (int(est[0, 0]), int(est[1, 0]))
        )  # extracts and appends the smoothed results to the history

    @property
    def position(self):
        return float(self.kf.statePost[0, 0]), float(
            self.kf.statePost[1, 0]
        )  # returns the current state post

    @property
    def velocity(self):
        vx = float(self.kf.statePost[2, 0])  # get vx from Kalman filter results
        vy = float(self.kf.statePost[3, 0])  # get vy
        speed = np.hypot(vx, vy)
        return vx, vy, speed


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
        predicted_positions = [
            track.predict() for track in self.tracks
        ]  # TODO check if the comment is true
        # assings predicted xy positions in tracker id order since nothing resets or reorders this or self.tracks
        matched_det_indices = set()

        if (
            self.tracks and detections
        ):  # if there are any detections in self tracks(which is made up of blob trackers) first update them
            preds = np.array(
                predicted_positions, dtype=np.float32
            )  # turn predictions of all tracks into a numpy array
            dets = np.array(
                [(d[0], d[1]) for d in detections], dtype=np.float32
            )  # turn all detections into a numpy array
            cost_matrix = np.linalg.norm(
                preds[:, None, :] - dets[None, :, :], axis=2
            )  # reshapes arrays to be subtractable
            # if preds has shape (N,D) and dets has shape (M,D) they will be turned into (N,1,D) and (1,M,D).
            # 1s allow the subtraction to work properly, making sure the sizes of the matrixes are equal
            # The resulting shape is (N,M,D) by N represents which prediction and M represents which detection was compared and D is the difference of their coordinates.
            # The euclidean distance is later calculated

            row_ind, col_ind = linear_sum_assignment(
                cost_matrix
            )  # solve the cost matrix
            # the columns in the cost matrix are made up of detections and rows of tracks
            # therefore col_ind is an array consisting of indices of detections that corresponds to the match. So if col_ind is [0,2,5,3,1,4] they correspond to the 0th 2nd 5th ... detections
            # so col_ind[0] can be used to look up that match inside detections.

            for t_idx, d_idx in zip(
                row_ind, col_ind
            ):  # go through each match one by one
                if (
                    cost_matrix[t_idx, d_idx] <= self.max_distance
                ):  # get the cost and compare to self.max_dist
                    dx, dy, area = detections[
                        d_idx
                    ]  # pull the data from the matching detection
                    self.tracks[t_idx].update(
                        dx, dy, area
                    )  # update track according to the detection
                    matched_det_indices.add(
                        d_idx
                    )  # this marks the detection as taken, a new track wont be created for it

        for d_idx, (dx, dy, area) in enumerate(detections):
            # d_idx is the index of the detection, each detection has x,y and area info which is mapped to dx dy area
            if (
                d_idx not in matched_det_indices
            ):  # if there isnt a track with the indices
                self.tracks.append(
                    BlobTrack(self.next_id, dx, dy, area)
                )  # initiate new blob tracker
                self.next_id += 1  # next id is the next tracker id that will be used to initiate a blob tracker

        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]
        valid_tracks = [t for t in self.tracks if t.hits >= self.min_hits]
        return [t for t in valid_tracks if MIN_SPEED <= t.velocity[2] <= MAX_SPEED]
        # check for parameters and return the tracks as a list


def _create_video_writer(output_path, fps, width, height):
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # try avc1 H264 mp4v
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

    # fallback with avi and mjpg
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


def _component_contours(frame, component_mask):
    padded_mask = cv2.copyMakeBorder(
        component_mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0
    )  # adds black padding to the border
    distance = cv2.distanceTransform(
        padded_mask, cv2.DIST_L2, 5
    )  # Calculates the euclidean distance using a 5x5 grid for accuracy and speed
    peak_floor = (
        distance.max() * PEAK_THRESHOLD_RATIO
    )  # decides on a min limit for something to be considered a peak. Distance max is the global maximum
    dilated_distance = cv2.dilate(distance, np.ones((3, 3), np.uint8))
    local_maxima = (distance >= dilated_distance - 1e-6) & (
        distance >= peak_floor
    )  # calculates the local maxima by
    # first making sure distances are the local highest
    # second makes sure it's above the peak floor threshold filtering out noise
    local_maxima &= padded_mask > 0  # filter out background
    peak_count, peak_labels = cv2.connectedComponents(local_maxima.astype(np.uint8))
    if peak_count <= 2:
        contours, _ = cv2.findContours(
            component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        return contours
    peaks = []
    for peak_label in range(1, peak_count):
        ys, xs = np.where(
            peak_labels == peak_label
        )  # ys is the row xs is the column indices of where the peak label for this iteration is.
        if len(xs) == 0:  # if nothing matches it
            continue
        strongest = np.argmax(distance[ys, xs])
        peaks.append(
            (
                int(xs[strongest]),  # strongest column index
                int(ys[strongest]),  # strongest row index
                float(
                    distance[ys[strongest], xs[strongest]]
                ),  # grab strongest distance
                peak_labels == peak_label,  # boolean mask of where the peak is
            )
        )

    peaks.sort(
        key=lambda p: p[2], reverse=True
    )  # sorts the peaks according to the second value(distance). Reverse= True means it is in descending order
    separated_peaks = []
    for peak in peaks:
        if all(
            np.hypot(peak[0] - chosen[0], peak[1] - chosen[1]) >= MIN_PEAK_DISTANCE
            for chosen in separated_peaks
        ):  # NMS, checks that the distance of the peak in this iteration is at least MIN_PEAK_DISTANCE away from any already chosen peak
            separated_peaks.append(peak)
        if len(separated_peaks) >= 8:  # Cap peaks per cluster so watershed stays fast
            break

    if (
        len(separated_peaks) < 2
    ):  # if the number of selected peaks is less than 2 directly find contours and return
        contours, _ = cv2.findContours(
            component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        return contours

    markers = np.ones(
        padded_mask.shape, dtype=np.int32
    )  # marks everything as definite background initially for watershed
    markers[padded_mask > 0] = (
        0  # marks the whole foreground as unknown zone for watershed
    )
    for marker_id, peak in enumerate(
        separated_peaks, start=2
    ):  # loops through selected peaks giving first peak id 2 and incrementing by 1
        markers[peak[3]] = marker_id  # assigns marker ids

    padded_frame = cv2.copyMakeBorder(frame, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
    watershed_labels = cv2.watershed(padded_frame, markers)  # run watershed
    split_contours = []
    for marker_id in range(2, len(separated_peaks) + 2):
        segment = np.uint8((watershed_labels == marker_id) & (padded_mask > 0)) * 255
        segment = segment[1:-1, 1:-1]  # removes the padding
        contours, _ = cv2.findContours(
            segment, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        split_contours.extend(contours)

    return split_contours


def yellow_candidates(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)  # convert to hsv space for mask
    mask = cv2.inRange(
        hsv, LOWER_HSV, UPPER_HSV
    )  # create mask by using lower and upper hsv limits - essentially only sees yellow
    kernel = np.ones((MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE), np.uint8)
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, kernel
    )  # gets rid of small positive(between lower and higher hsv range) noise without changing the main shape

    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )  # extracts blobs from the mask (if two white regions are not connected to each other they count as seperate blobs)
    # connectivity 8 includes diagonals, 4 doesnt
    # component count gives including the background how many blobs are detected
    # labels gives which id each pixel belongs to, 0 for bg.
    # stats is an array with shape (component_count, 5). left, top, width, height, area is stored.
    # _ is normally the center of mass coordinates

    candidates = []
    max_cluster_area = MAX_CONTOUR_AREA * 6  # ???? TODO why?

    for component_id in range(1, component_count):  # skips 0 (bg)

        left, top, width, height, comp_area = stats[component_id]
        if comp_area < MIN_CONTOUR_AREA or comp_area > max_cluster_area:
            continue
        if width > MAX_WIDTH or height > MAX_HEIGHT:
            continue

        component_mask = (
            np.uint8(labels[top : top + height, left : left + width] == component_id)
            * 255
        )  # in the rectangular area (from top left to bottom right) creates a mask where 255 represents pixels that are part of the component
        component_frame = frame[
            top : top + height, left : left + width
        ]  # crop the frame to the rectangular area
        contours = _component_contours(
            component_frame, component_mask
        )  # calculate the contours

        for contour in contours:
            area = cv2.contourArea(contour)
            if not (MIN_CONTOUR_AREA <= area <= MAX_CONTOUR_AREA):  # check for area
                continue
            perimeter = cv2.arcLength(contour, True)
            circularity = (
                4 * np.pi * area / (perimeter * perimeter + 1e-6)
            )  # if completely circular gives 4 pi * pi* r^2 / 2* pi *r*2*pi*r + fudge factor = 1
            if circularity < MIN_CIRCULARITY:
                continue
            (center_x, center_y), _ = cv2.minEnclosingCircle(contour)
            candidates.append((center_x + left, center_y + top, area))
    return candidates


def run_detection_npz(
    video_path=VIDEO_PATH,
    output_path="outputs/detections/gamepiece_data.npz",
):

    cap = cv2.VideoCapture(video_path)  # initiate capture obj
    if not cap.isOpened():  # if the cap obj doesnt open raise error
        raise OSError(f"Couldn't open video {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not np.isfinite(fps) or fps <= 0:
            fps = DEFAULT_FPS  # default to default fps
            warnings.warn(
                f"Could not determine valid frame rate for {video_path}. Defaulting to {DEFAULT_FPS}",
                RuntimeWarning,
            )
        if (
            not 0 <= START_FRAME_COUNT <= END_FRAME_COUNT < frame_count
        ):  # if start,end and total frame counts dont match
            raise ValueError(
                f"Requested frame interval {START_FRAME_COUNT}-{END_FRAME_COUNT}, total frame count {frame_count}"
            )
        recorder = utils.GamepieceRecorder(fps)

        cap.set(cv2.CAP_PROP_POS_FRAMES, START_FRAME_COUNT)
        tracker = MultiBlobTracker()

        for frame_index in range(START_FRAME_COUNT, END_FRAME_COUNT + 1):
            ok, frame = cap.read()
            if not ok:
                raise OSError(f"Could not read frame at {frame_index}")
            frame = frame[:716]
            detections = yellow_candidates(frame)
            active_tracks = tracker.update(detections)

            for track in active_tracks:
                vx, vy, speed = track.velocity
                recorder.add(
                    frame_idx=frame_index,
                    gp_track_id=track.id,
                    pos=track.position,
                    velocity=(vx, vy),
                    speed=speed,
                )
        recorder.save(output_path)
    finally:
        cap.release()


def run_detection_video(video_path=VIDEO_PATH, output_path=OUTPUT_PATH):
    cap = cv2.VideoCapture(video_path)  # initiate capture obj
    if not cap.isOpened():  # if the cap obj doesnt open raise error
        raise OSError(f"Couldn't open video {video_path}")

    writer = None  # instantiate writer
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not np.isfinite(fps) or fps <= 0:
            fps = DEFAULT_FPS  # default to default fps
            warnings.warn(
                f"Could not determine valid frame rate for {video_path}. Defaulting to {DEFAULT_FPS}",
                RuntimeWarning,
            )
        if (
            not 0 <= START_FRAME_COUNT <= END_FRAME_COUNT < frame_count
        ):  # if start,end and total frame counts dont match
            raise ValueError(
                f"Requested frame interval {START_FRAME_COUNT}-{END_FRAME_COUNT}, total frame count {frame_count}"
            )

        cap.set(cv2.CAP_PROP_POS_FRAMES, START_FRAME_COUNT)
        ok, frame = cap.read()
        if not ok:
            raise OSError(f"Couldn't open video at frame {START_FRAME_COUNT}")

        height, width = frame.shape[:2]
        writer, actual_output_path = _create_video_writer(
            output_path, fps, width, height
        )
        tracker = MultiBlobTracker()

        for frame_index in range(START_FRAME_COUNT, END_FRAME_COUNT + 1):
            if (
                frame_index > START_FRAME_COUNT
            ):  # reads frame only if frame index is greater than the starting frame, burning through others
                ok, frame = cap.read()
                if not ok:
                    raise OSError(f"Could not read frame at {frame_index}")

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

            processed = frame_index - START_FRAME_COUNT + 1
            if processed % 100 == 0 or frame_index == END_FRAME_COUNT:
                print(
                    f"Processing frames: {processed}/{END_FRAME_COUNT - START_FRAME_COUNT + 1}"
                )

        print(f"Saved tracked video: {actual_output_path}")
    finally:
        cap.release()
        if writer is not None:
            writer.release()


if __name__ == "__main__":
    input_video = VIDEO_PATH
    output_video = OUTPUT_PATH
    run_detection_video(input_video, output_video)
