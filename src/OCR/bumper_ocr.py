import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[2]  # get root dir
sys.path.insert(0, str(ROOT_DIR / "parseq"))  # find parseq file

from strhub.data.module import SceneTextDataModule
from strhub.models.utils import load_from_checkpoint

# ------------------- bumper localisation settings (from ocr_test) ------------------- #
BUMPER_REGION = (
    0.35,
    1.0,
)  # only search this vertical fraction of the crop (bumpers sit low)

# HSV ranges (OpenCV: H 0-179). Tune these on your footage.
RED_RANGES = [((0, 100, 60), (10, 255, 255)), ((170, 100, 60), (179, 255, 255))]
BLUE_RANGES = [((100, 100, 50), (130, 255, 255))]


@dataclass  # makes writing and writing data easier
class OCRReading:
    frame_idx: int
    track_id: int
    color: str
    pred: str
    conf: float


def find_latest_ckpt() -> Path:
    ckpts = sorted(
        (ROOT_DIR / "parseq" / "outputs").rglob("*.ckpt"),
        key=lambda p: p.stat().st_mtime,
    )  # sort checkpoints from oldest to newest by modification time(st_mtime)

    if not ckpts:  # fallback if no ckpts
        raise FileNotFoundError("No .ckpt files found in parseq/outputs/")
    return ckpts[
        -1
    ]  # return most probably last.ckpt (whatever was saved last), this is prone to overfitting. If problematic switch to highest validation accuracy filtering


class BumperOCR:
    def __init__(self, ckpt_path: str | Path | None = None, device: str = "cuda"):
        ckpt = (
            Path(ckpt_path) if ckpt_path else find_latest_ckpt()
        )  # set checkpoint path
        self.device = torch.device(
            device if torch.cuda.is_available() else "cpu"
        )  # set device
        self.model = (
            load_from_checkpoint(str(ckpt)).eval().to(self.device)
        )  # load device in evalutaion mode with selected device
        if self.device.type == "cuda":
            self.model = (
                self.model.half()
            )  # FP16 halves VRAM and latency alongside YOLO

        self.transform = SceneTextDataModule.get_transform(
            self.model.hparams.img_size
        )  # fetch transform hyperparameters

    @torch.inference_mode()  # disable gradient tracking and autograd overhead, for performance
    def predict_batch(self, bgr_crops: list[np.ndarray]) -> list[tuple[str, float]]:
        # returns a list of tuples (str, float)
        if not bgr_crops:
            return []

        valid_indices = []
        tensors = []
        for idx, crop in enumerate(bgr_crops):
            if crop is None or crop.size == 0:
                continue
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)  # convert color space
            tensors.append(
                self.transform(Image.fromarray(rgb))
            )  # append transformed image
            valid_indices.append(idx)  # append the original idx to valid indices

        results = [("", 0.0)] * len(bgr_crops)  # default fallback for invalid crops
        if not tensors:
            return results

        batch = torch.stack(tensors).to(self.device)  # stack all tensors
        if self.device.type == "cuda":
            batch = batch.half()  # batch to FP16 if on CUDA

        probs = self.model(batch).softmax(
            -1
        )  # run the batch through PARSeq and turn it into probabilities via softmax -1
        preds, confs = self.model.tokenizer.decode(
            probs
        )  # parse probs into predictions and confidences

        for orig_idx, pred, char_confs in zip(valid_indices, preds, confs):
            digit_confs = char_confs[:-1]  # Exclude EOS(End Of Sequence) token
            score = (
                float(digit_confs.min().item()) if len(digit_confs) > 0 else 0.0
            )  # take minimum digit score that applies to the whole detection
            results[orig_idx] = (
                pred,
                score,
            )  # assign them to results in the same order

        return results


class TrackIdentityManager:
    def __init__(
        self,
        red_teams: list[str],
        blue_teams: list[str],
        min_conf: float = 0.75,
        decision_conf: float = 0.85,
    ):  # needs red/blue team numbers from TBA API, and min conf
        self.rosters = {
            "red": [str(t) for t in red_teams],
            "blue": [str(t) for t in blue_teams],
        }  # parse red and blue teams and save to self

        self.min_conf = min_conf
        self.decision_conf = decision_conf
        self.readings: list[OCRReading] = []
        self.track_colors: dict[int, str] = {}
        self.assignments: dict[int, str] = {}

    def record(
        self,
        frame_idx: int,
        track_id: int,
        color: str,
        pred: str,
        conf: float,
    ) -> None:
        norm_color = color.lower()  # lowercase
        self.track_colors[track_id] = norm_color  # save to track color
        self.readings.append(
            OCRReading(
                frame_idx=frame_idx,
                track_id=track_id,
                color=norm_color,
                pred=pred,
                conf=conf,
            )
        )  # append OCR Reading object

    def _match_roster(self, pred: str, conf: float, color: str) -> str | None:
        roster = self.rosters.get(color, [])  # gets team numbers
        if not pred or not roster:  # if no predictions or roster empty: early exit
            return None

        if pred in roster and conf >= self.min_conf:
            # if prediction is in rosters and conf is above min_conf return pred directly
            return pred

        if len(pred) >= 2 and conf >= self.decision_conf:
            # check for partial read if at lest 2 digits and above decision conf
            matches = [
                t for t in roster if pred in t
            ]  # checks if prediction is a substring of team
            if len(matches) == 1:  # if only one match
                return matches[0]

        if len(pred) >= 4 and conf >= self.decision_conf:
            # if there are at least 4 digits and the confidence is higher than decision conf run single digit mutation case
            # if its possible that the pred matches a single team number in the roster by only changing a single digit
            candidates = {  # create set
                pred[:i]
                + d
                + pred[
                    i + 1 :
                ]  # digits until i - digit indices in pred- inserts random digit where i was adds digits after i.
                # practically replaces i with random digit d
                for i in range(len(pred))
                for d in "0123456789"
                if (mutated := pred[:i] + d + pred[i + 1 :])
                in roster  # if the new number is in the roster assign it to candidates
            }
            if len(candidates) == 1:  # if only 1 candidate exists:
                return candidates.pop()  # return that candidate with pop
        return None

    def solve_global(self) -> dict[int, str]:
        # returns dict mapping (tid to team number)
        scores_by_color: dict[str, dict[int, dict[str, float]]] = {
            "red": defaultdict(lambda: defaultdict(float)),
            "blue": defaultdict(lambda: defaultdict(float)),
        }  # alliance -> tid -> team num -> accumulated score

        for r in self.readings:
            # loop over OCR reading
            matched = self._match_roster(r.pred, r.conf, r.color)  # prediction output
            if matched:
                # Weight higher-confidence readings superlinearly so sharp views outweigh noisy frames
                scores_by_color[r.color][r.track_id][matched] += r.conf**2

        resolved: dict[int, str] = {}
        # initialize output dict that will hold tid->team number

        for color, roster in self.rosters.items():
            # solve each alliance seperately
            track_map = scores_by_color[color]  # tid -> team_num-> accumulated score
            all_color_tracks = sorted(
                {tid for tid, c in self.track_colors.items() if c == color}
                | set(track_map.keys())
            )  # get all tids for color
            if not all_color_tracks:  # if no tracks
                continue

            # Build candidate (score, track_id, team) pairs across this alliance
            candidates: list[tuple[float, int, str]] = []
            for tid in all_color_tracks:
                for team, pts in track_map.get(tid, {}).items():
                    candidates.append((pts, tid, team))

            # Greedily lock strongest track-team pairs globally first (1 team per track, 1 track per team)
            candidates.sort(
                key=lambda item: item[0], reverse=True
            )  # sort highest to lowest
            assigned_tracks: set[int] = set()
            assigned_teams: set[str] = set()

            for pts, tid, team in candidates:  # for each candidate
                if tid in assigned_tracks or team in assigned_teams:
                    # if tid or team is already assigned
                    continue
                resolved[tid] = team
                assigned_tracks.add(tid)
                assigned_teams.add(team)

            # Deduce remaining team if exactly 1 unassigned track and 1 unassigned team remain
            remaining_tracks = [
                tid for tid in all_color_tracks if tid not in assigned_tracks
            ]
            remaining_teams = [t for t in roster if t not in assigned_teams]
            if len(remaining_tracks) == 1 and len(remaining_teams) == 1:
                # if only one of each are left
                resolved[remaining_tracks[0]] = remaining_teams[0]
        # save mapping and return
        self.assignments = resolved
        return self.assignments

    def get_team(self, track_id: int) -> str | None:
        return self.assignments.get(track_id)


def color_mask(hsv, ranges):
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi in ranges:
        mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
    return mask


def get_alliance_color(robot_crop, y_start=BUMPER_REGION[0]):
    """'red' | 'blue' from the lower part of a robot crop, None if neither colour is there."""
    if robot_crop is None or robot_crop.size == 0:
        return None
    h = robot_crop.shape[0]
    hsv = cv2.cvtColor(robot_crop, cv2.COLOR_BGR2HSV)[int(h * y_start) :]
    red = int(color_mask(hsv, RED_RANGES).sum())
    blue = int(color_mask(hsv, BLUE_RANGES).sum())
    if red == 0 and blue == 0:
        return None
    return "red" if red >= blue else "blue"
