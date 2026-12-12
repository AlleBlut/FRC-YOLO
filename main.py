import os

from src.track_detect.track_detect import run as run_track_detect
from src.track_detect.robotposition.global_id_resolution.resolve import embed, stitch
from src.track_detect.gamepiece import run_detection_npz
from src.postprocessing.shooting_detection import detect_shooting
from scripts.debugging.save_video import run
from src.OCR.identify_teams import identify_teams
from src.utils.tba import fetch_match_rosters
from src.config import MATCH_KEY as match_key
from src.postprocessing.interpolate_robots import interpolate_robots


def main():
    npz_path = "outputs/detections/data.npz"
    """run_track_detect(output_path=npz_path)
    embed(npz_path=npz_path)
    stitch(npz_path=npz_path)
    if match_key and os.getenv("TBA_API_KEY"):
        red_teams, blue_teams = fetch_match_rosters(match_key)
    else:
        # Fallback rosters if running offline without TBA access
        red_teams = ["4065", "4414", "1323"]
        blue_teams = ["868", "2046", "2910"]
    identify_teams(
        npz_path,
        red_teams=red_teams,
        blue_teams=blue_teams,
    )"""
    interpolate_robots(npz_path)
    run()


if __name__ == "__main__":
    main()
