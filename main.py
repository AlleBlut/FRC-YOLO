from src.track_detect.track_detect import run as run_track_detect
from src.track_detect.robotposition.global_id_resolution.resolve import embed, stitch
from src.track_detect.gamepiece import run_detection_npz
from src.postprocessing.shooting_detection import detect_shooting
from scripts.debugging.save_video import run
from src.OCR.identify_teams import identify_teams


def main():
    npz_path = "outputs/detections/data.npz"
    run_track_detect(output_path=npz_path)
    embed(npz_path=npz_path)
    stitch(npz_path=npz_path)
    identify_teams(
        npz_path,
        blue_teams=["868", "2046", "2910"],
        red_teams=["4065", "4414", "1323"],
    )
    run()


if __name__ == "__main__":
    main()
