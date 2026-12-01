from src.track_detect.track_detect import run as run_track_detect
from src.track_detect.robotposition.global_id_resolution.resolve import embed, stitch
from src.track_detect.gamepiece import run_detection_npz
from src.postprocessing.shooting_detection import detect_shooting
from scripts.debugging.save_video import run


def main():
    robot_npz_path = "outputs/detections/robot_data.npz"
    gp_npz_path = "outputs/detections/gamepiece_data.npz"
    run_detection_npz(output_path=gp_npz_path)

    run_track_detect(output_path=robot_npz_path)
    embed(npz_path=robot_npz_path)
    stitch(npz_path=robot_npz_path)
    detect_shooting(robot_npz_path=robot_npz_path, gp_npz_path=gp_npz_path)

    run(npz_path=robot_npz_path)


if __name__ == "__main__":
    main()
