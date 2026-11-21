import cv2

MODEL_PATH = "runs/detect/frc_scouting/custom_annotated_augmented_v1/weights/best.pt"
CONF_THRESH = 0.45
TRACK_THRESH = 0.1
LOST_TRACK_BUFFER = 10
MIN_CONSECUTIVE_FRAME = 2
DETECTION_IOU = 0.2
INERTIA = 0.2
MIN_IOU_TRACKER = 0.2

IMG_SIZE = 1024
DEVICE = 0
LETTERBOX_COLOR = (144, 144, 144)
VIDEO_PATH = "/Users/itouch/Documents/FRC-YOLO-1/unannotated_vids/Einstein Final Tiebreaker - FIRST Championship - FIRST Robotics Competition_j8wz5vw5XfE.mp4"
FIELD_SIZE = (1657, 800)  # width height 1cm->1pixel
HOMOGRAPHY_CSV_PATH = "src/homography/initiation/homography.csv"
BBOX_THRESH_CALC_FRAME = 2

FOURCC = cv2.VideoWriter_fourcc(*"mp4v")


STARTING_FRAME_HOMOGRAPHY_MAP = 500
DEFAULT_FPS = 60
# test parameters
COLOR = (0, 255, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.8
THICKNESS = 1
START_FRAME_COUNT = 300
END_FRAME_COUNT = 310

#blob detect parameters
MIN_PEAK_DISTANCE = 8
PEAK_THRESHOLD_RATIO = 0.4
LOWER_HSV = (20, 50, 20)
UPPER_HSV = (70, 255, 255)
MORPH_KERNEL_SIZE = 3
MIN_CONTOUR_AREA = 150
MAX_CONTOUR_AREA = 800
MIN_CIRCULARITY = 0.25

#tracker settings
MAX_MATCH_DISTANCE = 65.0
MAX_AGE = 8
MIN_HITS = 2
TRAIL_LENGTH = 15

MAX_WIDTH = 250
MAX_HEIGHT = 250