"""All settings and robot measurements in one place.

Values marked TODO must be filled in before running on the robot. `validate()` refuses
to start while any required value is still None.
Units: metres, seconds, degrees (only where the name says _DEG).
"""
import os

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# --- LeKiwi connection -------------------------------------------------------------------
# Set ONE of these two:
#   LEKIWI_PORT  the course setup (FOR26 HW-Bringup): this computer is cabled by USB straight to
#                LeKiwi's controller board. Find the port with:  ls /dev/serial/by-id/
#                (the board with 9 servos, see HW-Bringup page 2). No lekiwi_host is needed.
#   LEKIWI_IP    a Raspberry Pi on the robot runs LeRobot's lekiwi_host; this is its IP address.
LEKIWI_PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B61035178-if00"
          # TODO: e.g. "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B8E116601-if00"
LEKIWI_IP = None
# The name LeKiwi was calibrated under: ~/.cache/huggingface/lerobot/calibration/robots/lekiwi/<id>.json
# The course's recover_calibration.py and robot_node use "lekiwi".
LEKIWI_ID = "lekiwi"
BASE_WATCHDOG_S = 0.5       # USB mode: stop the wheels if no command arrives for this long
FRONT_CAM_KEY = "front"     # observation key of the front camera (only when it comes through lekiwi_host)
# LeRobot's client normally delivers RGB arrays. Check with app/check_camera.py: if red
# objects look blue in its window, flip this. (Only used for the "lekiwi" camera source.)
FRONT_IMAGE_IS_RGB = True
# Where the front camera is plugged in:
#   "usb:0"   straight into this computer (usb:1, usb:2 ... if there is another webcam).
#             Required with LEKIWI_PORT. With LEKIWI_IP, start lekiwi_host without cameras.
#   "lekiwi"  into the Pi: frames come through lekiwi_host (needs LEKIWI_IP)
FRONT_CAMERA = "usb:0"

# --- ORB-SLAM3 -------------------------------------------------------------------------
ORB_SLAM3_DIR = os.path.expanduser(os.environ.get("ORB_SLAM3_DIR", "~/slam_ws/ORB_SLAM3"))
VOCAB = os.path.join(ORB_SLAM3_DIR, "Vocabulary", "ORBvoc.txt")
MONO_PIPE = os.path.join(ORB_SLAM3_DIR, "Examples", "Monocular", "mono_pipe")
SLAM_SETTINGS = os.path.join(REPO_DIR, "orbslam", "lekiwi_mono.yaml")
SLAM_VIEWER = False         # ORB-SLAM3's own Pangolin 3D viewer (or: map_run.py --viewer)
MAP_VIEW = True             # live map panel beside the camera feed in map_run.py (v = top/side)
MAP_VIEW_EVERY = 10         # frames between map-point updates for that panel (~3 per second)

# --- Camera mount (measure on the robot) ------------------------------------------------
# Only used to turn the map into robot/floor coordinates. Mapping itself works without it.
CAM_HEIGHT_M = 0.055         # TODO: lens centre height above the floor
CAM_TILT_DEG = -3         # TODO: downward pitch of the camera (0 = level, positive = looking down)
CAM_OFFSET_X_M = 0.011525       # TODO: lens position forward of the base centre (negative = behind)
CAM_OFFSET_Y_M = 0.0        # lens position left of the base centre (negative = right)

# --- Base motion ------------------------------------------------------------------------
# LeRobot convention: x.vel forward (m/s), y.vel left (m/s), theta.vel counter-clockwise (deg/s).
# If app/check_base.py shows an axis moves the wrong way, set its sign to -1.
BASE_SIGN_X = 1
BASE_SIGN_Y = 1
BASE_SIGN_THETA = 1
# actual distance / commanded distance, measured with app/check_base.py (wheel slip etc.)
ODOM_FACTOR_X = 1.0
ODOM_FACTOR_Y = 1.0         # used for the scale estimate: measure this one
ODOM_FACTOR_THETA = 1.0
MAX_SPEED_MPS = 0.25        # hard clamp on anything sent to the base
MAX_TURN_DEG_S = 45.0

# --- Start-up: strafe to initialize monocular SLAM, then measure the map scale ----------
INIT_STRAFE_SPEED_MPS = 0.08
INIT_MAX_DIST_M = 0.6       # give up this initialization attempt after strafing this far
INIT_ATTEMPTS = 3           # each retry strafes the other way
SCALE_STRAFE_DIST_M = 0.4   # known strafe used to measure metres per SLAM unit
SETTLE_S = 0.7              # stand still this long after each strafe
SCALE_OVERRIDE = None       # metres per SLAM unit; set to skip the scale strafe

# --- Manual driving while mapping (keyboard in the camera window) -----------------------
TELEOP_SPEED_MPS = 0.10
TELEOP_TURN_DEG_S = 15.0
TELEOP_HOLD_S = 0.6         # a key press keeps moving this long (key auto-repeat keeps it going)

# --- Map outputs ----------------------------------------------------------------------
RUNS_DIR = os.path.join(REPO_DIR, "runs")
MAP_RES_M = 0.02            # top-down map cell size
MAP_Z_MIN_M = 0.05          # only points between these heights go in the top-down map
MAP_Z_MAX_M = 1.20


# --- Object pick (pick_run.py): YOLOE finds it, ORB-SLAM3's tracked points give its 3D position --
YOLO_WEIGHTS = "yoloe-26s-seg.pt"   # yoloe-26m-seg.pt / -l- are better but slower on the CPU
YOLO_CONF = 0.08                    # lower = finds harder objects, more false hits
YOLO_IMGSZ = 640
OBJ_MASK_DILATE_PX = 4              # grow the object outline a little: points on its edge count
OBJ_CLUSTER_GAP_M = 0.08            # points further apart than this (in distance from the camera) are
                                    # separate surfaces; the NEAREST group is the object, the rest background
OBJ_FLOOR_IGNORE_M = 0.008          # points lower than this are the floor around the object, not the object
OBJ_SURFACE_TO_AXIS = 0.7           # the visible side of a round object sits ~0.7 r from its axis
OBJ_MIN_POINTS = 8                  # distinct tracked points on the object before its position is trusted
OBJ_MIN_FRAMES = 8
OBJ_RADIUS_DEFAULT_M = 0.033        # lying water bottle radius, used when it can't be measured
WIGGLE_SPEED_MPS = 0.04             # small sideways moves to see the object from new angles (more points)
WIGGLE_S = 1.0

# Arm (FOR26 kinematics in FOR26_DIR). Gripper measurements come from: pick_run.py --calibrate-gripper
FOR26_DIR = os.path.expanduser(os.environ.get("FOR26_DIR", "~/FOR26"))
GRIPPER_CALIB_FILE = os.path.join(REPO_DIR, "gripper_calib.json")
REACH_TARGET_X_M = 0.27             # drive until the object is here in the base frame (the arm's sweet spot)
REACH_TARGET_Y_M = 0.0
REACH_TOL_M = 0.02
APPROACH_SPEED_MPS = 0.05
GRASP_TIP_ABOVE_FLOOR_M = 0.015     # fixed fingertip height when closing on a lying bottle
GRASP_JAW_CLEARANCE_M = 0.008       # gap between the fixed finger and the object before closing
GRASP_APPROACH_M = 0.08             # come straight down from this high above the grasp
GRASP_LIFT_M = 0.10
GRIPPER_OPEN = 70.0                 # LeRobot gripper scale 0..100 (course: 0 = closed)
GRIPPER_CLOSED = 0.0
GRIPPER_HOLD_MARGIN = 5.0           # gripper stopping this far above closed = holding something
ARM_MAX_STEP_DEG = 3.0              # largest joint change per command, from where the joint REALLY is
ARM_RATE_HZ = 15


def robot_target():
    """How the robot is reached, for messages: the serial port, the IP, or None."""
    return LEKIWI_PORT or LEKIWI_IP


def mount_known():
    return None not in (CAM_HEIGHT_M, CAM_TILT_DEG, CAM_OFFSET_X_M, CAM_OFFSET_Y_M)


def validate(robot):
    """Exit with a clear message if something required is missing."""
    problems = []
    for path, what in [(VOCAB, "ORB vocabulary"), (MONO_PIPE, "mono_pipe binary"), (SLAM_SETTINGS, "settings yaml")]:
        if not os.path.exists(path):
            problems.append(f"{what} not found: {path}  (run orbslam/setup_orbslam3.sh or set ORB_SLAM3_DIR)")
    if robot:
        if not (LEKIWI_PORT or LEKIWI_IP):
            problems.append("set LEKIWI_PORT (USB to the controller board, see: ls /dev/serial/by-id/) "
                            "or LEKIWI_IP (lekiwi_host on a Pi) in app/config.py")
        elif LEKIWI_PORT and not os.path.exists(LEKIWI_PORT):
            problems.append(f"LEKIWI_PORT {LEKIWI_PORT} does not exist: is the board's USB cable plugged in? "
                            "(ls /dev/serial/by-id/)")
        if LEKIWI_PORT and FRONT_CAMERA == "lekiwi":
            problems.append("FRONT_CAMERA = 'lekiwi' needs lekiwi_host; with LEKIWI_PORT set it to 'usb:0'")
    if problems:
        raise SystemExit("Cannot start:\n  - " + "\n  - ".join(problems))
    if not mount_known():
        print("[config] camera mount (CAM_HEIGHT_M / CAM_TILT_DEG / CAM_OFFSET_X_M) not set: "
              "the map will be saved in SLAM coordinates only, without the floor-aligned version.")
