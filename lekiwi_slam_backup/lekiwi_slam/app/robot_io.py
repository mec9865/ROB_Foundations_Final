"""Thin wrapper around LeRobot's LeKiwi: base velocities out, and (optionally) front-camera frames in.

Two ways to reach the motors, chosen in config.py:
  LEKIWI_PORT set   directly over USB serial with LeRobot's `LeKiwi` class. This is the course
                    setup (FOR26 HW-Bringup): the mini PC on the robot is cabled to LeKiwi's
                    controller board, and the front camera is plugged into the mini PC.
  LEKIWI_IP set     over the network to LeRobot's `lekiwi_host` on a Raspberry Pi, with
                    `LeKiwiClient`. The camera can then come through the host as well.

The arm is not used for mapping. It is held at the joint positions read when we connect,
because LeKiwi expects arm targets in every action.

Direct mode has no lekiwi_host watchdog, so this class runs its own: if send() is not called
for BASE_WATCHDOG_S while the wheels are commanded to move, the base is stopped.
"""
import threading
import time

import numpy as np

import config as C


def _import_lerobot(direct):
    # The module path changed between LeRobot releases; support both.
    names = ("LeKiwi", "LeKiwiConfig") if direct else ("LeKiwiClient", "LeKiwiClientConfig")
    for mod in ("lerobot.robots.lekiwi", "lerobot.common.robots.lekiwi"):
        try:
            m = __import__(mod, fromlist=list(names))
            return getattr(m, names[0]), getattr(m, names[1])
        except (ImportError, AttributeError):
            continue
    raise SystemExit(
        f"Could not import LeRobot's {names[0]}. Install LeRobot with the lekiwi and feetech extras in this "
        "Python environment (see FOR26 Assignment3/Setup/04_install_lerobot.md)."
    )


def _clamp(v, lim):
    return max(-lim, min(lim, v))


class LeKiwiIO:
    def __init__(self, ip=None, robot_id=None, dry_run=False, camera=None, port=None):
        """camera: expect front-camera frames from the host. Defaults to FRONT_CAMERA == "lekiwi".
        Always False in direct (USB) mode, where the camera is read by camera_source instead.
        dry_run: never send motion (and in direct mode, leave the motors switched off)."""
        if port is None and ip is None:         # nothing given: follow config.py (the port wins)
            port, ip = C.LEKIWI_PORT, C.LEKIWI_IP
        self.port, self.ip = port, ip
        self.direct = bool(self.port)
        self.robot_id = robot_id or C.LEKIWI_ID
        self.dry_run = dry_run
        self.camera = False if self.direct else ((C.FRONT_CAMERA == "lekiwi") if camera is None else camera)
        self.robot = None
        self.arm_hold = {}
        self.where = self.port if self.direct else self.ip
        self._lock = threading.Lock()       # one user of the serial bus at a time
        self._last_send = time.monotonic()
        self._moving = False
        self._watchdog = None
        self._running = False

    # --- connection --------------------------------------------------------------------
    def connect(self):
        if self.direct:
            self._connect_direct()
        else:
            cls, cfg_cls = _import_lerobot(direct=False)
            self.robot = cls(cfg_cls(remote_ip=self.ip, id=self.robot_id))
            self.robot.connect()
        obs = self.observe(timeout=15.0)
        self.arm_hold = {k: float(v) for k, v in obs.items() if k.startswith("arm_") and k.endswith(".pos")}
        if not self.arm_hold:
            print("[robot] warning: no arm joint positions in the observation; sending base commands only")
        if self.direct:
            print(f"[robot] connected over USB at {self.port} (calibration '{self.robot_id}')"
                  + ("; motors OFF (dry run)" if self.dry_run else "; motors ON, arm holding its pose"))
            if not self.dry_run:
                self._start_watchdog()
        elif self.camera:
            print(f"[robot] connected to {self.ip}; front image {np.asarray(obs[C.FRONT_CAM_KEY]).shape}")
        else:
            print(f"[robot] connected to {self.ip} (motors only; the camera is on this computer)")

    def _connect_direct(self):
        cls, cfg_cls = _import_lerobot(direct=True)
        self.robot = cls(cfg_cls(port=self.port, id=self.robot_id, cameras={}))
        if not self.robot.calibration:
            raise SystemExit(
                f"No LeKiwi calibration file at {self.robot.calibration_fpath}.\nRecover it from the servos "
                f"(FOR26 HW-Bringup page 4): python ~/FOR26/Assignment3/HW-Bringup/scripts/recover_calibration.py "
                f"lekiwi {self.port}\nor set LEKIWI_ID in config.py to the name it was calibrated under."
            )
        if self.dry_run:
            self.robot.bus.connect()            # opens the port only; the motors stay off
            return
        # Switching the motors on writes to every servo; the bus sometimes drops one reply
        # ("There is no status packet"). FOR26's advice is to start again, so retry a few times.
        for attempt in range(1, 4):
            try:
                self.robot.connect(calibrate=False)   # switches the motors on: the arm now holds its pose
                break
            except ConnectionError as e:
                self._close_bus()
                print(f"[robot] start-up attempt {attempt}/3: {e}")
                if attempt == 3:
                    self.robot = None
                    raise SystemExit(
                        "LeKiwi's servos did not all answer while switching the motors on. Check that the 12 V "
                        "switch is on and the servo cables are seated (the error above names the servo id: 1-6 arm, "
                        "7-9 wheels), then run preflight.py --robot again.")
                time.sleep(0.5)
        if not self.robot.is_calibrated:
            self._close_bus()
            self.robot = None
            raise SystemExit("The LeKiwi calibration file does not match the servos. Run recover_calibration.py "
                             "again (FOR26 HW-Bringup page 4).")

    def _close_bus(self):
        """Close the serial port after a failed or partial start-up, switching torque off if possible."""
        for disable_torque in (True, False):
            try:
                self.robot.bus.disconnect(disable_torque)
                return
            except Exception:
                continue

    def _start_watchdog(self):
        self._running = True
        self._watchdog = threading.Thread(target=self._watch, daemon=True)
        self._watchdog.start()

    def _watch(self):
        while self._running:
            time.sleep(0.05)
            with self._lock:
                if self._moving and time.monotonic() - self._last_send > C.BASE_WATCHDOG_S and self.robot:
                    try:
                        self.robot.stop_base()
                        self._moving = False
                        print(f"[robot] watchdog: no command for {C.BASE_WATCHDOG_S} s, base stopped")
                    except Exception as e:      # retry on the next tick
                        print(f"[robot] watchdog: stop failed ({e}), retrying")

    # --- observation -------------------------------------------------------------------
    def observe(self, timeout=5.0):
        """Latest observation: one with a front-camera image if self.camera, else any non-empty one."""
        deadline = time.monotonic() + timeout
        while True:
            try:
                with self._lock:
                    obs = self.robot.get_observation()
            except ConnectionError:             # a dropped servo reply (direct mode): try again
                obs = {}
            if self.camera:
                img = obs.get(C.FRONT_CAM_KEY)
                if img is not None and np.asarray(img).size > 0:
                    return obs
            elif obs:
                return obs
            if time.monotonic() > deadline:
                if self.direct:
                    raise TimeoutError(f"no answer from LeKiwi's servos on {self.port}. Is the 12 V power on?")
                if self.camera:
                    raise TimeoutError(
                        f"no '{C.FRONT_CAM_KEY}' frames from the LeKiwi host at {self.ip}. Is lekiwi_host running "
                        f"on the Pi, is the IP right, and is FRONT_CAM_KEY correct? Keys seen: {sorted(obs.keys())}. "
                        "If the camera is plugged into this computer, set FRONT_CAMERA = \"usb:0\" in config.py."
                    )
                raise TimeoutError(
                    f"no data from the LeKiwi host at {self.ip}. Is lekiwi_host running on the Pi and is the IP right?"
                )
            time.sleep(0.01)

    @staticmethod
    def front_bgr(obs):
        import cv2

        img = np.ascontiguousarray(obs[C.FRONT_CAM_KEY])
        if img.ndim == 3 and C.FRONT_IMAGE_IS_RGB:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        return img

    # --- motion ------------------------------------------------------------------------
    def send(self, vx=0.0, vy=0.0, wz_deg=0.0):
        """Body-frame velocity: vx forward m/s, vy left m/s, wz counter-clockwise deg/s."""
        action = dict(self.arm_hold)
        action["x.vel"] = C.BASE_SIGN_X * _clamp(vx, C.MAX_SPEED_MPS)
        action["y.vel"] = C.BASE_SIGN_Y * _clamp(vy, C.MAX_SPEED_MPS)
        action["theta.vel"] = C.BASE_SIGN_THETA * _clamp(wz_deg, C.MAX_TURN_DEG_S)
        if self.dry_run or self.robot is None:
            return
        if self.direct and not self.arm_hold:
            return      # not fully connected yet: LeKiwi.send_action can't take an action without arm targets
        with self._lock:
            try:
                self.robot.send_action(action)
            except ConnectionError as e:        # the servo bus sometimes drops one reply: skip this step
                print(f"[robot] servo bus error, step skipped: {e}")
                return
            self._last_send = time.monotonic()
            self._moving = any(action[k] != 0 for k in ("x.vel", "y.vel", "theta.vel"))

    def stop(self):
        for _ in range(3):
            self.send(0.0, 0.0, 0.0)
            time.sleep(0.03)

    def disconnect(self):
        """Stop the base and release the robot. In direct mode the motors switch off, so the arm goes limp."""
        if self.robot is None:
            return
        try:
            self.stop()
        except Exception as e:          # never let a failed stop hide the original error
            print(f"[robot] stop during disconnect failed: {e}")
        finally:
            self._running = False
            if self._watchdog is not None:
                self._watchdog.join(timeout=1.0)
            try:
                with self._lock:
                    if self.direct and self.dry_run:
                        self.robot.bus.disconnect(False)
                    else:
                        if self.direct:
                            self.robot.stop_base()
                        self.robot.disconnect()
            except Exception as e:  # already disconnected, host gone, etc.
                print(f"[robot] disconnect: {e}")
            self.robot = None
