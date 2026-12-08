#!/usr/bin/env python3
"""Check base directions and measure odometry factors (actual / commanded distance).

  python app/check_base.py --axis y              # strafe left 0.08 m/s for 5 s (0.40 m commanded)
  python app/check_base.py --axis x --speed 0.1 --time 3
  python app/check_base.py --axis theta --speed 20 --time 4.5   # deg/s

Mark the floor at the base centre before and after, measure, and type the result.
The y axis matters most: the start-up scale estimate depends on ODOM_FACTOR_Y.
Run y with the same speed as INIT_STRAFE_SPEED_MPS so the factor matches.
"""
import argparse
import time

import config as C
from robot_io import LeKiwiIO

EXPECTED = {"x": "FORWARD", "y": "LEFT", "theta": "COUNTER-CLOCKWISE (seen from above)"}
UNITS = {"x": "m", "y": "m", "theta": "deg"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--axis", choices=["x", "y", "theta"], default="y")
    ap.add_argument("--speed", type=float, default=None, help="m/s, or deg/s for theta")
    ap.add_argument("--time", type=float, default=5.0)
    a = ap.parse_args()
    speed = a.speed if a.speed is not None else (20.0 if a.axis == "theta" else C.INIT_STRAFE_SPEED_MPS)
    commanded = speed * a.time
    C.validate(robot=True)

    print(f"Will move {EXPECTED[a.axis]} at {speed} {UNITS[a.axis]}/s for {a.time} s "
          f"= {commanded:.3f} {UNITS[a.axis]} commanded.")
    input("Clear the space, mark the start, press Enter (Ctrl-C to abort)... ")

    robot = LeKiwiIO()
    robot.connect()
    cmd = {"x": (speed, 0, 0), "y": (0, speed, 0), "theta": (0, 0, speed)}[a.axis]
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < a.time:
            robot.send(*cmd)
            robot.observe()          # keeps the client's buffers drained
            time.sleep(1 / 30)
    finally:
        robot.disconnect()

    ans = input(f"Measured {UNITS[a.axis]} (negative if it went the opposite way of {EXPECTED[a.axis]}): ")
    measured = float(ans)
    factor = abs(measured) / commanded
    name = {"x": "X", "y": "Y", "theta": "THETA"}[a.axis]
    print()
    if measured < 0:
        print(f"Direction is reversed: set BASE_SIGN_{name} = {-getattr(C, 'BASE_SIGN_' + name)} in app/config.py")
    print(f"Set ODOM_FACTOR_{name} = {factor:.3f} in app/config.py "
          "(run it 2-3 times and use the average)")


if __name__ == "__main__":
    main()
