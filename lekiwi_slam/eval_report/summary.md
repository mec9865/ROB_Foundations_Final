# LeKiwi: find-and-pick evaluation

## Outcomes

21 trials over 7 session(s).

| Result | Trials | Share |
|---|---|---|
| picked up | 9 | 43% |
| no grasp plan | 8 | 38% |
| missed | 3 | 14% |
| measured (no arm) | 1 | 5% |

| Metric | Value |
|---|---|
| Object found and measured | 21/21 (100%) |
| Picked up, of grasps tried | 9/12 (75%) |
| Picked up, of all trials | 9/21 (43%) |

## Where it thinks the bottle is (measured from where it first stops, vs tape measure)

18 trials with a measured truth. Across = perpendicular to the bottle (what the jaws need), along = along it.

| Error (absolute) | n | Mean | Median | RMS | Worst |
|---|---|---|---|---|---|
| Position error | 18 | 6.3 cm | 5.4 cm | 7.5 cm | 17.5 cm |
| Across the bottle | 18 | 4.3 cm | 4.2 cm | 5.0 cm | 9.4 cm |
| Along the bottle | 18 | 3.8 cm | 2.8 cm | 5.7 cm | 17.4 cm |
| Forward/back (x) | 18 | 5.5 cm | 5.2 cm | 7.1 cm | 17.4 cm |
| Left/right (y) | 18 | 2.0 cm | 1.6 cm | 2.6 cm | 6.3 cm |
| Direction | 18 | 6.9 deg | 2.9 deg | 13.7 deg | 52.0 deg |

By distance from the arm:

| True distance | n | Median error (cm) | Worst (cm) |
|---|---|---|---|
| 0-50 cm | 7 | 3.5 | 8.3 |
| 50-80 cm | 8 | 6.4 | 10.1 |
| 80+ cm | 3 | 13.6 | 17.5 |

## Time per phase (seconds)

| Phase | n | Median | Fastest | Slowest |
|---|---|---|---|---|
| Find + measure | 21 | 8.3 | 4.2 | 72.8 |
| Drive up + re-measure | 21 | 9.2 | 0.0 | 39.0 |
| Plan the grasp | 21 | 8.1 | 4.6 | 33.0 |
| Grasp + lift | 12 | 7.4 | 6.7 | 9.2 |
| Put down | 12 | 10.9 | 8.6 | 12.3 |
| Whole trial (incl. typing) | 21 | 70.2 | 38.1 | 197.4 |

## Perception and SLAM details

| Quantity | n | Median | Min | Max |
|---|---|---|---|---|
| YOLOE best score | 21 | 0.63 | 0.12 | 0.87 |
| SLAM points on the object | 21 | 284 | 25 | 634 |
| Frames used | 21 | 8 | 8 | 8 |
| Start-up scale (m per SLAM unit) | 21 | 0.607 | 0.247 | 1.128 |
| Start-up tracked points | 21 | 569 | 407 | 677 |
| Floor check: distance factor | 20 | 0.928 | 0.239 | 1.527 |
| Floor check: camera tilt error (deg) | 20 | 0.3 | -9.5 | 2.3 |

## Arm on its own (fingertip sent to a point, measured with a ruler)

| Error | n | Mean | Median | Worst |
|---|---|---|---|---|
| Position on the floor | 7 | 29.4 cm | 28.2 cm | 35.4 cm |

## Notes typed during the trials

- trial pick-20261209-160428#2 (missed): read at wrong angle off by 90 so gripper was in line with the bottle
