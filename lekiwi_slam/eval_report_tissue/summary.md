# LeKiwi: find-and-pick evaluation

## Outcomes

21 trials over 8 session(s).

| Result | Trials | Share |
|---|---|---|
| missed | 11 | 52% |
| picked up | 8 | 38% |
| not found | 2 | 10% |

| Metric | Value |
|---|---|
| Object found and measured | 19/21 (90%) |
| Picked up, of grasps tried | 8/19 (42%) |
| Picked up, of all trials | 8/21 (38%) |

## By object

| Object | Trials | Found + measured | Picked up / tried | Median position error | Median time to find | YOLOE score (median) | SLAM points on it (median) |
|---|---|---|---|---|---|---|---|
| tissue box | 21 | 19/21 (90%) | 8/19 | 8.7 cm | 7 s | 0.22 | 211 |

## Where it thinks the object is (measured from where it first stops, vs tape measure)

19 trials with a measured truth. Across = perpendicular to the bottle (what the jaws need), along = along it (only for objects with a direction you typed).

| Error (absolute) | n | Mean | Median | RMS | Worst |
|---|---|---|---|---|---|
| Position error | 19 | 10.4 cm | 8.7 cm | 11.8 cm | 20.6 cm |
| Forward/back (x) | 19 | 9.7 cm | 7.3 cm | 11.3 cm | 20.6 cm |
| Left/right (y) | 19 | 2.3 cm | 1.6 cm | 3.1 cm | 8.6 cm |

By distance from the arm:

| True distance | n | Median error (cm) | Worst (cm) |
|---|---|---|---|
| 0-50 cm | 5 | 8.0 | 11.1 |
| 50-80 cm | 12 | 9.1 | 20.6 |
| 80+ cm | 2 | 14.1 | 14.8 |

## Aim check up close (fingertip vs the middle of the bottle, after driving up)

| n | Median | RMS | Worst |
|---|---|---|---|
| 1 | 8.1 cm | 8.1 cm | 8.1 cm |

## Time per phase (seconds)

| Phase | n | Median | Fastest | Slowest |
|---|---|---|---|---|
| Find + measure | 21 | 7.1 | 4.3 | 67.6 |
| Drive up + re-measure | 19 | 23.9 | 12.0 | 37.6 |
| Plan the grasp | 19 | 15.3 | 15.0 | 15.9 |
| Grasp + lift | 19 | 5.5 | 5.3 | 5.7 |
| Put down | 19 | 5.8 | 5.6 | 6.1 |
| Whole trial (incl. typing) | 21 | 110.8 | 16.8 | 387.1 |

## Perception and SLAM details

| Quantity | n | Median | Min | Max |
|---|---|---|---|---|
| YOLOE best score | 21 | 0.22 | 0.00 | 0.80 |
| SLAM points on the object | 19 | 211 | 73 | 484 |
| Frames used | 19 | 8 | 8 | 19 |
| Start-up scale (m per SLAM unit) | 21 | 0.845 | 0.529 | 2.073 |
| Start-up tracked points | 21 | 503 | 441 | 629 |
| Floor check: distance factor | 19 | 0.918 | 0.577 | 1.007 |
| Floor check: camera tilt error (deg) | 19 | 0.7 | -0.7 | 1.4 |

## Notes typed during the trials

- trial pick-20261210-213154#1 (missed): it trid to pick up a little to far to the right. but it was close enough it knocked the box maybe off by 5cm
- trial pick-20261210-214159#1 (picked up): good pick up
- trial pick-20261210-214159#2 (picked up): did pick it up but it was measuring it a littl off but was a pretty good pick up
- trial pick-20261210-214159#3 (missed): was just so far positoned to the right of the box it seems the farther away the more to the right it trends
- trial pick-20261210-215930#1 (picked up): it was sligly off to the right but was still very easy to pick up
- trial pick-20261210-215930#2 (picked up): i had it put the bok a till sidways and it suprosinly pointed in the corect direction much better. and it did pick it up well
- trial pick-20261210-215930#3 (missed): was not able to pick it up is stopped short. the data map is getting clutterd the next trial i will use a new map and try the rougly same diustance
- trial pick-20261210-221128#1 (missed): overshot distence way to much is bvasicly crashed into the box and the amr was way to close.tried to pick up about 15cm to far ahed and 5.5cm to the right overshot
- trial pick-20261210-221128#2 (missed): was about 6cm to much to the right and 4cm undershot
- trial pick-20261210-222255#1 (missed): it over shot by 1cm and was to far to the left by 5cm
- trial pick-20261210-222255#2 (missed): this was my fault i was steapping on the cable so it did not move for a little vit so it under shot
- trial pick-20261210-222255#3 (missed): could niot find the box at first so it was messing up
- trial pick-20261210-222255#4 (missed): undershot
- trial pick-20261210-223237#1 (picked up): perfect pick up
- trial pick-20261210-223945#1 (missed): overshot to the right by roughly 10cm and overshot distence by 3cm
- trial pick-20261210-223945#2 (missed): was undershot 7.5cm and to far left 3cm
- trial pick-20261210-225221#1 (picked up): good pick up finaly
- trial pick-20261210-225221#2 (picked up): good pick up
- trial pick-20261210-225221#3 (picked up): good pick up
