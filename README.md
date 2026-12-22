# SignalMind: smart traffic lights that read the road

Most junctions in India run on fixed timers: every road gets 60 or 90 seconds of green whether it
has forty vehicles waiting or none. But traffic is not even. In the morning one road into the city
is jammed, in the evening the opposite one is, and in the afternoon all four are about equal. A
fixed timer gives the empty road the same green as the jammed one.

SignalMind puts a camera on the junction, reads how much traffic is waiting on each of the four
approaches, and sets every green from what it sees.

![Average wait over a weekday](results/wait_by_hour.png)

This is a rebuild of the smart traffic light project from my B.Tech, with the same idea and models
(YOLOv5, a CNN, OpenCV), plus a traffic simulator to measure what it actually saves.

## Results

Simulated four-way junction, 5 weekdays per scenario, about 24,700 vehicles a day. The hourly
volume follows real weekday counts (UCI Metro Interstate Traffic Volume, 34,501 hourly records),
with the morning peak on one side and the evening peak on the opposite side.

| Mean wait per vehicle | Fixed 60 s timer | Tuned fixed plan (Webster) | SignalMind |
|---|---|---|---|
| Weekday with morning and evening peaks | 92.7 s | 55.9 s | **30.0 s** |
| Even traffic all day | 89.0 s | 40.6 s | **29.7 s** |

- **68% less waiting** than the fixed 60-second timer (92.7 s to 30.0 s per vehicle), and the 95th
  percentile wait drops from 196 s to 60 s.
- **46% less waiting** than a fixed plan tuned by a traffic engineer with Webster's method from each
  road's rush-hour volume. That gap shrinks to 27% when traffic is even all day: most of the gain
  comes from following congestion as it moves from one side of the junction to the other.
- The longest queue on any approach falls from 79 vehicles to 29, and green shown to an empty road
  falls from 64% of green time to 31%.
- Density CNN: **94.6% accuracy** on 1,200 held-out camera frames (empty / low / medium / high).
  Every error is between neighbouring levels, never empty for high.
- YOLOv5 (COCO weights) detects road vehicles and ignores pedestrians; counts are weighted by
  passenger car units (bus or truck = 3, car = 1, two-wheeler = 0.5).

Full tables: [results/simulation.md](results/simulation.md).

## How it works

```
camera frame ──► YOLOv5 ──► vehicles per approach ──┐
      │          (per-vehicle boxes, PCU-weighted)   ├──► adaptive controller ──► green time for the next road
      └────────► density CNN ──► empty/low/med/high ─┘     (clear the queue + expected arrivals,
                 (one pass per approach, cheap)              10-90 s, skip empty roads)
```

1. **Lanes.** Each approach's queue area is a polygon drawn once over the camera view
   ([configs/junction.yaml](configs/junction.yaml)). OpenCV assigns every detected vehicle to an
   approach by where its wheels touch the road.
2. **YOLOv5** finds cars, motorcycles, buses, trucks and bicycles. Each approach's queue is the sum of
   their passenger car units, so one bus counts like three cars.
3. **Density CNN.** A small PyTorch CNN (4 conv blocks, 1.2 MB) classifies each approach as empty,
   low, medium or high from one crop. It is the cheap fallback when vehicles overlap too much for
   clean boxes or the junction box has little compute.
4. **Adaptive controller.** When an approach's turn comes, it gets just enough green to clear its
   queue plus the vehicles expected to arrive while it is green:
   `green = (queue + s × lost) / (s − arrival rate)`, kept between 10 s and 90 s. Arrival rates are
   learned online from how much each queue grew during its red, so the controller adapts from
   morning to evening without being told the time. Roads with nobody waiting are skipped.
5. **Simulator.** A second-by-second model of the junction: Poisson arrivals with a mixed fleet
   (cars, two-wheelers, buses, trucks), 1,800 PCU per lane per hour saturation flow, start-up loss,
   yellow and all-red. It runs the fixed timer, the Webster plan and SignalMind on identical traffic.

## Run it

Everything runs in Docker (CPU PyTorch):

```bash
docker build -t signalmind .

# compare the three signal plans over simulated weekdays
docker run --rm -v "$PWD/results:/app/results" signalmind simulate --seeds 5

# train the density CNN (about 15 minutes on 4 CPU cores)
docker run --rm -v "$PWD/models:/app/models" signalmind train-cnn --n 6000 --epochs 10

# read queues from a junction image or video and suggest green times
docker run --rm -v "$PWD:/data" signalmind detect --source /data/junction.mp4 --lanes configs/junction.yaml --out /data/out
docker run --rm -v "$PWD:/data" signalmind detect --source /data/junction.jpg --cnn models/density_cnn.pt --out /data/out
```

Or locally with Python 3.10+:

```bash
pip install -e ".[yolo,dev]"
pytest                       # 22 tests; add SIGNALMIND_YOLO=1 to also run YOLOv5 on a real photo
python scripts/fetch_data.py # rebuild data/hourly_profile.csv from the UCI dataset
```

## Data

- **Traffic volume by hour:** [UCI Metro Interstate Traffic Volume](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume)
  (CC BY 4.0). `scripts/fetch_data.py` averages the weekday counts for each hour into
  `data/hourly_profile.csv`.
- **Density CNN frames:** labelled junction footage is scarce, so the CNN is trained on frames drawn
  by `signalmind/density/render.py`: a road seen from a pole camera, vehicles queued back from the
  stop line in perspective, with random lighting, shadows, blur and noise. Fine-tune on real
  footage with `signalmind train-cnn --data <folder>` (images sorted into `empty/`, `low/`,
  `medium/`, `high/`).

![Density CNN on unseen frames](results/cnn_samples.png)

## Limits

The savings are measured in simulation, not at a live junction. The model assumes one approach
moves at a time and no pedestrian phase, and the CNN has only seen synthetic frames, so it needs
real footage before it goes near a real signal.

## Project layout

```
signalmind/
  detection/   YOLOv5 wrapper, lane polygons, PCU-weighted queues
  density/     CNN model, synthetic frame renderer, training
  control/     fixed timer, Webster plan, adaptive controller
  sim/         demand profile, junction simulator, comparison report
  pipeline.py  camera frame -> queues -> green times, annotated output
  cli.py       signalmind simulate | train-cnn | detect
tests/         22 tests, plus an optional YOLOv5 test on a real photo
```

## License

MIT
