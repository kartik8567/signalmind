"""Command line: simulate, train-cnn, detect."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def cmd_simulate(args: argparse.Namespace) -> None:
    from signalmind.sim.compare import compare, write_report
    from signalmind.sim.demand import DemandProfile

    seeds = list(range(args.seeds))
    demand = DemandProfile(peak_vehicles_per_hour=args.peak)
    results = []
    for name, d in (("Weekday with directional peaks", demand), ("Even traffic all day", demand.balanced())):
        r = compare(d, seeds, name).summary()
        results.append(r)
        print(f"{name}: fixed {r['fixed']['mean_wait_s']:.1f} s, tuned fixed {r['webster']['mean_wait_s']:.1f} s, "
              f"adaptive {r['adaptive']['mean_wait_s']:.1f} s")
    write_report(results, Path(args.out))
    print(f"report written to {args.out}/simulation.md")


def cmd_train(args: argparse.Namespace) -> None:
    from signalmind.density.train import load_folder, train, train_synthetic

    if args.data:
        X, y = load_folder(args.data)
        est, res = train(X, y, epochs=args.epochs)
    else:
        est, res = train_synthetic(n=args.n, epochs=args.epochs)
    est.save(args.out)
    Path(args.out).with_suffix(".json").write_text(
        json.dumps({"val_accuracy": res.accuracy, "confusion": res.confusion.tolist(), "history": res.history}, indent=2)
    )
    print(f"validation accuracy {res.accuracy:.1%}; weights saved to {args.out}")


def cmd_detect(args: argparse.Namespace) -> None:
    from signalmind.detection import LaneMap
    from signalmind.pipeline import JunctionCamera, process

    lanes = LaneMap.from_yaml(args.lanes)
    detector = density = None
    if args.cnn:
        from signalmind.density import DensityEstimator

        density = DensityEstimator.load(args.cnn)
    else:
        from signalmind.detection import YoloV5Detector

        detector = YoloV5Detector(args.weights, conf=args.conf)
    readings = process(args.source, JunctionCamera(lanes, detector, density), args.out, every_n=args.every)
    print(json.dumps(readings[0] if readings else {}, indent=2))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="signalmind", description="Camera-driven adaptive traffic signals")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("simulate", help="compare fixed-time and adaptive signals over a simulated day")
    s.add_argument("--seeds", type=int, default=5)
    s.add_argument("--peak", type=float, default=1800, help="vehicles per hour through the junction at the busiest hour")
    s.add_argument("--out", default="results")
    s.set_defaults(func=cmd_simulate)

    t = sub.add_parser("train-cnn", help="train the traffic density CNN")
    t.add_argument("--n", type=int, default=6000, help="synthetic frames to generate")
    t.add_argument("--epochs", type=int, default=8)
    t.add_argument("--data", help="folder of real frames sorted into empty/low/medium/high")
    t.add_argument("--out", default="models/density_cnn.pt")
    t.set_defaults(func=cmd_train)

    d = sub.add_parser("detect", help="read queues from an image or video and suggest green times")
    d.add_argument("--source", required=True)
    d.add_argument("--lanes", default="configs/junction.yaml")
    d.add_argument("--weights", default="yolov5su.pt")
    d.add_argument("--conf", type=float, default=0.3)
    d.add_argument("--cnn", help="use the density CNN at this path instead of YOLOv5")
    d.add_argument("--every", type=int, default=15, help="for video: read queues every N frames")
    d.add_argument("--out", default="results/detect")
    d.set_defaults(func=cmd_detect)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
