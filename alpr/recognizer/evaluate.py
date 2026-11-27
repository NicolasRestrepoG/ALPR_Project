"""`evaluate` — the Phase 4 command.

    evaluate train      train the recognizer on a corpus (local GPU, CUDA or CPU)
    evaluate status     a run's epoch table and live progress (any terminal; --watch)
    evaluate read       read crops with a trained checkpoint

Sprint 4.3 adds `evaluate report`.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from alpr.data_sources.storage import DataPaths
from alpr.plates.labels import LabelError


def cmd_train(args: argparse.Namespace) -> int:
    from tqdm import tqdm

    from alpr.recognizer.train import TrainConfig, Trainer

    cfg = TrainConfig(
        corpus=args.corpus,
        epochs=args.epochs,
        batch=args.batch,
        max_lr=args.lr,
        seed=args.seed,
        device=args.device,
        gate=not args.no_gate,
        diversity_epochs=args.diversity_epochs,
        name=args.name,
    )
    trainer = Trainer(cfg, DataPaths.default(), log=tqdm.write, progress=not args.quiet)
    try:
        run = trainer.run(resume=Path(args.resume) if args.resume else None)
    except KeyboardInterrupt:
        print(
            "\ninterrupted — resume with: evaluate train --resume", trainer.run_dir, file=sys.stderr
        )
        return 130
    print(f"run directory: {run}")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    from alpr.recognizer.monitor import latest_run, status_report

    run = Path(args.run) if args.run else latest_run(DataPaths.default())
    if not args.watch:
        print(status_report(run))
        return 0
    try:
        while True:
            print("\033[2J\033[H" + status_report(run), flush=True)
            time.sleep(args.watch)
    except KeyboardInterrupt:
        return 0


def cmd_read(args: argparse.Namespace) -> int:
    import cv2

    from alpr.plates.geometry import CANONICAL_SIZE
    from alpr.recognizer.train import load_checkpoint

    model = load_checkpoint(args.checkpoint)
    for f in args.images:
        bgr = cv2.imread(f)
        if bgr is None:
            print(f"{f}: unreadable", file=sys.stderr)
            continue
        rgb = cv2.cvtColor(
            cv2.resize(bgr, CANONICAL_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
        )
        r = model.read(rgb)
        conf = " ".join(f"{c:.2f}" for c in r.per_position_confidence)
        print(f"{f}: {r.plate}  validity {r.validity:.2f}  confidence [{conf}]")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evaluate", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="train the recognizer")
    p.add_argument("--corpus", help="corpus hash or prefix (default: the newest corpus)")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-3, help="OneCycle max learning rate")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto", help="auto | mps | cuda | cpu")
    p.add_argument("--name", help="run directory name (default: <time>_<corpus>)")
    p.add_argument("--resume", metavar="RUN_DIR", help="continue an interrupted run")
    p.add_argument("--no-gate", action="store_true", help="do not stop if attention is unordered")
    p.add_argument(
        "--diversity-epochs",
        type=int,
        default=0,
        help="anti-collapse penalty for the first N epochs (only if attention collapses)",
    )
    p.add_argument("--quiet", action="store_true", help="no progress bar (for logs)")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("status", help="epoch table and live progress of a run")
    p.add_argument("run", nargs="?", help="run directory (default: the latest)")
    p.add_argument(
        "--watch",
        type=float,
        nargs="?",
        const=10.0,
        default=None,
        help="refresh every N seconds (default 10)",
    )
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("read", help="read rectified crops with a checkpoint")
    p.add_argument("checkpoint", help="best.pt or last.pt")
    p.add_argument("images", nargs="+")
    p.set_defaults(func=cmd_read)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (LabelError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
