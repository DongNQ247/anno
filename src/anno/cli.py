"""Command-line interface for anno."""

import argparse
import pickle
import sys
from pathlib import Path

from anno import __version__, check, detect, labels, pack, run, visual
from anno.project import Project, check_classes, checkpoint_path, init, read_objects

GUIDE = """\
Usage: anno COMMAND [OPTIONS]

Commands:
  anno help                        Show this guide
  anno init                        Create datasets/ folders and a sample datasets/data.yaml
  anno doctor [--checkpoint PATH]  Check GPU, checkpoint, datasets/data.yaml and images
  anno preview [N] [OPTIONS]       Draw masks and boxes on the first N images (default 5)
  anno mask [OPTIONS]              Find objects from data.yaml; write datasets/masks/*.txt
  anno box [--force]               Make datasets/labels/*.txt from datasets/masks/*.txt
  anno visual                      Write work/visual/index.html with masks and boxes
  anno zip [--mask]                Pack images, data.yaml and boxes (or masks) into dataset.zip

Options:
  --version           Print the anno version
  --threshold FLOAT   Lowest score kept, 0.1 to 1 (default 0.5) [preview, mask]
  --checkpoint PATH   Path to sam3.pt (else SAM3_CHECKPOINT) [doctor, preview, mask]
  --force             Rewrite boxes for all images with a mask [box]
  --mask              Pack datasets/masks instead of datasets/labels [zip]
"""


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _threshold(text: str) -> float:
    value = float(text)
    if not detect.FLOOR <= value <= 1:
        raise argparse.ArgumentTypeError(f"must be between {detect.FLOOR} and 1")
    return value


def _error(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 1


def _run_init(p: Project) -> int:
    created, kept = init(p)
    for item in created:
        print(f"created {item}")
    for item in kept:
        print(f"kept {item}")
    print("Next: add images to datasets/images/ and edit datasets/data.yaml")
    return 0


def _run_check(p: Project, checkpoint: str | None) -> int:
    tags = {"ok": "[ok]", "warn": "[warn]", "fail": "[fail]"}
    results = check.check(p, checkpoint)
    for item in results:
        print(f"{tags[item.status]} {item.name}: {item.message}")
    return 1 if any(item.status == "fail" for item in results) else 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="anno", add_help=False, allow_abbrev=False)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")
    sub.add_parser("help", help="show this guide", allow_abbrev=False)
    sub.add_parser("init", help="create datasets folders and sample data.yaml", allow_abbrev=False)

    doctor = sub.add_parser("doctor", help="check GPU, checkpoint, data.yaml and images", allow_abbrev=False)
    doctor.add_argument("--checkpoint", metavar="PATH", help="path to sam3.pt (else SAM3_CHECKPOINT)")

    preview = sub.add_parser("preview", help="draw masks and boxes on the first N images", allow_abbrev=False)
    preview.add_argument("count", nargs="?", type=_positive, default=5, metavar="N")
    preview.add_argument(
        "--threshold",
        type=_threshold,
        default=run.THRESHOLD,
        help=f"lowest score kept, {detect.FLOOR} to 1 (default {run.THRESHOLD})",
    )
    preview.add_argument("--checkpoint", metavar="PATH", help="path to sam3.pt (else SAM3_CHECKPOINT)")

    mask = sub.add_parser("mask", help="find objects from data.yaml and write masks", allow_abbrev=False)
    mask.add_argument(
        "--threshold",
        type=_threshold,
        default=run.THRESHOLD,
        help=f"lowest score kept, {detect.FLOOR} to 1 (default {run.THRESHOLD})",
    )
    mask.add_argument("--checkpoint", metavar="PATH", help="path to sam3.pt (else SAM3_CHECKPOINT)")

    box = sub.add_parser("box", help="make YOLO boxes from masks", allow_abbrev=False)
    box.add_argument("--force", action="store_true", help="rewrite boxes for all images with a mask")

    sub.add_parser("visual", help="write work/visual/index.html with masks and boxes", allow_abbrev=False)

    zip_cmd = sub.add_parser("zip", help="pack images, data.yaml and labels into dataset.zip", allow_abbrev=False)
    zip_cmd.add_argument("--mask", action="store_true", help="pack datasets/masks instead of datasets/labels")
    return parser


def main(argv: list[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if not args_list or args_list[0] in ("-h", "--help"):
        print(GUIDE, end="")
        return 0
    parser = _build_parser()
    args = parser.parse_args(args_list)
    if args.command == "help":
        print(GUIDE, end="")
        return 0

    p = Project(Path.cwd())
    try:
        if args.command == "init":
            return _run_init(p)
        if args.command == "doctor":
            return _run_check(p, args.checkpoint)
        if args.command in ("preview", "mask"):
            objects = read_objects(p)
            if not p.images.is_dir():
                raise FileNotFoundError(f"missing datasets/images folder: {p.images}")
            if args.command == "mask":
                check_classes(p, objects)
            ckpt = checkpoint_path(args.checkpoint)
            sam = detect.Sam3(ckpt)
            if args.command == "preview":
                return run.preview(p, sam, objects, args.count, args.threshold)
            return run.mask(p, sam, objects, args.threshold)
        if args.command == "box":
            return labels.box(p, read_objects(p), force=args.force)
        if args.command == "visual":
            return visual.build(p, read_objects(p))
        if args.command == "zip":
            return pack.build(p, read_objects(p), masks=args.mask)
        return _error(f"unknown command: {args.command}")
    except KeyboardInterrupt:
        return 130
    except EOFError as e:
        return _error(str(e) or "unexpected end of file (damaged file, such as sam3.pt)")
    except (OSError, ValueError, RuntimeError, KeyError, pickle.PickleError) as e:
        return _error(str(e))


if __name__ == "__main__":
    sys.exit(main())
