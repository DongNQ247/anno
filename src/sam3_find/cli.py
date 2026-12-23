"""Command-line interface for sam3-find."""

import argparse
import pickle
import shlex
import sys
from pathlib import Path

from sam3_find import check, detect, run
from sam3_find.project import Project, checkpoint_path, parse_objects

OLD_COMMANDS = ("run", "preview", "doctor", "init", "compile")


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


def _old_command_message(objects: list[str]) -> str:
    cmd = objects[0]
    if cmd == "run":
        rest = " ".join(shlex.quote(arg) for arg in objects[1:]) or "OBJECT"
        return f"'{cmd}' is not a subcommand; use: sam3-find {rest}"
    if cmd == "preview":
        return f"'{cmd}' is not a subcommand; use: sam3-find OBJECT --preview N"
    if cmd == "doctor":
        return f"'{cmd}' is not a subcommand; use: sam3-find --check"
    return f"'{cmd}' is not needed; use: sam3-find OBJECT"


def _error(message: str) -> int:
    print(f"error: {' '.join(message.split())}", file=sys.stderr)
    return 1


def _run_check(p: Project, checkpoint: str | None) -> int:
    tags = {"ok": "[ok]", "warn": "[warn]", "fail": "[fail]"}
    results = check.check(p, checkpoint)
    for item in results:
        print(f"{tags[item.status]} {item.name}: {item.message}")
    return 1 if any(item.status == "fail" for item in results) else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sam3-find")
    parser.add_argument("objects", nargs="*", metavar="OBJECT", help="object names to find (also class names)")
    parser.add_argument(
        "--threshold",
        type=_threshold,
        default=run.THRESHOLD,
        help=f"lowest score kept, {detect.FLOOR} to 1 (default {run.THRESHOLD})",
    )
    parser.add_argument("--preview", type=_positive, metavar="N", help="draw boxes on the first N images, no labels")
    parser.add_argument("--checkpoint", metavar="PATH", help="path to sam3.pt (else SAM3_CHECKPOINT)")
    parser.add_argument("--check", action="store_true", help="check GPU, checkpoint and datasets/images")
    args = parser.parse_args(argv)

    objects: list[str] = []
    if args.check:
        if args.objects or args.preview is not None:
            parser.error("--check does not take OBJECT or --preview")
    elif not args.objects:
        parser.error("give at least one OBJECT, or use --check")
    else:
        trimmed = [value.strip() for value in args.objects]
        if trimmed[0] in OLD_COMMANDS:
            parser.error(_old_command_message(trimmed))
        try:
            objects = parse_objects(trimmed)
        except ValueError as e:
            parser.error(str(e))

    p = Project(Path.cwd())
    try:
        if args.check:
            return _run_check(p, args.checkpoint)
        if not p.images.is_dir():
            raise FileNotFoundError(f"missing datasets/images folder: {p.images}")
        ckpt = checkpoint_path(args.checkpoint)
        sam = detect.Sam3(ckpt)
        if args.preview is not None:
            return run.preview(p, sam, objects, args.preview, args.threshold)
        return run.label(p, sam, objects, args.threshold)
    except KeyboardInterrupt:
        return 130
    except EOFError as e:
        return _error(str(e) or "unexpected end of file (damaged file, such as sam3.pt)")
    except (OSError, ValueError, RuntimeError, KeyError, pickle.PickleError) as e:
        return _error(str(e))


if __name__ == "__main__":
    sys.exit(main())
