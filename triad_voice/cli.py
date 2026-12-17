"""Command line for the TRIAD project; heavy dependencies are imported lazily."""
import argparse
import json
import os
from pathlib import Path
from .backend import setup
from .data import prepare
from .train import train
from .inference import export, speak, VOICES

def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(prog="triad-voice")
    parser.add_argument("--config", type=Path, default=project / "configs/hindi.json")
    parser.add_argument("--work", type=Path, default=Path(os.environ.get("TRIAD_WORK", str(project / ".work"))))
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("setup")
    sub.add_parser("prepare")
    sub.add_parser("train")
    e = sub.add_parser("export")
    e.add_argument("--upload", action="store_true")
    s = sub.add_parser("speak")
    s.add_argument("--text", required=True)
    s.add_argument("--voice", choices=list(VOICES), default="female")
    s.add_argument("--description")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    if args.command == "setup":
        setup(project, work)
        return
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("Set HF_TOKEN using notebook secrets or environment")
    if args.command == "prepare":
        prepare(config, work)
    elif args.command == "train":
        train(config, work)
    elif args.command == "export":
        export(config, work, upload=args.upload)
    else:
        speak(config, work, args.text, args.voice, args.description)
