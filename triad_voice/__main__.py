import argparse
import json
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(prog="triad-voice")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--config", default="configs/native_hindi.json")
    train.add_argument("--train-manifest", required=True)
    train.add_argument("--val-manifest", required=True)
    train.add_argument("--output", default="models/native")
    train.add_argument("--resume")
    speak = commands.add_parser("speak")
    speak.add_argument("--checkpoint", required=True)
    speak.add_argument("--text", required=True)
    speak.add_argument("--output", default="output.wav")
    args = parser.parse_args()
    if args.command == "train":
        from .train import train
        train(json.loads(Path(args.config).read_text()), args.train_manifest,
              args.val_manifest, args.output, args.resume)
    else:
        from .inference import speak
        speak(args.checkpoint, args.text, args.output)

if __name__ == "__main__":
    main()
