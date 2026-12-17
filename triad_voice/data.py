"""Prepare duration-filtered Hindi speech with available descriptive metadata."""
import io
from collections import Counter

def field(row, *names):
    return next((row[k].strip() for k in names
                 if isinstance(row.get(k), str) and row[k].strip()), "")

def prepare(config, work):
    import soundfile as sf
    from datasets import Audio, Dataset, load_dataset
    out = work / "dataset"
    out.mkdir(parents=True, exist_ok=True)
    for split, limit in (("train", config["train_samples"]), ("test", config["eval_samples"])):
        stream = load_dataset(
            "parquet",
            data_files={split: "hf://datasets/" + config["dataset"] + "/Hindi/" + split + "-*.parquet"},
            split=split, streaming=True, token=True,
        ).cast_column("audio", Audio(decode=False))
        rows = []
        for row in stream.shuffle(seed=config["seed"], buffer_size=128):
            text = field(row, "text", "transcript", "transcription", "sentence",
                         "normalized_text", "normalized", "verbatim", "raw_text")
            audio = (row.get("audio") or {}).get("bytes")
            if not text or not audio:
                continue
            try:
                duration = sf.info(io.BytesIO(audio)).duration
            except Exception:
                continue
            if not config["min_duration"] <= duration <= config["max_duration"]:
                continue
            gender = field(row, "gender", "speaker_gender").lower()
            style = field(row, "emotion", "style", "speaking_style", "speech_style")
            description = "A speaker delivers Hindi speech."
            if gender in ("male", "female"):
                description = f"A {gender} speaker delivers Hindi speech."
            if style:
                description += f" Speaking style: {style}."
            rows.append({"audio": {"bytes": audio, "path": None},
                         "text": text, "description": description})
            if len(rows) % 100 == 0:
                print(split, len(rows), "/", limit, flush=True)
            if len(rows) >= limit:
                break
        if len(rows) != limit:
            raise RuntimeError(f"Only {len(rows)} valid {split} examples; expected {limit}")
        ds = Dataset.from_list(rows).cast_column("audio", Audio(decode=False))
        ds.to_parquet(str(out / (split + ".parquet")))
        print(split, len(ds), "descriptions:", Counter(ds["description"]))
    (out / "settings.json").write_text(__import__("json").dumps(
        {k: config[k] for k in ("dataset","train_samples","eval_samples","min_duration","max_duration","seed")}, indent=2))
