"""Prepare licensed Rasa recordings with true gender/style labels."""
import argparse
import hashlib
import io
import json
import shutil
from collections import Counter
from pathlib import Path
import numpy as np
import soundfile as sf
from .tokenizer import normalize

DATASET = "ai4bharat/Rasa"

def prepare(root, min_seconds=1.0, max_seconds=6.0):
    from datasets import load_dataset, Audio as DatasetAudio
    root = Path(root).resolve()
    root.mkdir(parents=True,exist_ok=True)
    seen = set()
    report = {"source":DATASET,"min_seconds":min_seconds,"max_seconds":max_seconds}
    if shutil.disk_usage(root).free < 3*1024**3:
        raise RuntimeError("Need at least 3 GiB free before downloading; use a clean runtime")
    for split,outname in (("train","train"),("test","val")):
        folder = root / outname
        folder.mkdir(exist_ok=True)
        stream = load_dataset("parquet",
            data_files={split:f"hf://datasets/{DATASET}/Hindi/{split}-*.parquet"},
            split=split,streaming=True,token=True).cast_column("audio",DatasetAudio(decode=False))
        counts = Counter()
        total = seconds = 0
        manifest = root / (outname+".jsonl")
        temporary = manifest.with_suffix(".partial")
        with temporary.open("w",encoding="utf-8") as out:
            for index,row in enumerate(stream,1):
                if index % 500 == 0:
                    print(split,"scanned",index,"kept",total,flush=True)
                    if shutil.disk_usage(root).free < 512*1024**2:
                        raise RuntimeError("Low disk space; existing model backups are unchanged")
                gender = str(row.get("gender","")).strip().lower()
                style = str(row.get("style","")).strip().upper()
                if gender not in ("female","male") or not style or style == "NONE":
                    continue
                text = row.get("text")
                if not isinstance(text,str):
                    continue
                text = normalize(text)
                if not text or len(text)+2 > 220:
                    continue
                audio = (row.get("audio") or {}).get("bytes")
                if not audio:
                    continue
                try:
                    wave,sr = sf.read(io.BytesIO(audio),dtype="float32",always_2d=True)
                    wave = wave.mean(axis=1)
                    duration = len(wave)/sr
                    if not min_seconds <= duration <= max_seconds or not np.isfinite(wave).all():
                        continue
                    if np.max(np.abs(wave)) < 1e-5:
                        continue
                except Exception:
                    continue
                digest = hashlib.sha256(str(sr).encode()+wave.tobytes()).hexdigest()
                if digest in seen:
                    continue
                seen.add(digest)
                filename = folder / (digest+".flac")
                if not filename.exists():
                    tmp = filename.with_suffix(".tmp")
                    sf.write(str(tmp),wave,sr,format="FLAC")
                    tmp.replace(filename)
                record = {"audio":str(filename.relative_to(root)),"text":text,
                          "gender":gender,"style":style,"duration":duration,"sha256":digest}
                out.write(json.dumps(record,ensure_ascii=False)+"\n")
                counts[gender+"|"+style] += 1
                total += 1
                seconds += duration
        if not total:
            raise RuntimeError("No suitable samples in "+split)
        temporary.replace(manifest)
        report[outname] = {"samples":total,"hours":seconds/3600,"groups":dict(counts)}
        print(outname,json.dumps(report[outname],indent=2),flush=True)
    (root/"dataset_metadata.json").write_text(json.dumps(report,indent=2))
    print("Dataset manifests ready:",root,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",required=True)
    p.add_argument("--max-seconds",type=float,default=6.0)
    a=p.parse_args()
    prepare(a.output,max_seconds=a.max_seconds)
