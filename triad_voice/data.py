import json
from pathlib import Path
import torch
from torch.utils.data import Dataset
from .audio import load_wave, spectrogram
from .tokenizer import normalize

def read_manifest(path):
    path = Path(path)
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        text = normalize(row["text"])
        audio = (path.parent / row["audio"]).resolve()
        if not text or not audio.is_file():
            raise ValueError(f"Missing audio or text: {audio}")
        rows.append((audio, text))
    if not rows:
        raise ValueError(f"No examples in {path}")
    return rows

class HindiDataset(Dataset):
    def __init__(self, rows, tokenizer, config):
        self.rows, self.tokenizer, self.cfg = rows, tokenizer, config

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, text = self.rows[index]
        ids = torch.tensor(self.tokenizer.encode(text), dtype=torch.long)
        if len(ids) > self.cfg["max_chars"]:
            raise ValueError(f"Text too long: {path}")
        wave = load_wave(path, self.cfg["sample_rate"])
        if len(wave) > self.cfg["max_seconds"] * self.cfg["sample_rate"]:
            raise ValueError(f"Recording too long: {path}")
        return ids, spectrogram(wave, self.cfg)

def collate(batch, reduction):
    ids, specs = zip(*batch)
    lengths = torch.tensor([len(x) for x in ids])
    frames = torch.tensor([len(x) for x in specs])
    tokens = torch.zeros(len(batch), int(lengths.max()), dtype=torch.long)
    steps = (frames + reduction - 1) // reduction
    t = int(steps.max()) * reduction
    target = torch.zeros(len(batch), t, specs[0].shape[-1])
    for i, (x, y) in enumerate(batch):
        tokens[i, :len(x)] = x
        target[i, :len(y)] = y
    return tokens, lengths, target, frames, steps
