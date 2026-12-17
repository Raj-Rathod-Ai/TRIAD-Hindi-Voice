import json
import os
import random
from functools import partial
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from .data import HindiDataset, collate, read_manifest
from .model import TriadTTS
from .tokenizer import Tokenizer

def loss_fn(model, batch, device, guide_weight):
    ids, lengths, target, frames, steps = (x.to(device) for x in batch)
    pred, stops, attention = model(ids, lengths, target)
    mask = torch.arange(target.shape[1], device=device)[None, :] < frames[:, None]
    spec_loss = ((pred - target).abs() * mask[:, :, None]).sum() / (mask.sum() * target.shape[-1])
    positions = torch.arange(stops.shape[1], device=device)[None, :]
    valid = positions < steps[:, None]
    stop_target = (positions == (steps[:, None] - 1)).float()
    bce = F.binary_cross_entropy_with_logits(stops, stop_target, reduction="none")
    stop_loss = (bce * valid * (1 + 4 * stop_target)).sum() / valid.sum()
    s = positions.float() / steps[:, None].clamp_min(1)
    x = torch.arange(ids.shape[1], device=device)[None, :].float() / lengths[:, None].clamp_min(1)
    guide = 1 - torch.exp(-((s[:, :, None] - x[:, None, :]) ** 2) / 0.08)
    guide_loss = (attention * guide * valid[:, :, None]).sum() / valid.sum()
    return spec_loss + 0.1 * stop_loss + guide_weight * guide_loss

def save(path, model, tokenizer, cfg, epoch, loss, best):
    temp = path.with_suffix(".tmp")
    torch.save({"weights": model.state_dict(), "vocab": tokenizer.vocab,
                "config": cfg, "epoch": epoch, "validation_loss": loss, "best_loss": best}, temp)
    os.replace(temp, path)

def train(cfg, train_manifest, val_manifest, output, resume=None):
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    train_rows, val_rows = read_manifest(train_manifest), read_manifest(val_manifest)
    if {p for p, _ in train_rows} & {p for p, _ in val_rows}:
        raise ValueError("Training and validation audio paths overlap")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    start, best = 0, float("inf")
    if resume:
        checkpoint = torch.load(resume, map_location="cpu", weights_only=True)
        for key in ("hidden","attention","n_fft","hop","reduction","sample_rate"):
            if cfg[key] != checkpoint["config"][key]:
                raise ValueError("Resume configuration mismatch: " + key)
        tokenizer = Tokenizer(checkpoint["vocab"])
        start = checkpoint["epoch"]
        best = checkpoint.get("best_loss", float("inf"))
    else:
        tokenizer = Tokenizer.fit(t for _, t in train_rows)
    model = TriadTTS(len(tokenizer), cfg).to(device)
    if resume:
        model.load_state_dict(checkpoint["weights"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"])
    loaders = [DataLoader(HindiDataset(rows, tokenizer, cfg), batch_size=cfg["batch_size"],
                          shuffle=(i == 0), collate_fn=partial(collate, reduction=cfg["reduction"]))
               for i, rows in enumerate((train_rows, val_rows))]
    print("Device:", device, "parameters:", sum(p.numel() for p in model.parameters()), flush=True)
    for epoch in range(start + 1, start + cfg["epochs"] + 1):
        totals = []
        for training, loader in zip((True, False), loaders):
            model.train(training)
            total = count = 0
            with torch.set_grad_enabled(training):
                for i, batch in enumerate(loader):
                    if training:
                        optimizer.zero_grad(set_to_none=True)
                    loss = loss_fn(model, batch, device, cfg["guide_weight"])
                    if not torch.isfinite(loss):
                        raise RuntimeError("Non-finite loss")
                    if training:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                    total += loss.item() * batch[0].shape[0]
                    count += batch[0].shape[0]
                    if training and (i + 1) % 20 == 0:
                        print(f"epoch {epoch} batch {i+1}/{len(loader)} loss {loss.item():.4f}", flush=True)
            totals.append(total / count)
        tr, val = totals
        improved = val < best
        best = min(best, val)
        if improved:
            save(output / "best.pt", model, tokenizer, cfg, epoch, val, best)
        save(output / "latest.pt", model, tokenizer, cfg, epoch, val, best)
        print(f"epoch {epoch}: train={tr:.4f} val={val:.4f}", flush=True)
