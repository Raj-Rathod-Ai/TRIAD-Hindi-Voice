import json
from pathlib import Path
import torch
from torch.utils.data import Dataset, Sampler
from .audio import load_wave,spectrogram
from .data import collate
from .tokenizer import normalize

def read_rows(path):
    path=Path(path)
    rows=[]
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row=json.loads(line)
        row["audio"]=str((path.parent/row["audio"]).resolve())
        row["text"]=normalize(row["text"])
        if not row["text"] or not Path(row["audio"]).is_file():
            raise ValueError("Invalid manifest entry")
        rows.append(row)
    if not rows:
        raise ValueError("Empty manifest: "+str(path))
    return rows

class ExpressiveDataset(Dataset):
    def __init__(self,rows,tokenizer,cfg,classes):
        self.rows,self.tokenizer,self.cfg,self.classes=rows,tokenizer,cfg,classes
    def __len__(self):
        return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]
        ids=torch.tensor(self.tokenizer.encode(r["text"]),dtype=torch.long)
        wave=load_wave(r["audio"],self.cfg["sample_rate"])
        # Allow one sample of resampling rounding error.
        if len(ids)>self.cfg["max_chars"] or len(wave)>round(self.cfg["max_seconds"]*self.cfg["sample_rate"])+1:
            raise ValueError("Input exceeds configured limit: "+r["audio"])
        return ids,spectrogram(wave,self.cfg),self.classes["gender"].index(r["gender"]),self.classes["style"].index(r["style"])

def collate_v2(batch,reduction):
    basic=collate([(x,y) for x,y,_,_ in batch],reduction)
    return (*basic,torch.tensor([x[2] for x in batch]),torch.tensor([x[3] for x in batch]))

class BalancedSampler(Sampler):
    """Deterministic shared draws sharded across ranks; equal step counts."""
    def __init__(self,weights,rank,world,seed):
        self.weights=torch.as_tensor(weights,dtype=torch.double)
        self.rank,self.world,self.seed,self.epoch=rank,world,seed,0
        self.size=(len(weights)+world-1)//world
    def set_epoch(self,epoch):
        self.epoch=epoch
    def __len__(self):
        return self.size
    def __iter__(self):
        gen=torch.Generator().manual_seed(self.seed+self.epoch)
        ids=torch.multinomial(self.weights,self.size*self.world,replacement=True,generator=gen)
        return iter(ids[self.rank::self.world].tolist())
