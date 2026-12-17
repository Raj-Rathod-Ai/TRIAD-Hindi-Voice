"""Train the native vocoder from real audio, with separate resumable checkpoints."""
import argparse
import json
import os
import random
import subprocess
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader,Dataset
from .audio import load_wave,spectrogram
from .v2_data import read_rows
from .vocoder import NeuralVocoder,MultiScaleDiscriminator,spectral_loss

class Crops(Dataset):
    def __init__(self,rows,cfg,training):
        self.rows,self.cfg,self.training=rows,cfg,training
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        c=self.cfg
        x=load_wave(self.rows[i]["audio"],c["sample_rate"])
        n=c["segment_frames"]*c["hop"]
        if len(x)<n: x=F.pad(x,(0,n-len(x)))
        last=len(x)-n
        start=random.randint(0,last) if self.training else last//2
        x=x[start:start+n]
        s=spectrogram(x,c)[:c["segment_frames"]]
        return s,x[None]

def atomic(path,state):
    tmp=path.with_suffix(".tmp")
    torch.save(state,tmp)
    os.replace(tmp,path)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",default="configs/vocoder.json")
    p.add_argument("--dataset",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--resume")
    p.add_argument("--hub-repo")
    a=p.parse_args()
    c=json.loads(Path(a.config).read_text())
    torch.manual_seed(c["seed"])
    random.seed(c["seed"])
    if not torch.cuda.is_available(): raise RuntimeError("GPU required")
    device=torch.device("cuda:0")
    root=Path(a.dataset)
    out=Path(a.output)
    out.mkdir(parents=True,exist_ok=True)
    train,val=read_rows(root/"train.jsonl"),read_rows(root/"val.jsonl")
    if {r["audio"] for r in train}&{r["audio"] for r in val}: raise ValueError("Split overlap")
    if {r["sha256"] for r in train if "sha256" in r}&{r["sha256"] for r in val if "sha256" in r}: raise ValueError("Audio duplicate across splits")
    train_loader=DataLoader(Crops(train,c,True),batch_size=c["batch_size"],shuffle=True,
        num_workers=c["workers"],pin_memory=True)
    val_loader=DataLoader(Crops(val,c,False),batch_size=c["batch_size"],num_workers=c["workers"])
    g,d=NeuralVocoder(c).to(device),MultiScaleDiscriminator().to(device)
    og=torch.optim.AdamW(g.parameters(),lr=c["learning_rate"],betas=(0.8,0.99))
    od=torch.optim.AdamW(d.parameters(),lr=c["learning_rate"],betas=(0.8,0.99))
    start,best=0,float("inf")
    if a.resume:
        state=torch.load(a.resume,map_location="cpu",weights_only=True)
        for k in ("sample_rate","n_fft","hop","channels","upsample","segment_frames"):
            if state["config"][k]!=c[k]: raise ValueError("Vocoder resume mismatch: "+k)
        g.load_state_dict(state["generator"])
        d.load_state_dict(state["discriminator"])
        og.load_state_dict(state["optimizer_g"])
        od.load_state_dict(state["optimizer_d"])
        for opt in (og,od):
            for group in opt.param_groups: group["lr"]=c["learning_rate"]
        start,best=state["epoch"],state["best_loss"]
    api=None
    if a.hub_repo:
        from huggingface_hub import HfApi
        api=HfApi()
        api.create_repo(a.hub_repo,private=True,exist_ok=True)
        if not api.model_info(a.hub_repo).private: raise RuntimeError("Expected private repository")
    commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    print("Vocoder parameters:",sum(p.numel() for p in g.parameters()),"train clips:",len(train),flush=True)
    for epoch in range(start+1,start+c["epochs"]+1):
        g.train(); d.train()
        adversarial=epoch>c["adversarial_after"]
        for i,(spec,real) in enumerate(train_loader,1):
            spec,real=spec.to(device),real.to(device)
            fake=g(spec)
            if adversarial:
                od.zero_grad(set_to_none=True)
                dr,df=d(real),d(fake.detach())
                dl=sum((F.relu(1-r).mean()+F.relu(1+f).mean()) for (r,_),(f,_) in zip(dr,df))
                if not torch.isfinite(dl): raise RuntimeError("Nonfinite discriminator loss")
                dl.backward()
                torch.nn.utils.clip_grad_norm_(d.parameters(),10)
                od.step()
            og.zero_grad(set_to_none=True)
            loss=spectral_loss(fake,real)
            if adversarial:
                for par in d.parameters(): par.requires_grad_(False)
                with torch.no_grad(): real_features=d(real)
                fake_features=d(fake)
                adv=sum(-f.mean() for f,_ in fake_features)
                fm=sum((x-y).abs().mean() for (_,rf),(_,ff) in zip(real_features,fake_features) for x,y in zip(rf,ff))
                loss=loss+0.1*adv+0.5*fm
            if not torch.isfinite(loss): raise RuntimeError("Nonfinite generator loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(g.parameters(),10)
            og.step()
            for par in d.parameters(): par.requires_grad_(True)
            if i%100==0: print(f"vocoder epoch {epoch} batch {i}/{len(train_loader)} loss {loss.item():.4f}",flush=True)
        g.eval()
        total=count=0
        with torch.no_grad():
            for spec,real in val_loader:
                spec,real=spec.to(device),real.to(device)
                v=spectral_loss(g(spec),real)
                total+=v.item()*len(spec); count+=len(spec)
        value=total/count
        import math
        if not math.isfinite(value): raise RuntimeError("Nonfinite validation")
        improved=value<best
        best=min(best,value)
        state={"generator":g.state_dict(),"discriminator":d.state_dict(),
               "optimizer_g":og.state_dict(),"optimizer_d":od.state_dict(),
               "config":c,"epoch":epoch,"best_loss":best,"validation_loss":value,"git_commit":commit}
        atomic(out/"latest.pt",state)
        if improved:
            atomic(out/"best.pt",{"generator":g.state_dict(),"config":c,"epoch":epoch,
                "validation_loss":value,"git_commit":commit})
        (out/"training_metadata.json").write_text(json.dumps({"epoch":epoch,"validation_loss":value,
            "best_loss":best,"git_commit":commit,"config":c,"train_clips":len(train),"val_clips":len(val)},indent=2))
        print(f"vocoder epoch {epoch} validation spectral loss {value:.5f}",flush=True)
        if api and (epoch%c["backup_every"]==0 or epoch==start+c["epochs"]):
            try:
                r=api.upload_folder(repo_id=a.hub_repo,folder_path=str(out),path_in_repo="vocoder",
                    allow_patterns=["latest.pt","best.pt","training_metadata.json"],commit_message=f"Native vocoder epoch {epoch}")
                print("Vocoder backup:",r.commit_url,flush=True)
            except Exception as e:
                print("Vocoder backup failed; local files retained:",type(e).__name__,flush=True)

if __name__=="__main__": main()
