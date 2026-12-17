"""Native expressive training with DDP, class balancing and recovery."""
import argparse
import json
import os
import math
import hashlib
import subprocess
from pathlib import Path
from collections import Counter,defaultdict
from datetime import timedelta
from functools import partial
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from .tokenizer import Tokenizer
from .v2_model import ExpressiveTTS,warm_start
from .v2_data import read_rows,ExpressiveDataset,collate_v2,BalancedSampler

def per_example_loss(model,batch,device,guide_weight,sampling=0.0):
    ids,lengths,target,frames,steps,gender,style=(x.to(device) for x in batch)
    raw,pred,stops,att=model(ids,lengths,target,gender,style,frames,sampling)
    raw,pred,stops,att=raw.float(),pred.float(),stops.float(),att.float()
    mask=torch.arange(target.shape[1],device=device)[None,:]<frames[:,None]
    den=frames.clamp_min(1)*target.shape[-1]
    spectral=((raw-target).abs()*mask[:,:,None]).sum((1,2))/den
    refined=((pred-target).abs()*mask[:,:,None]).sum((1,2))/den
    pos=torch.arange(stops.shape[1],device=device)[None,:]
    valid=pos<steps[:,None]
    end=(pos==steps[:,None]-1).float()
    bce=F.binary_cross_entropy_with_logits(stops,end,reduction="none")
    stop=(bce*valid*(1+4*end)).sum(1)/steps.clamp_min(1)
    s=pos.float()/steps[:,None].clamp_min(1)
    x=torch.arange(ids.shape[1],device=device)[None,:].float()/lengths[:,None].clamp_min(1)
    guide=1-torch.exp(-((s[:,:,None]-x[:,None,:])**2)/0.08)
    align=(att*guide*valid[:,:,None]).sum((1,2))/steps.clamp_min(1)
    return (spectral+refined)*0.5+0.1*stop+guide_weight*align

def atomic_save(path,state):
    tmp=path.with_suffix(".tmp")
    torch.save(state,tmp)
    os.replace(tmp,path)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",default="configs/expressive_hindi.json")
    p.add_argument("--dataset",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--warm-start")
    p.add_argument("--resume")
    p.add_argument("--hub-repo")
    a=p.parse_args()
    cfg=json.loads(Path(a.config).read_text())
    rank=int(os.environ.get("RANK","0"))
    world=int(os.environ.get("WORLD_SIZE","1"))
    local=int(os.environ.get("LOCAL_RANK","0"))
    if not torch.cuda.is_available():
        raise RuntimeError("Enable GPU training")
    torch.cuda.set_device(local)
    device=torch.device("cuda",local)
    if world>1:
        dist.init_process_group("nccl",timeout=timedelta(hours=1))
    torch.manual_seed(cfg["seed"]+rank)
    out=Path(a.output)
    out.mkdir(parents=True,exist_ok=True)
    data=Path(a.dataset)
    source_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    manifest_hashes={name:hashlib.sha256((data/name).read_bytes()).hexdigest() for name in ("train.jsonl","val.jsonl")}
    train=read_rows(data/"train.jsonl")
    val=read_rows(data/"val.jsonl")
    if {r["audio"] for r in train}&{r["audio"] for r in val}:
        raise ValueError("Train/validation audio path overlap")
    if {r["sha256"] for r in train if "sha256" in r}&{r["sha256"] for r in val if "sha256" in r}:
        raise ValueError("Train/validation audio duplicate")
    classes={key:sorted({r[key] for r in train}) for key in ("gender","style")}
    if set(classes["gender"])!={"female","male"}:
        raise ValueError("Both male and female labels must exist")
    val=[r for r in val if all(r[k] in classes[k] for k in classes)]
    if not val:
        raise ValueError("No validation rows with known labels")
    counts=Counter((r["gender"],r["style"]) for r in train)
    max_count=max(counts.values())
    weights=[min(3.0,math.sqrt(max_count/counts[(r["gender"],r["style"])])) for r in train]
    old=torch.load(a.warm_start,map_location="cpu",weights_only=True) if a.warm_start and not a.resume else None
    resumed=torch.load(a.resume,map_location="cpu",weights_only=True) if a.resume else None
    tokenizer=Tokenizer.fit(r["text"] for r in train)
    if old:
        for k in ("hidden","attention","n_fft","hop","reduction","sample_rate"):
            if old["config"][k]!=cfg[k]:
                raise ValueError("V1 config mismatch: "+k)
        tokenizer=Tokenizer(old["vocab"]+[c for c in tokenizer.vocab if c not in old["vocab"]])
    if resumed:
        if resumed.get("manifest_hashes") and resumed["manifest_hashes"]!=manifest_hashes:
            raise ValueError("Dataset changed; use a separate fine-tune run")
        if resumed["classes"]!=classes:
            raise ValueError("Resume label set changed")
        for k in ("hidden","attention","n_fft","hop","reduction","sample_rate","condition_dim","postnet_channels"):
            if resumed["config"][k]!=cfg[k]:
                raise ValueError("Resume config mismatch: "+k)
        tokenizer=Tokenizer(resumed["vocab"])
        if any(1 in tokenizer.encode(r["text"]) for r in train):
            raise ValueError("New characters in resumed data; use a new warm-start migration")
    raw=ExpressiveTTS(len(tokenizer),cfg,len(classes["gender"]),len(classes["style"]))
    if old:
        transferred=warm_start(raw,old,tokenizer.vocab)
        if rank==0: print("V1 tensors and token rows transferred:",transferred,flush=True)
    if resumed:
        raw.load_state_dict(resumed["weights"])
    raw.to(device)
    model=DDP(raw,device_ids=[local]) if world>1 else raw
    optimizer=torch.optim.AdamW(raw.parameters(),lr=cfg["learning_rate"])
    amp=bool(cfg["amp"])
    scaler=torch.amp.GradScaler("cuda",enabled=amp)
    start=0
    best=float("inf")
    bad=0
    if resumed:
        optimizer.load_state_dict(resumed["optimizer"])
        for group in optimizer.param_groups: group["lr"]=cfg["learning_rate"]
        if resumed.get("scaler"): scaler.load_state_dict(resumed["scaler"])
        start,best,bad=resumed["epoch"],resumed["best_loss"],resumed.get("bad_epochs",0)
        if resumed.get("torch_rng_state") is not None and world==1:
            torch.set_rng_state(resumed["torch_rng_state"])
    sampler=BalancedSampler(weights,rank,world,cfg["seed"])
    collator=partial(collate_v2,reduction=cfg["reduction"])
    loader=DataLoader(ExpressiveDataset(train,tokenizer,cfg,classes),batch_size=cfg["batch_size"],
                      sampler=sampler,collate_fn=collator,num_workers=cfg["workers"],pin_memory=True)
    val_loader=DataLoader(ExpressiveDataset(val,tokenizer,cfg,classes),batch_size=cfg["batch_size"],
                          collate_fn=collator,num_workers=cfg["workers"]) if rank==0 else None
    api=None
    if rank==0 and a.hub_repo:
        from huggingface_hub import HfApi
        api=HfApi()
        api.create_repo(a.hub_repo,private=True,exist_ok=True)
        if not api.model_info(a.hub_repo).private: raise RuntimeError("Expected private model repository")
    if rank==0:
        print("GPU ranks:",world,"parameters:",sum(p.numel() for p in raw.parameters()),
              "train:",len(train),"val:",len(val),"classes:",classes,flush=True)
    for epoch in range(start+1,start+cfg["epochs"]+1):
        sampler.set_epoch(epoch)
        model.train()
        totals=torch.zeros(2,device=device)
        sampling=min(0.15,max(0.0,(epoch-2)*0.015))
        for i,batch in enumerate(loader,1):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.float16,enabled=amp):
                losses=per_example_loss(model,batch,device,cfg["guide_weight"],sampling)
                loss=losses.mean()
            finite=torch.isfinite(loss).int()
            if world>1: dist.all_reduce(finite,op=dist.ReduceOp.MIN)
            if not finite.item(): raise RuntimeError("Non-finite loss; retry with amp=false")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(raw.parameters(),1.0)
            scaler.step(optimizer)
            scaler.update()
            totals[0]+=losses.detach().sum()
            totals[1]+=len(losses)
            if rank==0 and i%50==0: print(f"epoch {epoch} batch {i}/{len(loader)} loss {loss.item():.4f}",flush=True)
        if world>1: dist.all_reduce(totals)
        stop=torch.zeros(1,device=device,dtype=torch.int)
        if rank==0:
            raw.eval()
            sums=defaultdict(float)
            ns=Counter()
            with torch.no_grad():
                for batch in val_loader:
                    losses=per_example_loss(raw,batch,device,cfg["guide_weight"]).cpu().tolist()
                    for loss,g,s in zip(losses,batch[-2].tolist(),batch[-1].tolist()):
                        k=classes["gender"][g]+"|"+classes["style"][s]
                        sums[k]+=loss
                        ns[k]+=1
            value=sum(sums.values())/sum(ns.values())
            if not math.isfinite(value): raise RuntimeError("Non-finite validation")
            improved=value<best
            best=min(best,value)
            bad=0 if improved else bad+1
            state={"weights":raw.state_dict(),"vocab":tokenizer.vocab,"classes":classes,"config":cfg,
                   "epoch":epoch,"validation_loss":value,"best_loss":best,"bad_epochs":bad,
                   "optimizer":optimizer.state_dict(),"scaler":scaler.state_dict(),
                   "git_commit":source_commit,"manifest_hashes":manifest_hashes,"torch_rng_state":torch.get_rng_state()}
            atomic_save(out/"latest.pt",state)
            if improved:
                atomic_save(out/"best.pt",{k:v for k,v in state.items() if k not in ("optimizer","scaler","torch_rng_state")})
            metrics={"project":"TRIAD Native V2","epoch":epoch,"validation_loss":value,
                     "best_loss":best,"train_loss":(totals[0]/totals[1]).item(),
                     "validation_by_group":{k:sums[k]/ns[k] for k in ns},
                     "validation_counts":dict(ns),"train_counts":{"|".join(k):v for k,v in counts.items()},
                     "classes":classes,"git_commit":source_commit,"manifest_hashes":manifest_hashes,"config":cfg,"architecture":"conditioned native GRU with spectral refinement",
                     "dataset":"AI4Bharat Rasa Hindi when using the provided preparation script"}
            (out/"training_metadata.json").write_text(json.dumps(metrics,indent=2))
            print(json.dumps(metrics,ensure_ascii=False),flush=True)
            stop[0]=int(bad>=cfg["patience"])
            if api and (epoch%cfg["backup_every"]==0 or epoch==start+cfg["epochs"] or stop.item()):
                try:
                    r=api.upload_folder(repo_id=a.hub_repo,folder_path=str(out),
                        allow_patterns=["latest.pt","best.pt","training_metadata.json"],
                        commit_message=f"TRIAD V2 epoch {epoch}")
                    print("Private backup:",r.commit_url,flush=True)
                except Exception as e:
                    print("Upload failed; local checkpoint preserved:",type(e).__name__,flush=True)
        if world>1: dist.broadcast(stop,src=0)
        if stop.item(): break
    if world>1: dist.destroy_process_group()

if __name__=="__main__":
    main()
