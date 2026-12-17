"""Resume to an absolute acoustic or vocoder target, not additional epochs."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
import torch

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--kind",choices=["acoustic","vocoder"],default="acoustic")
    p.add_argument("--target",type=int,required=True)
    p.add_argument("--lr",type=float,required=True)
    p.add_argument("--dataset",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--hub-repo",required=True)
    p.add_argument("--warm-start")
    p.add_argument("--batch-size",type=int)
    p.add_argument("--fp32",action="store_true")
    p.add_argument("--reviewed-plateau",action="store_true",help="Continue after manually reviewing plateau; does not erase best checkpoint")
    a=p.parse_args()
    out=Path(a.output).resolve(); out.mkdir(parents=True,exist_ok=True)
    latest=out/"latest.pt"
    state=torch.load(latest,map_location="cpu",weights_only=True) if latest.exists() else None
    acoustic=a.kind=="acoustic"
    default="configs/expressive_hindi.json" if acoustic else "configs/vocoder.json"
    cfg=dict(state["config"]) if state else json.loads(Path(default).read_text())
    epoch=state["epoch"] if state else 0
    if a.target<=epoch:
        print("Target already reached:",epoch); return
    if acoustic and state and state.get("bad_epochs",0)>=cfg.get("patience",8) and not a.reviewed_plateau:
        print("Previous run reached early stopping. Review validation and generated samples before extending."); return
    cfg.update(epochs=a.target-epoch,learning_rate=a.lr,backup_every=1)
    if a.batch_size: cfg["batch_size"]=a.batch_size
    if a.fp32 and acoustic: cfg["amp"]=False
    if not torch.cuda.is_available(): raise RuntimeError("Enable GPU")
    path=out/"run_config.json"; path.write_text(json.dumps(cfg,indent=2))
    cmd=[sys.executable]
    if acoustic:
        cmd+=["-m","torch.distributed.run","--standalone",f"--nproc_per_node={torch.cuda.device_count()}"]
    cmd+=["-m","triad_voice.v2_train" if acoustic else "triad_voice.vocoder_train",
        "--config",str(path),"--dataset",a.dataset,"--output",str(out),"--hub-repo",a.hub_repo]
    if state: cmd+=["--resume",str(latest)]
    elif acoustic:
        if not a.warm_start: raise ValueError("Supply V1 warm start or restore V2 latest.pt first")
        cmd+=["--warm-start",a.warm_start]
    print("Current epoch:",epoch,"target:",a.target,"additional:",cfg["epochs"],flush=True)
    subprocess.run(cmd,check=True)
if __name__=="__main__": main()
