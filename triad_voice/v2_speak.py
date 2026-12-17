"""Synthesize a supported gender/style combination from V2 weights."""
import argparse
import math
from pathlib import Path
import soundfile as sf
import torch
from .audio import reconstruct
from .tokenizer import Tokenizer
from .v2_model import ExpressiveTTS

@torch.inference_mode()
def speak(checkpoint,text,gender,style,output,speed=1.0,seed=42):
    state=torch.load(checkpoint,map_location="cpu",weights_only=True)
    cfg,classes=state["config"],state["classes"]
    gender,style=gender.lower(),style.upper()
    if gender not in classes["gender"] or style not in classes["style"]:
        raise ValueError(f"Supported labels: {classes}")
    tokenizer=Tokenizer(state["vocab"])
    ids=tokenizer.encode(text)
    if 1 in ids or len(ids)>cfg["max_chars"]:
        raise ValueError("Unknown character or utterance too long")
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=ExpressiveTTS(len(tokenizer),cfg,len(classes["gender"]),len(classes["style"]))
    model.load_state_dict(state["weights"])
    model.to(device).eval()
    torch.manual_seed(seed)
    steps=math.ceil(cfg["max_seconds"]*cfg["sample_rate"]/cfg["hop"]/cfg["reduction"])
    spec=model.generate(torch.tensor([ids],device=device),torch.tensor([len(ids)],device=device),
                        torch.tensor([classes["gender"].index(gender)],device=device),
                        torch.tensor([classes["style"].index(style)],device=device),steps,cfg["stop_threshold"])
    if not 0.75<=speed<=1.25: raise ValueError("Speed must be 0.75–1.25")
    if speed!=1.0:
        # Spectrogram-time interpolation, not a learned prosody controller.
        spec=torch.nn.functional.interpolate(spec.T[None],size=max(2,round(len(spec)/speed)),
                                             mode="linear",align_corners=False)[0].T
    wave=reconstruct(spec,cfg).cpu().numpy()
    path=Path(output)
    path.parent.mkdir(parents=True,exist_ok=True)
    sf.write(str(path),wave,cfg["sample_rate"])
    print(path,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--text",required=True)
    p.add_argument("--gender",choices=["female","male"],required=True)
    p.add_argument("--style",default="CONV")
    p.add_argument("--speed",type=float,default=1.0)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    speak(a.checkpoint,a.text,a.gender,a.style,a.output,a.speed)
