"""Persistent native speech engine with optional learned vocoder."""
import math
import re
import threading
import time
import numpy as np
import torch
from .tokenizer import Tokenizer,normalize
from .v2_model import ExpressiveTTS
from .audio import reconstruct
from .vocoder import NeuralVocoder

class VoiceEngine:
    def __init__(self,acoustic,vocoder=None,device=None):
        self.device=torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        a=torch.load(acoustic,map_location="cpu",weights_only=True)
        self.cfg=a["config"]
        self.classes=a["classes"]
        self.tokenizer=Tokenizer(a["vocab"])
        self.model=ExpressiveTTS(len(self.tokenizer),self.cfg,len(self.classes["gender"]),len(self.classes["style"]))
        self.model.load_state_dict(a["weights"])
        self.model.to(self.device).eval()
        self.vocoder=None
        self.rate=self.cfg["sample_rate"]
        self.lock=threading.Lock()
        if vocoder:
            v=torch.load(vocoder,map_location="cpu",weights_only=True)
            for k in ("sample_rate","n_fft","hop"):
                if v["config"][k]!=self.cfg[k]: raise ValueError("Incompatible vocoder: "+k)
            self.vocoder=NeuralVocoder(v["config"])
            self.vocoder.load_state_dict(v["generator"])
            self.vocoder.to(self.device).eval()

    def chunks(self,text,limit=65):
        text=normalize(text)
        if not text or len(text)>1200: raise ValueError("Text length must be 1–1200 characters")
        limit=min(limit,self.cfg["max_chars"]-2)
        for part in re.findall(r"[^।!?\.]+[।!?\.]?|[।!?\.]+",text):
            words=part.split()
            chunk=""
            for word in words:
                if len(word)>limit: raise ValueError("A word exceeds the segment limit")
                candidate=(chunk+" "+word).strip()
                if len(candidate)>limit:
                    yield chunk
                    chunk=word
                else: chunk=candidate
            if chunk: yield chunk

    @torch.inference_mode()
    def synthesize(self,text,gender="female",style="CONV",speed=1.0):
        gender,style=gender.lower(),style.upper()
        if gender not in self.classes["gender"] or style not in self.classes["style"]:
            raise ValueError("Unsupported gender/style")
        if not 0.75<=speed<=1.25: raise ValueError("Speed must be 0.75–1.25")
        ids=self.tokenizer.encode(text)
        if 1 in ids or len(ids)>self.cfg["max_chars"]: raise ValueError("Unknown character or text too long")
        steps=math.ceil(self.cfg["max_seconds"]*self.rate/self.cfg["hop"]/self.cfg["reduction"])
        with self.lock:
            start=time.perf_counter()
            spec=self.model.generate(torch.tensor([ids],device=self.device),torch.tensor([len(ids)],device=self.device),
                torch.tensor([self.classes["gender"].index(gender)],device=self.device),
                torch.tensor([self.classes["style"].index(style)],device=self.device),steps,self.cfg["stop_threshold"])
            if speed!=1.0:
                spec=torch.nn.functional.interpolate(spec.T[None],size=max(2,round(len(spec)/speed)),
                    mode="linear",align_corners=False)[0].T
            if self.vocoder is not None: wave=self.vocoder(spec[None])[0,0]
            else: wave=reconstruct(spec,self.cfg)
            if not torch.isfinite(wave).all(): raise RuntimeError("Invalid audio")
            pcm=(wave.clamp(-1,1).cpu().numpy()*32767).astype("<i2")
            elapsed=time.perf_counter()-start
        duration=len(pcm)/self.rate
        return pcm,{"seconds":duration,"inference_seconds":elapsed,"rtf":elapsed/max(duration,1e-6),
                    "reached_frame_limit":len(spec)>=steps*self.cfg["reduction"] and speed==1.0,
                    "vocoder":"native-neural" if self.vocoder else "griffin-lim"}
