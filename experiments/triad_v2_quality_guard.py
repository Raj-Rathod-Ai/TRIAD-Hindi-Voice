"""TRIAD V2 guarded acoustic + vocoder continuation.
Execute in the existing Kaggle session after the update-400 quality cell.
No ZIP, no original checkpoint mutation, no promotion of unverified weights.
"""
import os, sys, json, math, random, hashlib, copy, time, gc, subprocess, traceback
from pathlib import Path
from datetime import datetime
from collections import Counter, defaultdict
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import soundfile as sf
from triad_voice.engine import VoiceEngine
from triad_voice.v2_data import ExpressiveDataset, collate_v2, read_rows
from triad_voice.audio import load_wave, spectrogram
from triad_voice.tokenizer import normalize
from triad_voice.vocoder import spectral_loss

ACOUSTIC_EPOCHS = 3
UPDATES_PER_EPOCH = 120
VOCODER_EPOCHS = 3
VOCODER_TRAIN_CLIPS = 192
ACOUSTIC_LR = 1e-5
VOCODER_LR = 1e-5
PUSH_HF = globals().get("TRIAD_PUSH_HF", True)
HF_REPO = "Raj1908/triad-hindi-native-v2"
SEED = 20261218
ROOT = Path("/kaggle/working/triad-native-v2")
PREVIOUS = Path(QOUT)
RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
MASTER = ROOT.parent / ("TRIAD_V2_MASTER_" + RUN_ID)
EXPORT = MASTER / "export"
AUDIOS = MASTER / "audio"
for d in (MASTER, EXPORT, AUDIOS):
    d.mkdir(exist_ok=False)
SOURCE_COMMIT = globals().get("TRIAD_MASTER_SOURCE_COMMIT", "not supplied")
PARENT_AC = ROOT / "acoustic_adaptive/best.pt"
PARENT_VOC = ROOT / "vocoder_refined/best.pt"
UPDATE400 = PREVIOUS / "checkpoints/candidate_best.pt"
assert all(p.is_file() for p in (PARENT_AC,PARENT_VOC,UPDATE400)), "Restore previous checkpoints first."
assert torch.cuda.is_available(), "Select GPU on Kaggle."
DEVICE = torch.device("cuda:0")
rng = random.Random(SEED)
torch.manual_seed(SEED); np.random.seed(SEED)

def hashfile(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):
            h.update(b)
    return h.hexdigest()

protected={p:hashfile(p) for p in (PARENT_AC,PARENT_VOC,UPDATE400,
    ROOT/"models/best.pt",ROOT/"vocoder/best.pt") if p.is_file()}

def savejson(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str),encoding="utf-8")

def atomic(path,value):
    tmp=path.with_suffix(".tmp")
    torch.save(value,tmp)
    os.replace(tmp,path)

def secret(name):
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(name)
    except Exception:
        return os.environ.get(name)

def main():
    # Exact API/architecture of the previous source. Reuse the original checkpoint
    # and the update-400 candidate; neither will be overwritten.
    ref=VoiceEngine(PARENT_AC,PARENT_VOC,device=str(DEVICE))
    more=VoiceEngine(UPDATE400,PARENT_VOC,device=str(DEVICE))
    cfg=ref.cfg; classes=ref.classes; tok=ref.tokenizer
    rate=cfg["sample_rate"]; hop=cfg["hop"]; reduction=cfg["reduction"]
    assert more.tokenizer.vocab==tok.vocab and more.classes==classes
    assert all(more.cfg[k]==cfg[k] for k in ("sample_rate","n_fft","hop","reduction","hidden","max_chars"))
    oldstate=torch.load(PARENT_AC,map_location="cpu",weights_only=True)
    vocstate=torch.load(PARENT_VOC,map_location="cpu",weights_only=True)
    voccfg=vocstate["config"]
    # Keep current evaluation separate from the training manifests.
    tr=read_rows(ROOT/"full_dataset/train.jsonl")
    va=read_rows(ROOT/"full_dataset/val.jsonl")
    train_text={normalize(r["text"]) for r in tr}
    train_hash={r.get("sha256") for r in tr if r.get("sha256")}
    def eligible(r):
        ids=tok.encode(r["text"])
        return (r["gender"] in classes["gender"] and r["style"] in classes["style"]
            and 1 not in ids and len(ids)<=min(150,cfg["max_chars"])
            and 1 <= float(r["duration"]) <= cfg["max_seconds"])
    train=[r for r in tr if eligible(r)]
    val=[r for r in va if eligible(r) and normalize(r["text"]) not in train_text and r.get("sha256") not in train_hash]
    # The previous audit is known and must be treated as calibration/regression data,
    # not advertised as fresh independent confirmation.
    prior=pd.read_csv(PREVIOUS/"audit_metrics.csv")
    prior_keys=set(zip(prior["text"].map(normalize),prior["gender"],prior["style"]))
    known_text={normalize(r["text"]) for r in globals().get("dev",[])+globals().get("audit",[])}
    known_text.update(t for t,_,_ in prior_keys)
    rng.shuffle(val)
    cal=[]; test=[]; seen=set()
    group=defaultdict(list)
    for r in val:
        group[r["gender"],r["style"]].append(r)
    # Use old audit for calibration, oversampling the observed proper-noun problem.
    # Additional unseen-from-known-records samples are kept for the final audit.
    for k,rows in group.items():
        g,s=k
        old=[r for r in rows if (normalize(r["text"]),g,s) in prior_keys]
        unseen=[r for r in rows if normalize(r["text"]) not in known_text]
        target=10 if s=="CONV" else 3
        for r in old[:target]:
            t=normalize(r["text"])
            if t not in seen:
                cal.append(r); seen.add(t)
        need=target-sum(r["gender"]==g and r["style"]==s for r in cal)
        for r in unseen[:max(0,need)]:
            t=normalize(r["text"])
            if t not in seen:
                cal.append(r); seen.add(t)
        for r in unseen:
            if normalize(r["text"]) in seen: continue
            if sum(x["gender"]==g and x["style"]==s for x in test)>=target: break
            test.append(r); seen.add(normalize(r["text"]))
    assert all(sum(r["gender"]==g and r["style"]=="CONV" for r in cal)>=4 for g in classes["gender"])
    assert all(sum(r["gender"]==g and r["style"]=="CONV" for r in test)>=4 for g in classes["gender"]), "Not enough remaining conversational validation. Collect new recordings instead of reusing the audit."
    assert not ({normalize(r["text"]) for r in cal}&{normalize(r["text"]) for r in test})
    assert not ({normalize(r["text"]) for r in test}&train_text)
    print("Train",len(train),"Calibration",len(cal),"Reserved validation",len(test),flush=True)
    print("Calibration groups:",dict(Counter((r["gender"],r["style"]) for r in cal)),flush=True)
    print("Reserved groups:",dict(Counter((r["gender"],r["style"]) for r in test)),flush=True)

    def tensors(r):
        w=load_wave(r["audio"],rate).to(DEVICE)
        return w,spectrogram(w,cfg)
    cal_cache=[(r,*tensors(r)) for r in cal]
    test_cache=[(r,*tensors(r)) for r in test]
    # Native free-running decoder; retain known architecture and exact stop logic.
    @torch.inference_mode()
    def decode_native(net,r):
        ids=torch.tensor([tok.encode(r["text"])],device=DEVICE)
        g=torch.tensor([classes["gender"].index(r["gender"])],device=DEVICE)
        s=torch.tensor([classes["style"].index(r["style"])],device=DEVICE)
        mem,keys,mask,h=net.conditioned(ids,torch.tensor([ids.shape[1]],device=DEVICE),g,s)
        prev=mem.new_zeros(1,net.group); frames=[]; attention=[]
        cap=math.ceil(cfg["max_seconds"]*rate/hop/reduction)
        for i in range(cap):
            prev,stop,a,h=net.step(prev,h,mem,keys,mask)
            frames.append(prev); attention.append(a[0])
            if i>=3 and stop.sigmoid().item()>=cfg["stop_threshold"]: break
        spec=net.refine(torch.stack(frames,1).reshape(1,-1,net.bins))[0]
        assert torch.isfinite(spec).all()
        return spec,torch.stack(attention),len(frames)==cap
    @torch.inference_mode()
    def evaluate(net,items,label):
        net.eval(); results=[]
        for r,w,target in items:
            spec,a,cap=decode_native(net,r)
            resize=F.interpolate(spec.T[None],size=len(target),mode="linear",align_corners=False)[0].T
            err=float((resize-target).abs().mean())
            dur=abs((len(spec)-1)*hop/rate-len(w)/rate)/(len(w)/rate)
            results.append(dict(model=label,gender=r["gender"],style=r["style"],
                mae=err,duration=dur,score=err+.05*dur,cap=int(cap)))
        return pd.DataFrame(results)
    def stats(table,style="CONV"):
        t=table[table["style"]==style] if style else table
        if len(t)==0: return None
        return {"n":len(t),"score":float(t["score"].mean()),"duration":float(t["duration"].mean()),"cap":float(t["cap"].mean())}
    baseline=evaluate(ref.model,cal_cache,"epoch48")
    b=stats(baseline)
    bp=stats(baseline,"PROPER NOUN")
    def gate(t):
        c=stats(t); p=stats(t,"PROPER NOUN")
        # Guard duration and proper-noun retention rather than optimizing the proxy alone.
        return (c["score"] < b["score"]-1e-5
                and c["duration"]<=b["duration"]+.005
                and c["cap"]<=b["cap"]
                and float(t["score"].mean())<=float(baseline["score"].mean())*1.01
                and (bp is None or (p is not None and p["score"]<=bp["score"]*1.02
                                     and p["duration"]<=bp["duration"]+.02)))
    net=copy.deepcopy(ref.model).to(DEVICE)
    ref_weights={k:v.detach().cpu().clone() for k,v in ref.model.state_dict().items()}
    new_weights={k:v.detach().cpu().clone() for k,v in more.model.state_dict().items()}
    history=[]; tables=[baseline]; best_label="epoch48"; best_score=b["score"]; best_weights=ref_weights
    # Model soup: small interpolation between compatible checkpoints from the same parent.
    for alpha in (.25,.50,.75,1.0):
        mixed={k:(ref_weights[k].lerp(new_weights[k],alpha) if torch.is_floating_point(ref_weights[k])
                  else ref_weights[k]) for k in ref_weights}
        net.load_state_dict(mixed)
        label=f"blend_{alpha:.2f}"
        t=evaluate(net,cal_cache,label); tables.append(t)
        ok=gate(t); current=stats(t)
        history.append(dict(phase="blend",label=label,metrics=current,passes=ok))
        if ok and current["score"]<best_score:
            best_label,best_score,best_weights=label,current["score"],mixed
        print(label,current,"passes guard:",ok,flush=True)
    net.load_state_dict(best_weights); net.requires_grad_(True)
    ema=copy.deepcopy(net).eval()
    ema.requires_grad_(False)
    ds=ExpressiveDataset(train,tok,cfg,classes)
    counts=Counter((r["gender"],r["style"]) for r in train)
    sampling_weights=[(2.0 if r["style"]=="PROPER NOUN" else 1.0)
                      *min(1.5,1+.10*r["text"].count("्")+.08*r["text"].count("़"))
                      /math.sqrt(counts[r["gender"],r["style"]]) for r in train]
    opt=torch.optim.AdamW(net.parameters(),lr=ACOUSTIC_LR,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="min",factor=.5,patience=0,min_lr=1e-6)
    def objective(batch,sampling):
        ids,lengths,target,frames,steps,g,s=(x.to(DEVICE) for x in batch)
        raw,pred,stop,att=net(ids,lengths,target,g,s,frames,sampling)
        raw,pred,stop,att=raw.float(),pred.float(),stop.float(),att.float()
        mask=torch.arange(target.shape[1],device=DEVICE)[None,:]<frames[:,None]
        valid=torch.arange(stop.shape[1],device=DEVICE)[None,:]<steps[:,None]
        end=(torch.arange(stop.shape[1],device=DEVICE)[None,:]==steps[:,None]-1).float()
        den=frames.clamp_min(1)*target.shape[-1]
        spec=(((raw-target).abs()+(pred-target).abs())*.5*mask[:,:,None]).sum((1,2))/den
        frequency=((torch.diff(pred,dim=-1)-torch.diff(target,dim=-1)).abs()*mask[:,:,None]).sum((1,2))/(frames.clamp_min(1)*(target.shape[-1]-1))
        valid_time=mask[:,1:]&mask[:,:-1]
        temporal=((torch.diff(pred,dim=1)-torch.diff(target,dim=1)).abs()*valid_time[:,:,None]).sum((1,2))/(valid_time.sum(1).clamp_min(1)*target.shape[-1])
        stop_loss=(F.binary_cross_entropy_with_logits(stop,end,reduction="none")*valid*(1+6*end)).sum(1)/steps.clamp_min(1)
        t=torch.arange(stop.shape[1],device=DEVICE)[None,:]/steps[:,None].clamp_min(1)
        x=torch.arange(ids.shape[1],device=DEVICE)[None,:]/(lengths[:,None]-1).clamp_min(1)
        guided=(att*(1-torch.exp(-((t[:,:,None]-x[:,None,:])**2)/.08))*valid[:,:,None]).sum((1,2))/steps.clamp_min(1)
        progress=(att*x[:,None,:]).sum(-1)
        pair=valid[:,1:]&valid[:,:-1]
        backwards=(F.relu(progress[:,:-1]-progress[:,1:]-.02)*pair).sum(1)/pair.sum(1).clamp_min(1)
        finish=progress.gather(1,(steps-1)[:,None]).squeeze(1)
        coverage=F.relu(.88-finish)
        return (spec+.08*(frequency+temporal)+.18*stop_loss+cfg["guide_weight"]*guided+.04*backwards+.04*coverage).mean()
    micro=8; bad=0
    for epoch in range(1,ACOUSTIC_EPOCHS+1):
        total=0.
        for step in range(UPDATES_PER_EPOCH):
            net.train(); items=[ds[i] for i in rng.choices(range(len(train)),weights=sampling_weights,k=8)]
            while True:
                opt.zero_grad(set_to_none=True); running=0.
                try:
                    for offset in range(0,len(items),micro):
                        part=items[offset:offset+micro]
                        loss=objective(collate_v2(part,reduction),.25+.1*epoch)
                        assert torch.isfinite(loss)
                        weighted=loss*len(part)/len(items); weighted.backward(); running+=float(weighted.detach())
                    break
                except torch.cuda.OutOfMemoryError:
                    opt.zero_grad(set_to_none=True); torch.cuda.empty_cache()
                    if micro<=1: raise
                    micro=max(1,micro//2)
            assert torch.isfinite(torch.nn.utils.clip_grad_norm_(net.parameters(),1.0))
            opt.step(); total+=running
            with torch.no_grad():
                for averaged,current in zip(ema.parameters(),net.parameters()):
                    averaged.lerp_(current,.02)
        label=f"guarded_ema_epoch_{epoch}"
        t=evaluate(ema,cal_cache,label); tables.append(t); s=stats(t)
        ok=gate(t); scheduler.step(s["score"])
        history.append(dict(phase="acoustic",epoch=epoch,loss=total/UPDATES_PER_EPOCH,metrics=s,passes=ok))
        atomic(MASTER/"acoustic_latest.pt",dict(weights=net.state_dict(),config=cfg,classes=classes,vocab=oldstate["vocab"],
                    optimizer=opt.state_dict(),continuation_epoch=epoch,epoch=oldstate.get("epoch")))
        if ok and s["score"]<best_score:
            best_label,best_score=label,s["score"]; best_weights={k:v.detach().cpu().clone() for k,v in ema.state_dict().items()}; bad=0
        else: bad+=1
        print(label,s,"guard",ok,flush=True)
        savejson(EXPORT/"acoustic_history.json",history)
        if bad>=2: break
    net.load_state_dict(best_weights); net.eval(); net.requires_grad_(False)
    del opt,scheduler,ema,more
    gc.collect(); torch.cuda.empty_cache()
    atomic(EXPORT/"acoustic_candidate.pt",dict(weights=net.state_dict(),config=cfg,classes=classes,vocab=oldstate["vocab"],
        epoch=oldstate.get("epoch"),selected=best_label,parent_sha256=protected[PARENT_AC],update400_sha256=protected[UPDATE400],source_commit=SOURCE_COMMIT))
    pd.concat(tables).to_csv(EXPORT/"acoustic_calibration.csv",index=False)
    print("Selected acoustic branch:",best_label,flush=True)

    # Vocoder adaptation: train on paired clean and teacher-forced acoustic spectra
    # of the SAME recording/crop. No unaligned free-running target supervision.
    vg=copy.deepcopy(ref.vocoder).to(DEVICE); vg.requires_grad_(True)
    @torch.inference_mode()
    def crop_pair(r,random_crop=False):
        w,spec=tensors(r)
        ids=torch.tensor(tok.encode(r["text"]),dtype=torch.long)
        example=(ids,spec.cpu(),classes["gender"].index(r["gender"]),classes["style"].index(r["style"]))
        i,l,t,f,steps,g,s=(x.to(DEVICE) for x in collate_v2([example],reduction))
        _,pred,_,_=net(i,l,t,g,s,f,0.)
        teacher=pred[0,:len(spec)]
        seg=int(voccfg["segment_frames"]); usable=min(len(spec),len(w)//hop)
        if usable<seg: return None
        pos=rng.randint(0,usable-seg) if random_crop else (usable-seg)//2
        return spec[pos:pos+seg].cpu(),teacher[pos:pos+seg].cpu(),w[pos*hop:(pos+seg)*hop].cpu()[None]
    rng.shuffle(train)
    vpairs=[]
    for r in train:
        result=crop_pair(r,True)
        if result is not None: vpairs.append(result)
        if len(vpairs)>=VOCODER_TRAIN_CLIPS: break
    vcal=[v for r in cal if (v:=crop_pair(r)) is not None]
    assert len(vpairs)>=48 and len(vcal)>=8,"Not enough aligned vocoder crops."
    def env_loss(fake,real):
        def envelope(x):
            return (F.avg_pool1d(x.square(),kernel_size=256,stride=128)+1e-6).sqrt().log()
        return (envelope(fake)-envelope(real)).abs().mean()
    @torch.inference_mode()
    def veval(v,rows):
        v.eval(); clean=[]; predicted=[]; energy=[]
        for x,t,w in rows:
            x,t,w=x[None].to(DEVICE),t[None].to(DEVICE),w[None].to(DEVICE)
            a=v(x); b=v(t)
            clean.append(float(spectral_loss(a,w))); predicted.append(float(spectral_loss(b,w)))
            energy.append(float(env_loss(b,w)))
        return dict(clean=float(np.mean(clean)),teacher=float(np.mean(predicted)),envelope=float(np.mean(energy)),n=len(rows))
    bv=veval(ref.vocoder,vcal); vv_label="refined_epoch_6"
    best_v={k:v.detach().cpu().clone() for k,v in vg.state_dict().items()}
    best_v_score=bv["teacher"]; vhistory=[dict(epoch=0,**bv)]
    vopt=torch.optim.AdamW(vg.parameters(),lr=VOCODER_LR,betas=(.8,.99))
    vsched=torch.optim.lr_scheduler.ReduceLROnPlateau(vopt,factor=.5,patience=0,min_lr=1e-6)
    vbad=0
    for epoch in range(1,VOCODER_EPOCHS+1):
        rng.shuffle(vpairs); vg.train(); losses=[]
        for j in range(0,len(vpairs),4):
            batch=vpairs[j:j+4]
            x,t,w=[torch.stack([v[k] for v in batch]).to(DEVICE) for k in range(3)]
            # Clean replay + intermediate blend + teacher-only acoustic features.
            alpha=torch.rand(len(batch),1,1,device=DEVICE)
            alpha=torch.where(alpha<.5,0.,torch.where(alpha<.75,.5,1.))
            fake=vg(x.lerp(t,alpha))
            loss=spectral_loss(fake,w)+.05*env_loss(fake,w)
            vopt.zero_grad(set_to_none=True)
            assert torch.isfinite(loss)
            loss.backward(); assert torch.isfinite(torch.nn.utils.clip_grad_norm_(vg.parameters(),5.))
            vopt.step(); losses.append(float(loss.detach()))
        v=veval(vg,vcal); vsched.step(v["teacher"])
        passed=(v["teacher"]<best_v_score-1e-5 and v["clean"]<=bv["clean"]*1.02 and v["envelope"]<=bv["envelope"]*1.05)
        vhistory.append(dict(epoch=epoch,train_loss=float(np.mean(losses)),passes=passed,**v))
        if passed:
            vv_label=f"paired_vocoder_epoch_{epoch}"; best_v_score=v["teacher"]
            best_v={k:z.detach().cpu().clone() for k,z in vg.state_dict().items()}; vbad=0
        else: vbad+=1
        atomic(MASTER/"vocoder_latest.pt",dict(generator=vg.state_dict(),config=voccfg,optimizer_g=vopt.state_dict(),
                epoch=vocstate.get("epoch"),continuation_epoch=epoch))
        savejson(EXPORT/"vocoder_history.json",vhistory)
        print("Vocoder epoch",epoch,v,"guard",passed,flush=True)
        if vbad>=2: break
    vg.load_state_dict(best_v); vg.eval(); del vopt,vsched
    atomic(EXPORT/"vocoder_candidate.pt",dict(generator=vg.state_dict(),config=voccfg,epoch=vocstate.get("epoch"),
        selected=vv_label,parent_sha256=protected[PARENT_VOC],source_commit=SOURCE_COMMIT))

    # Audit exactly once on remaining validation; reference histories may still overlap pretraining.
    old_audit=evaluate(ref.model,test_cache,"baseline")
    new_audit=evaluate(net,test_cache,"candidate")
    pd.concat([old_audit,new_audit]).to_csv(EXPORT/"acoustic_audit.csv",index=False)
    vtest=[v for r in test if (v:=crop_pair(r)) is not None]
    old_v=veval(ref.vocoder,vtest) if vtest else None
    new_v=veval(vg,vtest) if vtest else None
    audit_audio=[]
    @torch.inference_mode()
    def render(net,vocoder,r):
        torch.cuda.synchronize(); t=time.perf_counter()
        spec,_,_=decode_native(net,r)
        wav=vocoder(spec[None])[0,0].float()
        torch.cuda.synchronize()
        assert torch.isfinite(wav).all()
        return wav.cpu().numpy(),time.perf_counter()-t
    demos=[]
    for g in classes["gender"]:
        conv=[r for r in test if r["gender"]==g and r["style"]=="CONV"]
        names=[r for r in test if r["gender"]==g and r["style"]=="PROPER NOUN"]
        demos+=conv[:6]+names[:3]
    for i,r in enumerate(demos):
        w=load_wave(r["audio"],rate).numpy()
        variants=[("reference",w,None)]
        for label,m,v in (("baseline",ref.model,ref.vocoder),("acoustic_only",net,ref.vocoder),("full_candidate",net,vg)):
            y,sec=render(m,v,r); variants.append((label,y,sec))
        # Matched reference text and waveform with no per-model text edits.
        for label,y,sec in variants:
            path=AUDIOS/f"{i:03d}_{label}.wav"
            sf.write(path,np.clip(y,-1,1),rate,subtype="PCM_16")
            audit_audio.append(dict(id=i,label=label,text=r["text"],gender=r["gender"],style=r["style"],path=str(path),
                seconds=len(y)/rate,rtf=sec/(len(y)/rate) if sec else None,rms=float(np.sqrt(np.mean(y*y)))))
    # Same stress text across supported style controls. These are listening
    # samples only, not synthetic emotion labels or evaluation references.
    for g in classes["gender"]:
        for style,text in (("CONV","कृपया स्पष्ट शब्दों में प्रश्न का उत्तर दीजिए।"),
                           ("PROPER NOUN","कृष्ण और त्रिवेणी के बारे में बताइए।"),
                           ("HAPPY","आज हम कुछ नया सीखेंगे!"),
                           ("SAD","आज मन थोड़ा उदास है।"),
                           ("SURPRISE","अरे, यह तो बहुत आश्चर्यजनक है!")):
            if style not in classes["style"] or 1 in tok.encode(text): continue
            r={"text":text,"gender":g,"style":style}
            wave,_=render(net,vg,r)
            sf.write(AUDIOS/f"stress_{g}_{style.replace(' ','_')}.wav",np.clip(wave,-1,1),rate,subtype="PCM_16")
    savejson(MASTER/"asr_inputs.json",audit_audio)
    pd.DataFrame(audit_audio).drop(columns=["text","path"]).to_csv(EXPORT/"audio_speed.csv",index=False)
    savejson(EXPORT/"summary.json",dict(model="TRIAD V2",source_commit=SOURCE_COMMIT,selected_acoustic=best_label,selected_vocoder=vv_label,
        acoustic_baseline_audit=stats(old_audit),acoustic_candidate_audit=stats(new_audit),
        proper_noun_baseline_audit=stats(old_audit,"PROPER NOUN"),proper_noun_candidate_audit=stats(new_audit,"PROPER NOUN"),
        vocoder_baseline_audit=old_v,vocoder_candidate_audit=new_v,calibration_baseline=b,
        asr_status="pending",production_model="epoch48 + refined epoch6 (not replaced)",
        note="Remaining validation may overlap historical training validation. No proxy or ASR metric proves human naturalness. Candidate is experimental pending listening."))

ASR_WORKER=r'''
import json,sys,math,unicodedata
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
from transformers import pipeline
root=Path(sys.argv[1])
rows=json.loads((root/"asr_inputs.json").read_text())
pipe=pipeline("automatic-speech-recognition",model="openai/whisper-small",device=0,torch_dtype=torch.float16)
def norm(t):
    return " ".join("".join(" " if unicodedata.category(c)[0] in "PS" else c for c in unicodedata.normalize("NFC",t.lower())).split())
def edit(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]
        for j,y in enumerate(b,1):cur.append(min(cur[-1]+1,prev[j]+1,prev[j-1]+int(x!=y)))
        prev=cur
    return prev[-1]
out=[]
for r in rows:
    x,sr=sf.read(r["path"],dtype="float32")
    g=math.gcd(sr,16000); x=resample_poly(x,16000//g,sr//g).astype(np.float32)
    x=x/max(float(np.abs(x).max()),.001)*.8
    hyp=pipe({"array":x,"sampling_rate":16000},generate_kwargs={"language":"hindi","task":"transcribe","max_new_tokens":96})["text"]
    a,b=norm(r["text"]),norm(hyp)
    aa,bb=a.split(),b.split(); ac,bc=a.replace(" ",""),b.replace(" ","")
    out.append(dict(id=r["id"],label=r["label"],style=r["style"],reference=r["text"],hypothesis=hyp,word_errors=edit(aa,bb),words=len(aa),char_errors=edit(ac,bc),chars=len(ac)))
    (root/"asr_transcripts.json").write_text(json.dumps(out,ensure_ascii=False,indent=2))
summary={}
for style in ("ALL","CONV","PROPER NOUN"):
    subset=[r for r in out if style=="ALL" or r["style"]==style]
    if not subset: continue
    summary[style]={}
    for label in sorted(set(r["label"] for r in subset)):
        a=[r for r in subset if r["label"]==label]
        summary[style][label]={"n":len(a),"WER_pct":100*sum(r["word_errors"] for r in a)/max(1,sum(r["words"] for r in a)),
                              "CER_pct":100*sum(r["char_errors"] for r in a)/max(1,sum(r["chars"] for r in a))}
(root/"export/asr_summary.json").write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
'''
UPLOAD_WORKER=r'''
import os,sys,json
from pathlib import Path
from huggingface_hub import HfApi
repo,folder,run_id=sys.argv[1:]
api=HfApi(token=os.environ["HF_TOKEN"])
info=api.model_info(repo)
assert info.private, "Expected private existing HF repository; refusing upload"
prefix="experiments/"+run_id
assert not any(p.startswith(prefix+"/") for p in api.list_repo_files(repo)), "Versioned path already exists; refusing overwrite"
result=api.upload_folder(repo_id=repo,folder_path=folder,path_in_repo=prefix,
                         commit_message="TRIAD V2 guarded quality experiment "+run_id)
remote=set(api.list_repo_files(repo))
expected=[prefix+"/"+str(p.relative_to(folder)).replace(os.sep,"/") for p in Path(folder).rglob("*") if p.is_file()]
assert all(p in remote for p in expected)
print("Verified HF commit:",result.commit_url)
'''
def run_isolated(worker,filename,args=(),env=None):
    p=MASTER/filename; p.write_text(worker,encoding="utf-8")
    # First try a fresh interpreter, which clears Kaggle's stale imported Hub modules.
    e=os.environ.copy()
    e.update({"USE_TF":"0","USE_FLAX":"0","TOKENIZERS_PARALLELISM":"false","HF_HUB_DISABLE_XET":"1"})
    if env:e.update(env)
    venv=Path("/kaggle/working/.triad_v2_asr_env")
    py=venv/"bin/python"
    probe="import huggingface_hub._commit_api"
    if filename=="asr_worker.py":probe+="; from transformers import pipeline"
    interpreter=str(py) if py.is_file() else sys.executable
    result=subprocess.run([interpreter,"-c",probe],env=e)
    if result.returncode!=0:
        print("Repairing dependency versions in isolated virtual environment.",flush=True)
        if not py.is_file():
            subprocess.run([sys.executable,"-m","venv","--system-site-packages",str(venv)],check=True)
        # The base installation may contain a hybrid set of package files.
        # Install clean copies inside the venv only, not the notebook kernel.
        subprocess.run([str(py),"-m","pip","install","-q","--ignore-installed","--no-deps",
                      "transformers==4.57.3","huggingface-hub==0.36.2","tokenizers==0.22.1"],check=True,env=e)
        interpreter=str(py)
        subprocess.run([interpreter,"-c",probe],check=True,env=e)
    # Invoke an upload once only, after import preflight; do not retry uncertain writes.
    subprocess.run([interpreter,str(p),*map(str,args)],check=True,env=e)

status="completed"
try:
    main()
except KeyboardInterrupt:
    status="interrupted"
except Exception:
    status="failed"
    (MASTER/"error.txt").write_text(traceback.format_exc())
    traceback.print_exc()
finally:
    unchanged=all(p.is_file() and hashfile(p)==h for p,h in protected.items())
    savejson(EXPORT/"integrity.json",{"status":status,"unchanged":unchanged,"source_commit":SOURCE_COMMIT,
        "parents":{p.name+"@"+p.parent.name:h for p,h in protected.items()}})
    if not unchanged:status="integrity_failure"
if status=="completed":
    gc.collect(); torch.cuda.empty_cache()
    report=json.loads((EXPORT/"summary.json").read_text())
    try:
        run_isolated(ASR_WORKER,"asr_worker.py",(MASTER,))
        report["asr_status"]="complete"
        report["asr"]=json.loads((EXPORT/"asr_summary.json").read_text())
    except Exception as exc:
        report["asr_status"]="failed; do not promote candidate: "+str(exc)[:200]
        print(report["asr_status"],flush=True)
    a,b=report["acoustic_baseline_audit"],report["acoustic_candidate_audit"]
    proper_old,proper_new=report["proper_noun_baseline_audit"],report["proper_noun_candidate_audit"]
    asr=report.get("asr",{}).get("CONV",{})
    aa=asr.get("baseline"); ab=asr.get("full_candidate")
    pa=report.get("asr",{}).get("PROPER NOUN",{}).get("baseline")
    pb=report.get("asr",{}).get("PROPER NOUN",{}).get("full_candidate")
    va,vb=report["vocoder_baseline_audit"],report["vocoder_candidate_audit"]
    gates={
        "audit_acoustic_proxy_improvement":b["score"]<a["score"]-1e-5,
        "duration_nonregression":b["duration"]<=a["duration"]+.005,
        "proper_noun_nonregression":bool(proper_old and proper_new and proper_old["n"]>=4 and proper_new["score"]<=proper_old["score"]*1.02 and proper_new["duration"]<=proper_old["duration"]+.02),
        "ASR_nonregression":bool(aa and ab and ab["WER_pct"]<=aa["WER_pct"] and ab["CER_pct"]<=aa["CER_pct"]),
        "proper_noun_ASR_nonregression":bool(pa and pb and pa["n"]>=4 and pb["WER_pct"]<=pa["WER_pct"] and pb["CER_pct"]<=pa["CER_pct"]),
        "vocoder_nonregression":bool(va and vb and vb["teacher"]<=va["teacher"]*1.01 and vb["clean"]<=va["clean"]*1.02)
    }
    report["review_gates"]=gates
    report["eligible_for_human_listening_review"]=all(gates.values())
    report["production_model"]="unchanged; manual listening and explicit selection required"
    savejson(EXPORT/"summary.json",report)
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    try:
        from IPython.display import display, Audio
        for i in (0,len(json.loads((MASTER/"asr_inputs.json").read_text()))//8):
            for label in ("baseline","full_candidate"):
                p=AUDIOS/f"{i:03d}_{label}.wav"
                if p.is_file():
                    print(p.name); display(Audio(filename=str(p)))
    except Exception:pass
    if PUSH_HF:
        token=secret("HF_TOKEN")
        if token:
            try:
                run_isolated(UPLOAD_WORKER,"upload_worker.py",(HF_REPO,EXPORT,RUN_ID),{"HF_TOKEN":token})
                print("Versioned experimental backup saved. Production checkpoint unchanged.")
            except Exception as exc:
                print("HF backup not verified:",type(exc).__name__,str(exc)[:180])
        else:
            print("HF_TOKEN secret not available. Local checkpoints retained; no upload.")
print("TRIAD V2",status,"| output directory:",MASTER,"| no ZIP created.")
