"""TRIAD Hindi Voice V1. Run with Python 3.11."""
import hashlib, json, os, random, re, shutil, sys, time, unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "runs"
STYLES = dict(CONV="conversational", HAPPY="happy", SAD="sad", ANGER="angry",
              FEAR="fearful", DISGUST="disgusted", SURPRISE="surprised")
DEMO = ["आज सुबह बगीचे में फूल खिले हैं।", "क्या तुम कल मेरे साथ चलोगे?",
        "हमारे घर के पास एक छोटी नदी है।", "आज मुझे बहुत अच्छी खबर मिली।",
        "कृपया दरवाज़ा धीरे से बंद करें।", "मैं शाम तक वापस आ जाऊँगा।",
        "हमें अपने काम पर ध्यान देना चाहिए।", "मुझे बारिश की आवाज़ पसंद है।",
        "तुम्हारी मदद के लिए धन्यवाद।", "आज हम एक नई कहानी सुनेंगे।",
        "हर दिन कुछ नया सीखना अच्छा लगता है।", "पहाड़ों पर ठंडी हवा चल रही है।"]
TEST = ["नमस्ते, आपकी यात्रा कैसी रही?", "आज रात आसमान में कितने तारे हैं?"]

def profile(voice, style):
    return f"{voice} speaks in a {STYLES[style]} tone at a moderate pace. The recording is clear and close with very little background noise."

def normal(s):
    return " ".join("".join(c if unicodedata.category(c)[0] in "LMN" else " "
                            for c in unicodedata.normalize("NFC", s)).lower().split())

def chunks(text, limit=110):
    part = ""
    for word in text.split():
        if len(word)>limit:
            raise ValueError("Split long unspaced text first")
        if len(part)+len(word)+1>limit and part:
            yield part
            part = ""
        part = (part+" "+word).strip()
        if word.endswith(("।","?","!", ".")):
            yield part
            part = ""
    if part:
        yield part

def rows(path):
    import soundfile as sf
    pools = {"train":[], "validation":[], "test":[]}
    speakers, seen, counts = {}, set(), {}
    quota = dict(CONV=15000,HAPPY=6000,SAD=6000,ANGER=6000,FEAR=5000,DISGUST=5000,SURPRISE=7000)
    with path.open(encoding="utf8") as stream:
        for line in stream:
            if not line.strip():
                continue
            r = json.loads(line)
            if any(r.get(k) is not True for k in ("commercial_use_allowed","speaker_use_authorized")):
                continue
            if not all(isinstance(r.get(k),str) and r[k].strip() for k in ("speaker_id","source","license","text","audio")):
                continue
            sp, split = r["speaker_id"].strip(), r["split"]
            if speakers.setdefault(sp,split)!=split:
                raise ValueError("Speaker in multiple splits")
            g,e = r["gender"].lower(),r["emotion"].upper()
            if g not in ("male","female") or e not in quota or counts.get((g,e),0)>=quota[e]//2:
                continue
            p = (path.parent/r["audio"]).resolve()
            if not p.is_relative_to(path.parent.resolve()) or not re.search("[अ-ह]",r["text"]):
                continue
            try:
                if not 2 <= sf.info(p).duration <= 20:
                    continue
                key = hashlib.sha256(p.read_bytes()).digest()
            except (OSError,RuntimeError):
                continue
            if key in seen:
                continue
            seen.add(key)
            counts[g,e]=counts.get((g,e),0)+1
            pools[split].append((r["text"],profile("A "+g+" speaker",e),str(p),key.hex()))
    if not all(pools.values()):
        raise ValueError("Need eligible train, validation and test rows with separate speakers")
    print("Eligible rows", {k:len(v) for k,v in pools.items()}, "of 50000 target")
    return pools

def tokens(text,desc):
    a,b = description(desc,return_tensors="pt").to(device), prompt(text,return_tensors="pt").to(device)
    return dict(input_ids=a.input_ids,attention_mask=a.attention_mask,
                prompt_input_ids=b.input_ids,prompt_attention_mask=b.attention_mask)

def render(text,desc):
    pieces=[]
    net.eval()
    with torch.inference_mode():
        for t in chunks(text):
            y=net.generate(**tokens(t,desc),do_sample=False,max_new_tokens=1600)
            w=y.float().cpu().numpy().reshape(-1)
            if w.size<sr//5 or not np.isfinite(w).all() or np.max(abs(w))<1e-4:
                raise ValueError("Invalid generated audio")
            if pieces:
                pieces.append(np.zeros(int(.16*sr),np.float32))
            pieces.append(w)
    if not pieces:
        raise ValueError("Empty text")
    return np.clip(np.concatenate(pieces),-1,1)

def delayed(codes,bos,eos):
    if isinstance(eos,(tuple,list)):
        eos=eos[0]
    n,t=codes.shape
    target=codes.new_full((t+n,n),eos)
    for k in range(n):
        target[:k,k]=bos
        target[k:k+t,k]=codes[k]
    return target.unsqueeze(0)

def encode(row):
    from scipy.signal import resample_poly
    text,desc,path,_=row
    if path:
        x,rate=sf.read(path,dtype="float32",always_2d=True)
        x=resample_poly(x.mean(1),sr,rate)
    else:
        x=render(text,desc)
    if not np.isfinite(x).all() or np.mean(x*x)<1e-7:
        raise ValueError("Silent or invalid clip")
    with torch.no_grad():
        raw=torch.as_tensor(x.copy(),device=device).reshape(1,1,-1)
        z=net.audio_encoder.encode(raw,return_dict=True,n_quantizers=net.config.decoder.num_codebooks).audio_codes
        if z.ndim==4 and z.shape[0]==1:
            z=z[0]
        if z.ndim!=3 or z.shape[:2]!=(1,net.config.decoder.num_codebooks):
            raise ValueError(f"Unexpected codec shape {z.shape}")
        return z[0].short().cpu()

def atomic(obj,path):
    tmp=path.with_suffix(".tmp")
    torch.save(obj,tmp)
    tmp.replace(path)

def learn(data,epochs):
    from torch import nn
    class Update(nn.Module):
        def __init__(self,base):
            super().__init__()
            self.base=base
            self.down=nn.Linear(base.in_features,16,bias=False,device=device)
            self.up=nn.Linear(16,base.out_features,bias=False,device=device)
            nn.init.zeros_(self.up.weight)
        def forward(self,x):
            y=self.base(x)
            return y+self.up(self.down(x)).to(y.dtype)

    net.requires_grad_(False)
    if os.getenv("LOW_MEMORY")=="1":
        net.decoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    layers={}
    for name,m in list(net.decoder.named_modules()):
        if isinstance(m,nn.Linear) and name.endswith((".q_proj",".v_proj")):
            parent,attr=name.rsplit(".",1)
            layers[name]=Update(m)
            setattr(net.decoder.get_submodule(parent),attr,layers[name])
    if not layers:
        raise RuntimeError("Decoder has no compatible projections")
    params={n:p for n,p in net.named_parameters() if p.requires_grad}
    print("Trainable parameters",sum(p.numel() for p in params.values()))
    opt=torch.optim.AdamW(params.values(),lr=5e-5)
    scaler=torch.amp.GradScaler("cuda",init_scale=256)
    def state():
        return {n:p.detach().cpu().clone() for n,p in params.items()}
    @torch.no_grad()
    def restore(weights):
        for n,p in params.items():
            p.copy_(weights[n])
    def loss(row):
        key=hashlib.sha256(repr(row).encode()).hexdigest()
        file=cache/(key+".pt")
        if not file.exists():
            if not row[2]:
                raise RuntimeError("Missing teacher codes")
            atomic(encode(row),file)
        try:
            code=torch.load(file,weights_only=True)
        except (RuntimeError,EOFError,OSError):
            if not row[2]:
                raise
            code=encode(row)
            atomic(code,file)
        code=code.to(device).long()
        labels=delayed(code,net.generation_config.decoder_start_token_id,net.generation_config.eos_token_id)
        with torch.autocast("cuda",dtype=torch.float16):
            val=net(**tokens(*row[:2]),labels=labels,use_cache=False).loss
        if not torch.isfinite(val):
            raise FloatingPointError("Nonfinite loss. Last saved state preserved.")
        return val
    @torch.no_grad()
    def validate():
        net.eval()
        return float(np.mean([loss(r).item() for r in data["validation"]]))
    ck=OUT/"resume.pt"
    start=pos=bad=steps=0
    history=[]
    best=float("inf")
    winner=None
    if ck.exists():
        saved=torch.load(ck,map_location="cpu",weights_only=True)
        restore(saved["weights"])
        winner=saved["winner"]
        torch.set_rng_state(saved["rng"])
        if device=="cuda":
            torch.cuda.set_rng_state(saved["cuda"])
        opt.load_state_dict(saved["opt"])
        scaler.load_state_dict(saved["scale"])
        start,pos,bad,best,history,steps=[saved[k] for k in ("epoch","pos","bad","best","history","steps")]
    def save(epoch,pos):
        atomic(dict(epoch=epoch,pos=pos,bad=bad,best=best,history=history,steps=steps,
                    rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state() if device=="cuda" else None,
                    winner=winner,weights=state(),opt=opt.state_dict(),scale=scaler.state_dict()),ck)
    micro=int(os.getenv("ACCUM","8"))
    clock=time.monotonic()
    for epoch in range(start,epochs):
        if bad>=3:
            break
        train=data["train"].copy()
        random.Random(42+epoch).shuffle(train)
        while pos<len(train):
            batch=train[pos:pos+micro]
            opt.zero_grad(set_to_none=True)
            net.eval()
            net.decoder.train()
            for r in batch:
                scaler.scale(loss(r)/len(batch)).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(list(params.values()),1.)
            scale=scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale()<scale:
                if scaler.get_scale()<1e-4:
                    raise FloatingPointError("Repeated gradient overflow")
                continue
            steps+=1
            pos+=len(batch)
            if steps==1 or steps%25==0 or time.monotonic()-clock>=300:
                save(epoch,pos)
                print("Step",steps,"examples",pos,flush=True)
            if time.monotonic()-clock>=300:
                sf.write(OUT/f"preview-{steps}.wav",render(TEST[0],profile("Divya","CONV")),sr)
                clock=time.monotonic()
        score=validate()
        history.append(score)
        print("Epoch",epoch+1,"validation loss",score,flush=True)
        if score<best:
            best,bad=score,0
            winner=state()
        else:
            bad+=1
        pos=0
        save(epoch+1,0)
        for voice in ("Divya","Rohit"):
            sf.write(OUT/f"epoch-{epoch+1}-{voice}.wav",render(TEST[0],profile(voice,"CONV")),sr)
    restore(winner)
    with torch.no_grad():
        for name,m in layers.items():
            m.base.weight.add_(m.up.weight @ m.down.weight)
            parent,attr=name.rsplit(".",1)
            setattr(net.decoder.get_submodule(parent),attr,m.base)
    return history

def load_voice(location,revision=None):
    global net,sr,prompt,description
    from parler_tts import ParlerTTSForConditionalGeneration as Voice
    from transformers import AutoTokenizer
    net=Voice.from_pretrained(str(location),revision=revision).to(device).eval()
    sr=net.config.sampling_rate
    if revision:
        source,ver=str(location),revision
        desc=net.config.text_encoder._name_or_path
        dv=os.getenv("DESC_REV") or hub.model_info(desc).sha
        (OUT/"versions.json").write_text(json.dumps(dict(BASE_REV=revision,DESC_REV=dv)))
        net.config.triad_source=[source,ver,desc,dv]
    else:
        source,ver,desc,dv=net.config.triad_source
    prompt=AutoTokenizer.from_pretrained(source,revision=ver)
    description=AutoTokenizer.from_pretrained(desc,revision=dv)
    # Autocast only during inference. Keep codec weights in float32.

def train(mode,manifest,epochs):
    global OUT,cache
    src=registry["FRIDAY1"]["source"]
    rev=os.getenv("BASE_REV") or hub.model_info(src).sha
    if mode not in {"demo","manifest","prompts"} or not 1<=epochs<=30:
        raise ValueError("Check mode or epoch count")
    if mode=="demo":
        pairs=[(t,profile("Divya" if i%2==0 else "Rohit","CONV"),None,None) for i,t in enumerate(DEMO)]
        data=dict(train=pairs[:10],validation=pairs[10:],test=[])
    elif mode=="prompts":
        # Local authorized text prompts only. Teacher audio stays in memory.
        pool={}
        for line in Path(manifest).read_text(encoding="utf8").splitlines():
            t=line.strip()
            if re.search("[अ-ह]",t) and 8<=len(t)<=110:
                pool.setdefault(normal(t),t)
        texts=list(pool.values())
        random.Random(42).shuffle(texts)
        if len(texts)<20:
            raise ValueError("Provide at least 20 distinct Hindi sentences")
        labels=[(v,e) for e,n in zip(STYLES,[15000,6000,6000,6000,5000,5000,7000])
                for v in ("Divya","Rohit") for _ in range(n//2)]
        random.Random(77).shuffle(labels)
        pairs=[(t,profile(*label),None,None) for t,label in zip(texts,labels)]
        n=max(1,len(pairs)//20)
        data=dict(train=pairs[2*n:],validation=pairs[n:2*n],test=pairs[:n])
    else:
        data=rows(Path(manifest))
    key=hashlib.sha256((rev+repr(data)+Path(__file__).read_text()).encode()).hexdigest()[:16]
    OUT=OUT/(mode+"-"+key)
    cache=OUT/"codes"
    cache.mkdir(parents=True,exist_ok=True)
    (HERE/"active").write_text(str(OUT))
    load_voice(src,rev)
    if mode in ("demo","prompts"):
        for i,r in enumerate(data["train"]+data["validation"]):
            if i%25==0:
                print("Teacher clip",i+1,flush=True)
            p=cache/(hashlib.sha256(repr(r).encode()).hexdigest()+".pt")
            if not p.exists():
                atomic(encode(r),p)
    tests=[(t,profile(v,"CONV")) for t,v in zip(TEST,["Divya","Rohit"])]
    if os.getenv("ALL_STYLES","1")=="1":
        phrases=["यह खबर सुनकर मुझे बहुत खुशी हुई।","आज मुझे अपने पुराने दोस्त की याद आ रही है।",
                 "आपने मेरी बात क्यों नहीं सुनी?","अंदर से यह आवाज़ कैसी आ रही है?",
                 "यहाँ इतनी गंदगी कैसे हो गई?","अरे वाह, यह तो कमाल हो गया!"]
        for emotion,phrase in zip(list(STYLES)[1:],phrases):
            tests.extend((phrase,profile(v,emotion)) for v in ("Divya","Rohit"))
    if mode!="demo":
        tests.extend([r[:2] for r in data["test"][:8]])
    (OUT/"tests.json").write_text(json.dumps(tests))
    times={}
    for i,(text,desc) in enumerate(tests):
        t=time.perf_counter()
        w=render(text,desc)
        times[f"base{i}"]=time.perf_counter()-t
        sf.write(OUT/f"base{i}.wav",w,sr)
    history=learn(data,epochs)
    dest=OUT/"release"
    dest.mkdir(exist_ok=True)
    net.config.triad_training=dict(mode=mode,counts={k:len(v) for k,v in data.items()},validation=history)
    net.eval().half().save_pretrained(dest,safe_serialization=True,max_shard_size="5GB")
    net.generation_config.save_pretrained(dest)
    for f in ("requirements.txt","triad.py"):
        shutil.copy(HERE/f,dest/f)
    (dest/"README.md").write_text(f"""# TRIAD Hindi Voice V1 • {mode}
Derived from [{src}](https://huggingface.co/{src}/tree/{rev}). Review original terms and required notices before redistribution.
Training counts and tokenizer revisions are in config.json. Tokenizers download separately.
Install requirements with Python 3.11. Run `python triad.py speak "नमस्ते" sample.wav` in this folder.
This experimental build has no commercial clearance. A demo only exercises the code path.
""")
    (OUT/"times.json").write_text(json.dumps(times))
    (HERE/"current").write_text(str(OUT))

def timed(text,desc,dest):
    start=time.perf_counter()
    with torch.autocast("cuda",enabled=device=="cuda"):
        w=render(text,desc)
    sf.write(dest,w,sr)
    return time.perf_counter()-start

def audit(run):
    from transformers import pipeline
    from jiwer import cer,wer
    from scipy.signal import resample_poly
    name=registry["JARVIS2"]["source"]
    rev=hub.model_info(name).sha
    recognizer=pipeline("automatic-speech-recognition",model=name,revision=rev,
                        device=0 if device=="cuda" else -1,
                        torch_dtype=torch.float16 if device=="cuda" else torch.float32)
    def hear(p):
        x,hz=sf.read(p,dtype="float32",always_2d=True)
        x=resample_poly(x.mean(1),16000,hz).astype("float32")
        if not 0<len(x)<=30*16000:
            raise ValueError("Use an input clip up to 30 seconds")
        return recognizer(dict(raw=x,sampling_rate=16000),
                          generate_kwargs=dict(language="hi",task="transcribe",num_beams=1))["text"].strip()
    tests=json.loads((run/"tests.json").read_text())
    times=json.loads((run/"times.json").read_text())
    report=[]
    for tag in ["base","v1"]:
        for i,(text,_) in enumerate(tests):
            key=f"{tag}{i}"
            path=run/(key+".wav")
            sec=sf.info(path).duration
            start=time.perf_counter()
            pred=hear(path)
            elapsed=time.perf_counter()-start
            a,b=normal(text),normal(pred)
            report.append(dict(model=tag,clip=i,profile=tests[i][1],reference=text,prediction=pred,
                cer=100*cer(a,b),wer=100*wer(a,b),tts_seconds=times[key],
                tts_rtf=times[key]/sec,asr_seconds=elapsed,asr_rtf=elapsed/sec))
    (run/"results.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))

    load_voice(run/"release")
    sample=os.getenv("INPUT_WAV") or str(run/"base0.wav")
    # Both models remain resident for the timed cascade.
    start=time.perf_counter()
    phrase=hear(sample)
    if not normal(phrase):
        raise ValueError("No speech recognized")
    print("STT",phrase,flush=True)
    timed(phrase,profile("Rohit","CONV"),run/"speech-to-speech.wav")
    dt=time.perf_counter()-start
    print("Speech to speech seconds",round(dt,3),"RTF",round(dt/sf.info(sample).duration,3))
    (run/"s2s.json").write_text(json.dumps(dict(seconds=dt,transcript=phrase,asr_revision=rev)))
    (run/"passed").write_text("reload and audio checks completed")

def benchmark(run):
    load_voice(run/"release")
    times=json.loads((run/"times.json").read_text())
    for i,(text,desc) in enumerate(json.loads((run/"tests.json").read_text())):
        times[f"v1{i}"]=timed(text,desc,run/f"v1{i}.wav")
    (run/"times.json").write_text(json.dumps(times))
    if os.getenv("LONG")=="1":
        for voice in ("Divya","Rohit"):
            pieces=[]
            for i in range(100):
                with torch.autocast("cuda",enabled=device=="cuda"):
                    pieces.extend([render(DEMO[i%len(DEMO)],profile(voice,"CONV")),np.zeros(sr//5)])
                if sum(map(len,pieces))>=180*sr:
                    break
            wave=np.concatenate(pieces)
            if len(wave)<180*sr:
                raise RuntimeError("Long preview too short")
            for n in (60,120,180):
                sf.write(run/f"{voice}-{n}s.wav",wave[:n*sr],sr)

if __name__=="__main__":
    import numpy as np, soundfile as sf, torch
    from huggingface_hub import HfApi
    hub=HfApi()
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    action=sys.argv[1]
    if action=="speak":
        load_voice(HERE)
        timed(sys.argv[2],profile(os.getenv("VOICE","Divya"),os.getenv("STYLE","CONV")),sys.argv[3])
    else:
        registry=json.loads((HERE/"registry.json").read_text())
        if action=="train":
            if device!="cuda":
                raise RuntimeError("Enable Kaggle GPU")
            train(sys.argv[2],sys.argv[3],int(sys.argv[4]))
        elif action in ("benchmark","audit"):
            run=Path((HERE/"current").read_text())
            (run/"passed").unlink(missing_ok=True)
            (benchmark if action=="benchmark" else audit)(run)
        else:
            raise ValueError("Unknown command")
