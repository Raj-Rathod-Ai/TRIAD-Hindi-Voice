import argparse
import json
import time
from pathlib import Path
import soundfile as sf
import numpy as np
from .engine import VoiceEngine

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--acoustic",required=True)
    p.add_argument("--vocoder")
    p.add_argument("--text",default="नमस्कार! आज हम कुछ नया सीखेंगे।")
    p.add_argument("--gender",default="female")
    p.add_argument("--style",default="CONV")
    p.add_argument("--output",required=True)
    a=p.parse_args()
    start=time.perf_counter()
    engine=VoiceEngine(a.acoustic,a.vocoder)
    load_seconds=time.perf_counter()-start
    chunks=list(engine.chunks(a.text))
    # Warm up on the first sentence before measuring.
    engine.synthesize(chunks[0],a.gender,a.style)
    waves=[]
    stats=[]
    for chunk in chunks:
        audio,s=engine.synthesize(chunk,a.gender,a.style)
        waves.append(audio); stats.append(s)
    path=Path(a.output)
    path.parent.mkdir(parents=True,exist_ok=True)
    sf.write(path,np.concatenate(waves),engine.rate,subtype="PCM_16")
    print(json.dumps({"load_seconds":load_seconds,"segments":stats,
        "warm_first_segment_seconds":stats[0]["inference_seconds"],
        "overall_rtf":sum(s["inference_seconds"] for s in stats)/sum(s["seconds"] for s in stats),
        "device":str(engine.device),"output":str(path)},indent=2))

if __name__=="__main__": main()
