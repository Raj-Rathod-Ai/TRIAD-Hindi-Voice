"""Local, authenticated WebSocket TTS endpoint. Streams complete sentence segments."""
import argparse
import asyncio
import hmac
import os
import threading
from fastapi import FastAPI,WebSocket,WebSocketDisconnect
from .engine import VoiceEngine

def create_app(engine,token):
    app=FastAPI(title="TRIAD Native Voice")
    gate=asyncio.Semaphore(1)
    @app.get("/health")
    def health():
        return {"ready":True,"sample_rate":engine.rate,"classes":engine.classes,
                "neural_vocoder":engine.vocoder is not None}
    @app.websocket("/v1/tts/ws")
    async def tts(ws:WebSocket):
        supplied=ws.headers.get("authorization","")
        if not hmac.compare_digest(supplied,"Bearer "+token):
            await ws.close(code=1008)
            return
        await ws.accept()
        try:
            while True:
                req=await ws.receive_json()
                try:
                    if not isinstance(req,dict) or not isinstance(req.get("text"),str):
                        raise ValueError("Expected text")
                    chunks=list(engine.chunks(req["text"]))
                    await ws.send_json({"type":"start","sample_rate":engine.rate,"channels":1,
                                        "encoding":"pcm_s16le","segments":len(chunks)})
                    for i,chunk in enumerate(chunks):
                        async with gate:
                            pcm,stats=await asyncio.to_thread(engine.synthesize,chunk,
                                req.get("gender","female"),req.get("style","CONV"),float(req.get("speed",1.0)))
                        await ws.send_json({"type":"segment","index":i,**stats})
                        raw=pcm.tobytes()
                        for off in range(0,len(raw),4096): await ws.send_bytes(raw[off:off+4096])
                    await ws.send_json({"type":"done"})
                except (ValueError,TypeError,AttributeError) as e:
                    await ws.send_json({"type":"error","message":str(e)})
                except RuntimeError:
                    await ws.send_json({"type":"error","message":"Inference failed; inspect server logs"})
        except WebSocketDisconnect:
            return
    return app

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--acoustic",required=True)
    p.add_argument("--vocoder")
    p.add_argument("--device")
    p.add_argument("--port",type=int,default=8765)
    a=p.parse_args()
    token=os.environ.get("TRIAD_API_TOKEN","")
    if len(token)<24: raise RuntimeError("Set TRIAD_API_TOKEN to a random secret of at least 24 characters")
    import uvicorn
    engine=VoiceEngine(a.acoustic,a.vocoder,a.device)
    uvicorn.run(create_app(engine,token),host="127.0.0.1",port=a.port,ws_max_size=16384)

if __name__=="__main__": main()
