"""Private beta API. Local deployment only until security and quality review."""
import asyncio
import datetime as dt
import io
import os
import re
import uuid
import wave
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
import numpy as np
from fastapi import FastAPI, HTTPException, Header, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from pymongo import MongoClient, ReturnDocument
from pymongo.errors import DuplicateKeyError
import redis
from .security import digest,new_token,password_hash,verify_password
from .plans import PLANS

UTC=dt.timezone.utc
RATE_LUA="local n=redis.call('INCR',KEYS[1]); if n==1 then redis.call('EXPIRE',KEYS[1],ARGV[1]) end; return n"
ROOT=Path(__file__).resolve().parent

class Credentials(BaseModel):
    email:str=Field(min_length=3,max_length=254)
    password:str=Field(min_length=12,max_length=128)

class Speech(BaseModel):
    text:str=Field(min_length=1,max_length=1200)
    gender:Literal["female","male"]="female"
    style:str=Field(default="CONV",max_length=32)
    speed:float=Field(default=1.0,ge=0.75,le=1.25)

class KeyName(BaseModel):
    name:str=Field(min_length=1,max_length=60)

class PlanChange(BaseModel):
    email:str=Field(min_length=3,max_length=254)
    plan:Literal["free","pro","business"]

def month():
    return dt.datetime.now(UTC).strftime("%Y_%m")

def now():
    return dt.datetime.now(UTC)

def email_norm(email):
    email=email.strip().lower()
    if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+",email):
        raise HTTPException(422,"Invalid email")
    return email

def make_app():
    @asynccontextmanager
    async def lifespan(app):
        from triad_voice.engine import VoiceEngine
        mongo=MongoClient(os.environ["MONGO_URI"],serverSelectionTimeoutMS=5000,tz_aware=True)
        cache=redis.Redis.from_url(os.environ["REDIS_URL"],socket_timeout=3,decode_responses=True)
        mongo.admin.command("ping"); cache.ping()
        db=mongo[os.getenv("MONGO_DB","triad_voice")]
        db.users.create_index("email",unique=True)
        db.tokens.create_index("digest",unique=True)
        db.tokens.create_index("expires",expireAfterSeconds=0)
        db.events.create_index([("user_id",1),("at",-1)])
        db.events.create_index("at",expireAfterSeconds=90*86400)
        app.state.db=db; app.state.cache=cache
        app.state.engine=VoiceEngine(os.environ["TRIAD_ACOUSTIC"],os.environ["TRIAD_VOCODER"])
        app.state.gate=asyncio.Semaphore(1)
        try: yield
        finally: mongo.close(); cache.close()

    app=FastAPI(title="TRIAD Voice Cloud beta",lifespan=lifespan)
    def db(): return app.state.db
    def rate(key,limit,ttl):
        try: n=int(app.state.cache.eval(RATE_LUA,1,key,ttl))
        except redis.RedisError: raise HTTPException(503,"Rate limiter unavailable")
        if n>limit: raise HTTPException(429,"Rate limit reached")
    def auth(header,session_only=False):
        if not header or not header.startswith("Bearer "): raise HTTPException(401,"Bearer token required")
        token=db().tokens.find_one({"digest":digest(header[7:]),"revoked":False})
        if not token or (token.get("expires") and token["expires"]<=now()):
            raise HTTPException(401,"Invalid or expired token")
        if session_only and token["kind"]!="session": raise HTTPException(403,"Dashboard session required")
        user=db().users.find_one({"_id":token["user_id"]})
        if not user: raise HTTPException(401,"Invalid user")
        return user
    def issue(user,kind,name):
        raw=new_token("tvk" if kind=="api" else "tvs")
        doc={"_id":uuid.uuid4().hex,"digest":digest(raw),"user_id":user["_id"],
             "kind":kind,"name":name,"created":now(),"revoked":False}
        if kind=="session": doc["expires"]=now()+dt.timedelta(hours=8)
        db().tokens.insert_one(doc)
        return {"token":raw,"id":doc["_id"]}
    def reserve(user,n):
        plan=PLANS[user["plan"]]
        rate("tts:"+user["_id"],plan["rpm"],60)
        field="usage."+month()
        # Atomic quota reservation in MongoDB; do not trust a client-supplied plan.
        if n>plan["characters"]: raise HTTPException(429,"Quota exceeded")
        updated=db().users.find_one_and_update({"_id":user["_id"],"plan":user["plan"],
            "$or":[{field:{"$exists":False}},{field:{"$lte":plan["characters"]-n}}]},
            {"$inc":{field:n}},return_document=ReturnDocument.AFTER)
        if not updated: raise HTTPException(429,"Monthly quota exceeded or plan changed")
        return field
    def refund(user,field,n):
        db().users.update_one({"_id":user["_id"],field:{"$gte":n}},{"$inc":{field:-n}})
    def validate_speech(req):
        engine=app.state.engine
        req.style=req.style.upper()
        if req.gender not in engine.classes["gender"] or req.style not in engine.classes["style"]:
            raise HTTPException(422,"Unsupported gender or style")
        try:
            chunks=list(engine.chunks(req.text))
            if not chunks or any(1 in engine.tokenizer.encode(c) for c in chunks):
                raise ValueError("Unknown characters")
        except ValueError as e: raise HTTPException(422,str(e))
        return chunks
    async def acquire():
        try: await asyncio.wait_for(app.state.gate.acquire(),timeout=0.25)
        except asyncio.TimeoutError: raise HTTPException(503,"Voice worker busy; retry")
    async def generate(chunk,req):
        # Shield generation so the worker remains occupied until a running thread finishes.
        task=asyncio.create_task(asyncio.to_thread(app.state.engine.synthesize,chunk,req.gender,req.style,req.speed))
        try: return await asyncio.shield(task)
        except asyncio.CancelledError:
            try: await task
            finally: raise
    def event(user,n,status):
        db().events.insert_one({"user_id":user["_id"],"characters":n,"status":status,"at":now()})

    @app.get("/")
    def dashboard(): return FileResponse(ROOT/"dashboard.html")
    @app.get("/health")
    def health():
        return {"ready":True,"sample_rate":app.state.engine.rate,"classes":app.state.engine.classes,
                "billing_mode":"test","native_vocoder":app.state.engine.vocoder is not None}
    @app.get("/v1/plans")
    def plans(): return {"mode":"test","plans":PLANS}

    @app.post("/v1/register",status_code=201)
    def register(body:Credentials):
        if os.getenv("TRIAD_ALLOW_SIGNUP","false").lower()!="true":
            raise HTTPException(403,"Registration disabled")
        email=email_norm(body.email)
        rate("signup:global",20,60)
        user={"_id":uuid.uuid4().hex,"email":email,"password":password_hash(body.password),
              "plan":"free","usage":{},"created":now()}
        try: db().users.insert_one(user)
        except DuplicateKeyError: raise HTTPException(409,"Account already exists")
        return issue(user,"session","dashboard")

    @app.post("/v1/login")
    def login(body:Credentials):
        email=email_norm(body.email)
        rate("login:"+digest(email),5,300)
        rate("login:global",60,60)
        user=db().users.find_one({"email":email})
        if not user or not verify_password(body.password,user["password"]):
            raise HTTPException(401,"Invalid credentials")
        return issue(user,"session","dashboard")

    @app.post("/v1/logout")
    def logout(authorization:str|None=Header(None)):
        auth(authorization,True)
        db().tokens.update_one({"digest":digest(authorization[7:])},{"$set":{"revoked":True}})
        return {"ok":True}

    @app.get("/v1/me")
    def me(authorization:str|None=Header(None)):
        u=auth(authorization,True)
        return {"email":u["email"],"plan":u["plan"],"used":u.get("usage",{}).get(month(),0),
                "limit":PLANS[u["plan"]]["characters"],"rpm":PLANS[u["plan"]]["rpm"],"billing_mode":"test"}

    @app.get("/v1/keys")
    def keys(authorization:str|None=Header(None)):
        u=auth(authorization,True)
        return list(db().tokens.find({"user_id":u["_id"],"kind":"api","revoked":False},
            {"digest":0,"user_id":0}).sort("created",-1).limit(20))
    @app.post("/v1/keys",status_code=201)
    def create_key(body:KeyName,authorization:str|None=Header(None)):
        u=auth(authorization,True)
        rate("keys:"+u["_id"],5,60)
        if db().tokens.count_documents({"user_id":u["_id"],"kind":"api","revoked":False})>=20:
            raise HTTPException(409,"Revoke unused keys first")
        return issue(u,"api",body.name)
    @app.delete("/v1/keys/{key_id}")
    def revoke_key(key_id:str,authorization:str|None=Header(None)):
        u=auth(authorization,True)
        db().tokens.update_one({"_id":key_id,"user_id":u["_id"],"kind":"api"},{"$set":{"revoked":True}})
        return {"ok":True}

    @app.get("/v1/usage")
    def usage(authorization:str|None=Header(None)):
        u=auth(authorization,True)
        return list(db().events.find({"user_id":u["_id"]},{"_id":0,"user_id":0}).sort("at",-1).limit(50))

    @app.post("/v1/admin/test-plan")
    def test_plan(body:PlanChange,authorization:str|None=Header(None)):
        import hmac
        admin=os.getenv("TRIAD_TEST_ADMIN_TOKEN","")
        if len(admin)<24 or not hmac.compare_digest(authorization or "","Bearer "+admin):
            raise HTTPException(403,"Admin token required")
        result=db().users.update_one({"email":email_norm(body.email)},{"$set":{"plan":body.plan}})
        if not result.matched_count: raise HTTPException(404,"Account not found")
        return {"plan":body.plan,"mode":"test","charged":False}

    @app.post("/v1/tts")
    async def tts(req:Speech,authorization:str|None=Header(None)):
        u=auth(authorization); chunks=validate_speech(req)
        await acquire()
        field=None; n=len(req.text); success=False
        try:
            field=reserve(u,n)
            parts=[]
            for chunk in chunks:
                pcm,_=await generate(chunk,req)
                parts.append(pcm)
            buf=io.BytesIO()
            with wave.open(buf,"wb") as out:
                out.setnchannels(1); out.setsampwidth(2); out.setframerate(app.state.engine.rate)
                out.writeframes(np.concatenate(parts).astype("<i2").tobytes())
            success=True
            event(u,n,"ok")
            return Response(buf.getvalue(),media_type="audio/wav")
        finally:
            try:
                if field and not success: refund(u,field,n)
            finally: app.state.gate.release()

    @app.websocket("/v1/tts/ws")
    async def ws_tts(ws:WebSocket):
        try: auth(ws.headers.get("authorization"))
        except HTTPException:
            await ws.close(code=1008); return
        await ws.accept()
        try:
            while True:
                raw=await asyncio.wait_for(ws.receive_json(),timeout=60)
                field=None; acquired=False; delivered=False; n=0
                try:
                    u=auth(ws.headers.get("authorization"))
                    req=Speech.model_validate(raw)
                    chunks=validate_speech(req); n=len(req.text)
                    await acquire(); acquired=True
                    field=reserve(u,n)
                    await ws.send_json({"type":"start","encoding":"pcm_s16le","sample_rate":app.state.engine.rate,"channels":1})
                    for i,chunk in enumerate(chunks):
                        pcm,stats=await generate(chunk,req)
                        await ws.send_json({"type":"segment","index":i,**stats})
                        # Charge the reservation once any audio is delivered.
                        for start in range(0,len(pcm),2048):
                            await ws.send_bytes(pcm[start:start+2048].astype("<i2").tobytes())
                            delivered=True
                    await ws.send_json({"type":"done"})
                    event(u,n,"ok")
                except HTTPException as e:
                    await ws.send_json({"type":"error","status":e.status_code,"message":e.detail})
                except ValueError:
                    await ws.send_json({"type":"error","status":422,"message":"Invalid speech request"})
                finally:
                    try:
                        if field and not delivered: refund(u,field,n)
                    finally:
                        if acquired: app.state.gate.release()
        except (WebSocketDisconnect,asyncio.TimeoutError): return
    return app

app=make_app()
