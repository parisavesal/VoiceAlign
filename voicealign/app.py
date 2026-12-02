"""Local-only FastAPI interface. Credentials stay on the server."""
import base64, os, shutil
from pathlib import Path
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from .core import LiveProvider, ReplayProvider, ProviderError, MAX_AUDIO, espeak, run_turn
from .evaluation import ROOT, scenarios, score, wer
app=FastAPI(title='VoiceAlign',version='1.0.0')
STATIC=Path(__file__).parent/'static'
app.mount('/static',StaticFiles(directory=STATIC),name='static')
@app.get('/')
def index():return FileResponse(STATIC/'index.html')
@app.get('/api/config')
def config():
    backend=os.getenv('VOICEALIGN_PROVIDER','openai').strip().lower()
    key_name='GROQ_API_KEY' if backend=='groq' else 'OPENAI_API_KEY'
    return {'provider':backend,'live_available':backend in {'groq','openai'} and bool(os.getenv(key_name,'').strip()),'local_tts_available':bool(shutil.which('espeak-ng') or shutil.which('espeak')),'tts':os.getenv('VOICEALIGN_TTS','auto'),'max_audio_mib':10}
@app.get('/api/scenarios')
def list_scenarios():return [{k:s[k] for k in ('id','category','prompt')} for s in scenarios()]
def lookup(sid):
    for s in scenarios():
        if s['id']==sid:return s
    raise HTTPException(404,'Unknown scenario.')
def payload(r,a,s=None):
    return {**r.to_dict(),'audio_base64':base64.b64encode(a.data).decode(),'audio_mime':a.mime,'evaluation':{**score(r.response,s['checks']),'wer':wer(s['prompt'],r.transcript)} if s else None}
@app.get('/api/sample/{sid}')
def sample(sid:str):
    from fastapi.responses import Response
    try:return Response(espeak(lookup(sid)['prompt']).data,media_type='audio/wav')
    except ProviderError as exc:raise HTTPException(503,str(exc))
@app.post('/api/demo')
def demo(scenario: str=Form(...),strategy: str=Form('baseline')):
    s=lookup(scenario)
    try:
        audio=espeak(s['prompt']);r,a=run_turn(ReplayProvider(s),audio.data,'sample.wav',strategy);return payload(r,a,s)
    except ValueError as exc:raise HTTPException(400,str(exc))
    except ProviderError as exc:raise HTTPException(503,str(exc))
@app.post('/api/turn')
async def turn(audio: UploadFile=File(...),strategy:str=Form('baseline'),consent:bool=Form(False),scenario:str=Form('')):
    if not consent:raise HTTPException(400,'Confirm that this recording may be sent to external APIs.')
    try:b=await audio.read(MAX_AUDIO+1)
    finally:await audio.close()
    if len(b)>MAX_AUDIO:raise HTTPException(413,'Recording exceeds 10 MiB.')
    s=lookup(scenario) if scenario else None
    def execute():
        p=LiveProvider()
        try:r,a=run_turn(p,b,audio.filename or 'recording.wav',strategy);return payload(r,a,s)
        finally:p.close()
    try:return await run_in_threadpool(execute)
    except ValueError as exc:raise HTTPException(400,str(exc))
    except ProviderError as exc:raise HTTPException(502,str(exc))
@app.get('/demo-report')
def report():return FileResponse(ROOT/'docs/demo-report.html')
