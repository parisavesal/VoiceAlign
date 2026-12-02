import io, wave, shutil, json
from pathlib import Path
import httpx, pytest
from fastapi.testclient import TestClient
from voicealign.core import LiveProvider, ReplayProvider, ProviderError, espeak, run_turn, validate_audio
from voicealign.evaluation import wer, score, scenarios, paired_delta, summarize
from voicealign.benchmark import noisy_wav, benchmark
from voicealign.app import app

@pytest.mark.parametrize('ref,hyp,expected',[('hello world','Hello, world!',0),('a b c','a c',1/3),('a','a b c',2),('a b','x b',.5)])
def test_wer(ref,hyp,expected):assert wer(ref,hyp)==pytest.approx(expected)
def test_rubrics():
    for s in scenarios():
        assert score(s['demo']['constraint_aware'],s['checks'])['all_pass']
        assert 0<=score(s['demo']['baseline'],s['checks'])['score']<1

def test_validation():
    for b,n in [(b'','a.wav'),(b'a','a.exe'),(b'a'* (10*1024*1024+1),'a.wav')]:
        with pytest.raises(ValueError):validate_audio(b,n)

def test_real_local_speech():
    a=espeak('Hello from VoiceAlign.');assert a.mime=='audio/wav'
    with wave.open(io.BytesIO(a.data)) as f:assert f.getnframes()>0
    b=noisy_wav(a.data,42);assert b!=a.data and b==noisy_wav(a.data,42)

def test_live_contract(monkeypatch):
    monkeypatch.setenv('VOICEALIGN_PROVIDER','openai');monkeypatch.setenv('OPENAI_API_KEY','test-key');monkeypatch.setenv('ELEVENLABS_API_KEY','test-tts');monkeypatch.setenv('VOICEALIGN_TTS','elevenlabs')
    seen=[]
    def handler(req):
        seen.append(req.url.path)
        if req.url.path.endswith('transcriptions'):
            assert req.headers['authorization']=='Bearer test-key';assert b'gpt-transcribe' in req.content
            return httpx.Response(200,json={'text':'Hello'})
        if req.url.path.endswith('responses'):
            j=json.loads(req.content);assert j['input']=='Hello' and not j['store'];assert 'explicit user constraint' in j['instructions']
            return httpx.Response(200,json={'status':'completed','output':[{'type':'message','content':[{'type':'output_text','text':'Hi there'}]}],'usage':{'input_tokens':7,'output_tokens':2}})
        assert req.headers['xi-api-key']=='test-tts';assert json.loads(req.content)['text']=='Hi there'
        return httpx.Response(200,content=b'mock-audio',headers={'content-type':'audio/mpeg'})
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        p=LiveProvider(client);r,a=run_turn(p,b'a','sample.wav','constraint_aware')
    assert r.mode=='live' and r.response=='Hi there' and r.input_tokens==7 and a.mime=='audio/mpeg' and len(seen)==3

def test_provider_error(monkeypatch):
    monkeypatch.setenv('VOICEALIGN_PROVIDER','openai');monkeypatch.setenv('OPENAI_API_KEY','key');monkeypatch.setenv('VOICEALIGN_TTS','local')
    with httpx.Client(transport=httpx.MockTransport(lambda req:httpx.Response(429))) as client:
        with pytest.raises(ProviderError,match='429'):LiveProvider(client).transcribe(b'x','a.wav')

def test_app():
    c=TestClient(app);assert c.get('/').status_code==200
    assert len(c.get('/api/scenarios').json())==12
    assert c.get('/api/sample/meeting').content[:4]==b'RIFF'
    r=c.post('/api/demo',data={'scenario':'meeting','strategy':'constraint_aware'});assert r.status_code==200 and r.json()['evaluation']['all_pass']
    assert c.post('/api/demo',data={'scenario':'bad'}).status_code==404
    assert c.post('/api/turn',files={'audio':('a.wav',b'x')}).status_code==400

def test_benchmark(tmp_path):
    p=benchmark('replay',tmp_path,1,('clean','noise10'),2);assert len(p['runs'])==8
    assert all(r['status']=='ok' for r in p['runs']);assert p['paired_score_delta']['matched_pairs']==4
    assert (tmp_path/'report.html').exists() and (tmp_path/'runs.csv').exists()
    assert 'FIXTURE REPLAY' in (tmp_path/'report.html').read_text()


def test_groq_contract(monkeypatch):
    monkeypatch.setenv('VOICEALIGN_PROVIDER','groq')
    monkeypatch.setenv('GROQ_API_KEY','test-groq')
    monkeypatch.setenv('VOICEALIGN_TTS','local')
    def handler(req):
        assert req.url.host=='api.groq.com'
        assert req.headers['authorization']=='Bearer test-groq'
        if req.url.path.endswith('transcriptions'):
            assert b'whisper-large-v3-turbo' in req.content
            return httpx.Response(200,json={'text':'Hello'})
        assert req.url.path.endswith('chat/completions')
        j=json.loads(req.content)
        assert j['model']=='openai/gpt-oss-20b' and j['messages'][1]['content']=='Hello'
        return httpx.Response(200,json={'choices':[{'finish_reason':'stop','message':{'content':'Hi there'}}],'usage':{'prompt_tokens':7,'completion_tokens':2}})
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        r,a=run_turn(LiveProvider(client),b'a','sample.wav','baseline')
    assert r.models['provider']=='groq' and r.response=='Hi there' and a.mime=='audio/wav'
    assert TestClient(app).get('/api/config').json()['live_available']
