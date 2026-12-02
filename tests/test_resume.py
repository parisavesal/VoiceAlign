import json, hashlib, httpx
from voicealign import resume as mod
from voicealign.core import ReplayProvider, ProviderError, PROMPTS
from voicealign.evaluation import ROOT, scenarios
from voicealign.benchmark import benchmark

class FakeLive(ReplayProvider):
    mode='live'
    models={'provider':'test'}
    def __init__(self): self.scenario=scenarios()[0]; self.calls=0
    def transcribe(self,audio,filename): self.calls+=1; return super().transcribe(audio,filename)
    def close(self): pass

def checkpoint(tmp):
    p=benchmark('replay',tmp,1,('clean',),1)
    p['metadata'].update(mode='live',models=FakeLive.models)
    for r in p['runs']: r['mode']='live'
    r=p['runs'][1]; r['status']='error';r['error_type']='ProviderError'
    (tmp/'results.json').write_text(json.dumps(p),encoding='utf-8')
    return p

def test_resume_preserves_success(tmp_path):
    p=checkpoint(tmp_path); fake=FakeLive()
    assert mod.resume(tmp_path,provider_factory=lambda:fake,sleep=lambda _:None)==0
    q=json.loads((tmp_path/'results.json').read_text(encoding='utf-8'))
    assert q['runs'][0]==p['runs'][0] and fake.calls==1
    assert (tmp_path/'results.original.json').exists()
    assert mod.resume(tmp_path,provider_factory=lambda:fake)==0 and fake.calls==1

def test_stop_and_record_429(tmp_path):
    checkpoint(tmp_path)
    class Limited(FakeLive):
        def transcribe(self,*args):
            req=httpx.Request('POST','https://api.groq.com/openai/v1/audio/transcriptions')
            try: httpx.Response(429,request=req,headers={'Retry-After':'60'}).raise_for_status()
            except httpx.HTTPStatusError as exc: raise ProviderError('429') from exc
    assert mod.resume(tmp_path,provider_factory=Limited)==1
    p=json.loads((tmp_path/'results.json').read_text(encoding='utf-8'))
    assert p['runs'][1]['http_status']==429 and p['runs'][1]['stage']=='stt' and p['runs'][1]['retry_after']=='60'

def test_audio_mismatch(tmp_path):
    checkpoint(tmp_path)
    next((tmp_path/'audio').glob('*.wav')).write_bytes(b'changed')
    import pytest
    with pytest.raises(ValueError,match='audio hash'): mod.resume(tmp_path,provider_factory=FakeLive)

def test_fresh_live_checkpoint_before_calls(tmp_path,monkeypatch):
    import voicealign.benchmark as bm
    monkeypatch.setattr(bm,'LiveProvider',FakeLive)
    def interrupted(folder,**kwargs):
        d=json.loads((folder/'results.json').read_text(encoding='utf-8'))
        assert len(d['runs'])==2 and all(r['status']=='pending' for r in d['runs'])
        raise KeyboardInterrupt
    monkeypatch.setattr(mod,'resume',interrupted)
    import pytest
    with pytest.raises(KeyboardInterrupt):bm.benchmark('live',tmp_path,1,('clean',),1)
    fake=FakeLive()
    monkeypatch.undo()
    assert mod.resume(tmp_path,provider_factory=lambda:fake,sleep=lambda _:None)==0
    assert fake.calls==2
