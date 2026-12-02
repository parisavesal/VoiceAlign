import httpx, pytest
from voicealign.reliability import RetryPolicy,post_with_retry,diagnostics
from voicealign.evaluation import research_analysis

@pytest.mark.parametrize('status',[429,503])
def test_retry_then_success(status):
    calls=[]; waits=[]; events=[]
    def handler(req):
        calls.append(req)
        return httpx.Response(status,headers={'Retry-After':'4'}) if len(calls)==1 else httpx.Response(200)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result=post_with_retry(client,'https://api.groq.com/openai/v1/chat/completions',{},RetryPolicy(2),lambda info,delay:events.append(info),sleep=waits.append,jitter=lambda:0)
    assert result.status_code==200 and len(calls)==2 and waits==[4] and events[0]['http_status']==status

@pytest.mark.parametrize('status,headers,code',[(401,{},None),(429,{'Retry-After':'3600'},None),(429,{},'insufficient_quota')])
def test_stop_nonretryable(status,headers,code):
    calls=[]; waits=[]
    def handler(req):
        calls.append(req);return httpx.Response(status,headers=headers,json={'error':{'code':code}})
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(httpx.HTTPStatusError):post_with_retry(client,'https://api.groq.com/openai/v1/audio/transcriptions',{},RetryPolicy(2),lambda *a:None,sleep=waits.append)
    assert len(calls)==1 and waits==[]

def test_backoff_bounded():
    waits=[]
    with httpx.Client(transport=httpx.MockTransport(lambda req:httpx.Response(429))) as client:
        with pytest.raises(httpx.HTTPStatusError):post_with_retry(client,'https://api.groq.com/openai/v1/audio/transcriptions',{},RetryPolicy(2),lambda *a:None,sleep=waits.append,jitter=lambda:0)
    assert waits==[2,4]

def test_matched_noise_and_prompt():
    rows=[]
    for strategy in ('baseline','constraint_aware'):
        for condition in ('clean','noise10'):
            rows.append(dict(scenario='x',repeat=1,strategy=strategy,condition=condition,status='ok',wer=0 if condition=='clean' else .2,score=1 if strategy=='constraint_aware' or condition=='clean' else .5,total_ms=200,stt_ms=80,llm_ms=80,tts_ms=40,all_pass=True))
    rows.append(dict(scenario='y',repeat=1,strategy='baseline',condition='clean',status='error'))
    a=research_analysis(rows)
    assert a['completion']==dict(planned=5,ok=4,errors=1,pending=0)
    assert a['matched_noise'][0]['effects_noise_minus_clean']['wer']['mean_delta']==.2
    assert a['matched_strategy'][0]['effects_aware_minus_baseline']['score']['mean_delta']==.25
    assert a['matched_strategy'][0]['effects_aware_minus_baseline']['score']['bootstrap_95'] is None
