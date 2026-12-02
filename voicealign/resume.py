"""Resume failed live benchmark slots without repeating successful interactions."""
from __future__ import annotations
import argparse, datetime, hashlib, json, os, shutil, tempfile, time
from pathlib import Path
from .core import LiveProvider, ProviderError, PROMPTS, run_turn
from .evaluation import ROOT, scenarios, score, wer
from .benchmark import write_report
from .reliability import diagnostics, RetryPolicy


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def save(folder, rows, meta):
    # Generate all files in a temporary directory, then commit JSON last.
    # The JSON is the authoritative checkpoint on restart.
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        tmp = Path(tmp)
        write_report(tmp, rows, meta)
        for name in ('runs.csv','report.html','results.json'):
            os.replace(tmp/name, folder/name)


def resume(folder, max_new=8, delay=7, provider_factory=None, sleep=time.sleep, retries=2, max_wait=65):
    folder = Path(folder)
    checkpoint = folder/'results.json'
    data = json.loads(checkpoint.read_text(encoding='utf-8-sig'))
    meta, rows = data['metadata'], data['runs']
    if meta['mode'] != 'live': raise ValueError('Only live checkpoints can be resumed.')
    if meta['scenario_sha256'] != hashlib.sha256((ROOT/'data/scenarios.json').read_bytes()).hexdigest() or meta['prompts'] != PROMPTS:
        raise ValueError('Scenario definitions or prompts changed. Keep this experiment separate.')
    ids = [(r['scenario'],r['condition'],r['repeat'],r['strategy']) for r in rows]
    if len(set(ids)) != len(ids): raise ValueError('Duplicate experiment slots in checkpoint.')
    items = {s['id']:s for s in scenarios()}
    pending = [i for i,r in enumerate(rows) if r['status'] != 'ok']
    audio = {}
    for i in pending:
        r = rows[i]; k = (r['scenario'],r['condition'])
        if k not in audio: audio[k] = (folder/'audio'/f'{k[0]}_{k[1]}.wav').read_bytes()
        if hashlib.sha256(audio[k]).hexdigest() != r['audio_sha256']:
            raise ValueError(f'Original audio hash differs: {k}. Do not regenerate audio.')
    if not pending:
        print('All slots already completed; no API calls.'); return 0
    provider = provider_factory() if provider_factory else LiveProvider(retry_policy=RetryPolicy(retries=retries,max_wait=max_wait))
    try:
        if meta['models'] != provider.models: raise ValueError('Provider/model/voice configuration differs from original experiment.')
        backup = folder/'results.original.json'
        if not backup.exists(): shutil.copyfile(checkpoint,backup)
        history = meta.setdefault('resume_attempts',[])
        meta['latency_scope']='server-side STT+LLM+TTS, full audio returned, no playback or microphone time; includes within-turn retries on new runs'
        meta['last_retry_policy']={'retries':retries,'max_wait_seconds':max_wait,'between_turn_delay_seconds':delay,'max_new':max_new}
        for n,i in enumerate(pending[:max_new]):
            if n: sleep(delay)
            r=rows[i]; sid,cond,rep,strategy=ids[i]
            base={k:r[k] for k in ('scenario','category','condition','repeat','strategy','audio_sha256','mode')}
            attempt={'scenario':sid,'condition':cond,'repeat':rep,'strategy':strategy,'utc':utc(),'previous_error':r.get('error_type')}
            stop=False
            if hasattr(provider, "retry_events"): provider.retry_events.clear()
            try:
                result,_=run_turn(provider,audio[sid,cond],'sample.wav',strategy)
                rows[i]={**base,**result.to_dict(),**score(result.response,items[sid]['checks']),'wer':wer(items[sid]['prompt'],result.transcript),'status':'ok'}
                attempt['status']='ok'
            except Exception as exc:
                info=diagnostics(exc)
                rows[i]={**base,'status':'error','error_type':type(exc).__name__,**info}
                attempt.update(status='error',error_type=type(exc).__name__,**info)
                # Stop instead of hammering the service; resume in a new session.
                stop=True
            events=list(getattr(provider,'retry_events',[]))
            rows[i]['retry_count']=len(events)
            rows[i]['retry_wait_ms']=round(sum(e['wait_seconds'] for e in events)*1000,3)
            if events: attempt['http_retries']=events
            rows[i]['collected_utc']=utc()
            history.append(attempt)
            meta['last_resume_utc']=utc()
            save(folder,rows,meta)
            print(f'{sid}/{cond}/{strategy}: {attempt["status"]}; {sum(r["status"]=="ok" for r in rows)}/{len(rows)} completed',flush=True)
            if stop:
                print(f'Stopped safely: {attempt.get("error_type")} HTTP {attempt.get("http_status","unknown")} stage {attempt.get("stage","unknown")} Retry-After {attempt.get("retry_after","not supplied")}. Check provider limits before resuming.',flush=True)
                break
        left=sum(r['status']!='ok' for r in rows)
        print(f'{left} slots remaining. Report: {folder/"report.html"}')
        return left
    finally:
        provider.close()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('runs/live-full'))
    ap.add_argument('--max-new',type=int,default=8)
    ap.add_argument('--delay',type=float,default=7)
    ap.add_argument('--retries',type=int,default=2)
    ap.add_argument('--max-wait',type=float,default=65)
    ap.add_argument('--confirm-paid',action='store_true',help='Acknowledge real API requests; no purchase is made by this script.')
    a=ap.parse_args()
    if not a.confirm_paid: ap.error('Pass --confirm-paid to acknowledge live provider usage.')
    if a.max_new<1 or a.delay<0 or a.retries<0 or a.max_wait<=0: ap.error('Invalid batch size or delay.')
    resume(a.out,a.max_new,a.delay,retries=a.retries,max_wait=a.max_wait)

if __name__=='__main__': main()
