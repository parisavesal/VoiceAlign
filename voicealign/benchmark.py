"""Reproducible paired experiment with synthetic audio and optional real recordings."""
from __future__ import annotations
import argparse, csv, hashlib, html, io, json, random, wave, datetime, statistics
from array import array
from pathlib import Path
from .core import LiveProvider, ReplayProvider, espeak, run_turn, PROMPTS
from .evaluation import ROOT, scenarios, wer, score, summarize, paired_delta, research_analysis

def noisy_wav(data, seed, snr_db=10):
    with wave.open(io.BytesIO(data),'rb') as f:
        params=f.getparams(); samples=array('h',f.readframes(f.getnframes()))
    if params.sampwidth!=2: raise ValueError('Expected 16-bit PCM.')
    rng=random.Random(seed); power=statistics.mean(x*x for x in samples); sigma=(power/(10**(snr_db/10)))**.5
    mixed=array('h',(max(-32768,min(32767,round(x+rng.gauss(0,sigma)))) for x in samples))
    out=io.BytesIO()
    with wave.open(out,'wb') as f: f.setparams(params); f.writeframes(mixed.tobytes())
    return out.getvalue()

def generate_audio(items,conditions,folder):
    folder.mkdir(parents=True,exist_ok=True)
    audio={}
    for i,s in enumerate(items):
        clean=espeak(s['prompt']).data
        for cond in conditions:
            data=clean if cond=='clean' else noisy_wav(clean,42+i)
            path=folder/f"{s['id']}_{cond}.wav";path.write_bytes(data);audio[s['id'],cond]=data
    return audio

def write_report(folder,rows,meta):
    folder.mkdir(parents=True,exist_ok=True)
    summary=summarize(rows); delta=paired_delta(rows)
    payload={'metadata':meta,'summary':summary,'paired_score_delta':delta,'research_analysis':research_analysis(rows),'runs':rows}
    (folder/'results.json').write_text(json.dumps(payload,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    keys=sorted({k for row in rows for k in row if k not in ('checks','models')})
    with (folder/'runs.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(rows)
    esc=lambda x:html.escape(str(x))
    fmt=lambda x,d=2:'—' if x is None else f'{x:.{d}f}'
    pct=lambda x:'—' if x is None else f'{x*100:.1f}%'
    analysis=payload['research_analysis']
    def table_html(headers, entries):
        return '<div class="table"><table><thead><tr>'+''.join('<th>'+esc(x)+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(x)+'</td>' for x in row)+'</tr>' for row in entries)+'</tbody></table></div>'
    def effect(v,metric):
        if v is None:return '—'
        scale=1 if metric=='total_ms' else 100
        unit=' ms' if metric=='total_ms' else ' pp'
        ci=v['bootstrap_95']
        return f'{v["mean_delta"]*scale:+.1f}{unit}' + (f' [{ci[0]*scale:+.1f}, {ci[1]*scale:+.1f}]' if ci else ' (CI unavailable)')
    completion=analysis['completion']
    breakdown=table_html(['Audio','Strategy','Completed / planned','Rubric','WER','Median ms'],[(x['condition'],x['strategy'],f'{x["successes"]}/{x["attempts"]}',pct(x['mean_score']),pct(x['mean_wer']),fmt(x['p50_ms'],1)) for x in analysis['by_condition']])
    noise=table_html(['Strategy','Matched pairs','WER delta (95% CI)','Rubric delta (95% CI)','Latency delta (95% CI)'],[(x['strategy'],x['matched_pairs'],*(effect(x['effects_noise_minus_clean'][m],m) for m in ('wer','score','total_ms'))) for x in analysis['matched_noise']])
    matched=table_html(['Audio','Matched pairs','Rubric delta (95% CI)','Latency delta (95% CI)'],[(x['condition'],x['matched_pairs'],*(effect(x['effects_aware_minus_baseline'][m],m) for m in ('score','total_ms'))) for x in analysis['matched_strategy']])
    research=f'<section class="card"><h2>Completion and robustness</h2><p>{completion["ok"]}/{completion["planned"]} completed · {completion["errors"]} failed slots · {completion["pending"]} pending</p><p>Scores and latencies below describe completed turns only.</p>{breakdown}<h2>Matched noise effect (noise10 minus clean)</h2>{noise}<h2>Matched prompt effect (constraint-aware minus baseline)</h2>{matched}<p>{esc(" ".join(analysis["notes"]))}</p></section>'
    cards=''.join(f'<section class="card"><h2>{esc(s["strategy"].replace("_"," ").title())}</h2><div class="metric">{pct(s["mean_score"])}</div><p>Mean rubric score · {s["successes"]}/{s["attempts"]} successful runs</p><div class="bar"><i style="width:{(s["mean_score"] or 0)*100}%"></i></div><dl><dt>All checks passed</dt><dd>{pct(s["all_pass_rate"])}</dd><dt>Mean word error rate</dt><dd>{pct(s["mean_wer"])}</dd><dt>Median pipeline ms</dt><dd>{fmt(s["p50_ms"],1)}</dd><dt>P95 pipeline ms</dt><dd>{fmt(s["p95_ms"],1)}</dd><dt>STT / LLM / TTS mean ms</dt><dd>{" / ".join(fmt(s[k],1) for k in ("mean_stt_ms","mean_llm_ms","mean_tts_ms"))}</dd></dl></section>' for s in summary)
    table=''.join(f'<tr><td>{esc(r["scenario"])}</td><td>{esc(r["condition"])}</td><td>{esc(r["strategy"])}</td><td>{r["repeat"]}</td><td>{pct(r.get("score"))}</td><td>{pct(r.get("wer"))}</td><td>{fmt(r.get("total_ms"),1)}</td><td>{esc(r["status"])} {esc(r.get("http_status", ""))} {esc(r.get("stage", ""))}</td></tr>' for r in rows)
    warning='FIXTURE REPLAY — Not measured AI quality or API latency. STT and LLM are scripted; only local synthesis executes.' if meta['mode']=='replay' else 'LIVE API RUN — synthetic speech benchmark; not a claim about real-world users or human preference.'
    delta_text='No complete pairs.' if delta is None else f'Mean paired score difference: {delta["mean_delta"]:+.3f}; {delta["matched_pairs"]} complete pairs across {delta["scenario_clusters"]} scenario clusters. Exploratory cluster bootstrap 95% interval: {delta["bootstrap_95"]}.'
    (folder/'report.html').write_text(f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>VoiceAlign | evaluation report</title><style>body{{margin:0;background:#f3f6fa;color:#17283e;font:15px system-ui}}main{{max-width:1100px;margin:auto;padding:40px 20px}}h1{{font-size:38px;margin:6px 0}}h2{{font-size:19px}}.eyebrow{{letter-spacing:2px;color:#0b756f;font-weight:700}}.notice{{padding:16px;background:#fff2d6;border:1px solid #e6c576;border-radius:12px}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:16px;margin:24px 0}}.card{{background:white;border:1px solid #dce5ef;border-radius:16px;padding:22px}}.metric{{font-size:44px;font-weight:700;color:#0b756f}}.bar{{height:8px;background:#e6edf2;border-radius:8px;overflow:hidden}}.bar i{{display:block;background:#0b756f;height:100%}}dl{{display:grid;grid-template-columns:1fr auto;gap:12px}}dd{{margin:0;font-weight:600}}.table{{overflow:auto;background:white;border-radius:12px}}table{{border-collapse:collapse;width:100%;text-align:left}}td,th{{padding:10px;border-bottom:1px solid #e5ebf1;white-space:nowrap}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}a{{color:#0b756f}}</style><main><div class="eyebrow">VOICEALIGN / EXPERIMENT REPORT</div><h1>Voice interaction evaluation</h1><p>{esc(meta['created_utc'])} · {len(rows)} planned slots</p><p class="notice">{esc(warning)}</p><div class="grid">{cards}</div><section class="card"><h2>Paired comparison</h2><p>{esc(delta_text)}</p><p>Rubric checks are lexical proxies; human ratings are needed for semantic correctness, usefulness and naturalness. WER is normalized word edit distance; values can exceed 100%. Latency excludes recording, upload to local backend and playback; includes retry waits within a turn.</p></section>{research}<h2>Per-turn results</h2><div class="table"><table><thead><tr>{''.join('<th>'+h+'</th>' for h in ['Scenario','Audio','Strategy','Repeat','Rubric','WER','Total ms','Status'])}</tr></thead><tbody>{table}</tbody></table></div><h2>Run configuration</h2><pre>{esc(json.dumps(meta,indent=2))}</pre><p>Machine-readable outputs: results.json and runs.csv in the same folder.</p></main></html>''',encoding='utf-8')
    return payload

def benchmark(mode,folder,repeats=1,conditions=('clean','noise10'),limit=None):
    items=scenarios()[:limit]; folder=Path(folder)
    if mode=='live' and (folder/'results.json').exists():
        raise ValueError('Checkpoint already exists. Use voicealign.resume or choose another output folder.')
    audio=generate_audio(items,conditions,folder/'audio')
    rng=random.Random(42); rows=[]; live=LiveProvider() if mode=='live' else None
    try:
        for rep in range(1,repeats+1):
            cases=[(s,c) for s in items for c in conditions];rng.shuffle(cases)
            for s,c in cases:
                strategies=list(PROMPTS);rng.shuffle(strategies)
                for strategy in strategies:
                    b=audio[s['id'],c]; base={'scenario':s['id'],'category':s['category'],'condition':c,'repeat':rep,'strategy':strategy,'audio_sha256':hashlib.sha256(b).hexdigest(),'mode':mode}
                    if live: row={**base,'status':'pending'}
                    else:
                        try:
                            result,_=run_turn(ReplayProvider(s),b,'sample.wav',strategy);row={**base,**result.to_dict(),**score(result.response,s['checks']),'wer':wer(s['prompt'],result.transcript),'status':'ok'}
                        except Exception as exc: row={**base,'status':'error','error_type':type(exc).__name__}
                    rows.append(row)
        meta={'mode':mode,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'seed':42,'repeats':repeats,'conditions':list(conditions),'synthetic_audio':'eSpeak en-us, 155 words/min; noise10 uses nominal 10 dB Gaussian noise before clipping','scenario_sha256':hashlib.sha256((ROOT/'data/scenarios.json').read_bytes()).hexdigest(),'prompts':PROMPTS,'models':live.models if live else ReplayProvider.models,'latency_scope':'server-side STT+LLM+TTS, full audio returned, no playback or microphone time; includes within-turn retries'}
        payload=write_report(folder,rows,meta)
    finally:
        if live:live.close()
    if mode=='live':
        from .resume import resume
        resume(folder,max_new=8,delay=7)
        return json.loads((folder/'results.json').read_text(encoding='utf-8'))
    return payload

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--mode',choices=['replay','live'],default='replay');ap.add_argument('--out',type=Path,default=Path('runs/latest'));ap.add_argument('--repeats',type=int,default=1);ap.add_argument('--conditions',nargs='+',choices=['clean','noise10'],default=['clean','noise10']);ap.add_argument('--limit',type=int);ap.add_argument('--confirm-paid',action='store_true');args=ap.parse_args()
    if args.repeats<1 or args.limit is not None and args.limit<1:ap.error('repeats and limit must be positive')
    if args.mode=='live' and not args.confirm_paid:ap.error('Live mode incurs provider charges; pass --confirm-paid.')
    p=benchmark(args.mode,args.out,args.repeats,tuple(dict.fromkeys(args.conditions)),args.limit)
    print(f"Report: {args.out/'report.html'} | {len(p['runs'])} attempted turns")
    if any(r['status']!='ok' for r in p['runs']):print('Incomplete checkpoint. Continue with python -m voicealign.resume --out YOUR_FOLDER --confirm-paid');raise SystemExit(1)
if __name__=='__main__':main()
