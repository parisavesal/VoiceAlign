"""Transparent deterministic metrics; not a substitute for human judgement."""
from __future__ import annotations
import re, json, statistics, math, random
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def words(text): return re.findall(r"\w+(?:['’-]\w+)*",text.casefold(),flags=re.UNICODE)

def wer(reference,hypothesis):
    a,b=words(reference),words(hypothesis)
    if not a: raise ValueError('Reference transcript must not be empty.')
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]
        for j,y in enumerate(b,1): cur.append(min(prev[j]+1,cur[-1]+1,prev[j-1]+(x!=y)))
        prev=cur
    return prev[-1]/len(a)

def score(response,checks):
    details=[]
    for check in checks:
        kind=check['kind']; value=check['value']
        if kind=='contains': passed=bool(re.search(value,response,re.I))
        elif kind=='excludes': passed=not re.search(value,response,re.I)
        elif kind=='max_words': passed=len(words(response))<=value
        elif kind=='question': passed=response.count('?')==value
        else: raise ValueError(f'Unknown rubric check: {kind}')
        details.append({'name':check['name'],'passed':passed})
    if not details: raise ValueError('Rubric cannot be empty.')
    return {'score':sum(x['passed'] for x in details)/len(details),'all_pass':all(x['passed'] for x in details),'checks':details}

def scenarios():
    items=json.loads((ROOT/'data/scenarios.json').read_text())
    if len({s['id'] for s in items})!=len(items): raise ValueError('Duplicate scenario IDs.')
    return items

def percentile(values,p):
    if not values:return None
    s=sorted(values); i=(len(s)-1)*p; lo=math.floor(i); hi=math.ceil(i)
    return s[lo]+(s[hi]-s[lo])*(i-lo)

def summarize(rows):
    result=[]
    for strategy in sorted({r['strategy'] for r in rows}):
        allrows=[r for r in rows if r['strategy']==strategy]; good=[r for r in allrows if r['status']=='ok']
        mean=lambda k:statistics.mean(r[k] for r in good) if good else None
        result.append({'strategy':strategy,'attempts':len(allrows),'successes':len(good),'failure_rate':1-len(good)/len(allrows),'mean_wer':mean('wer'),'mean_score':mean('score'),'all_pass_rate':mean('all_pass'),'p50_ms':percentile([r['total_ms'] for r in good],.5),'p95_ms':percentile([r['total_ms'] for r in good],.95),'mean_stt_ms':mean('stt_ms'),'mean_llm_ms':mean('llm_ms'),'mean_tts_ms':mean('tts_ms')})
    return result

def paired_delta(rows,seed=42):
    # Match scenario, acoustic condition and repetition; cluster by scenario.
    pairs={}
    for r in rows:
        if r['status']=='ok': pairs.setdefault((r['scenario'],r['condition'],r['repeat']),{})[r['strategy']]=r['score']
    clusters={}
    for (sid,_,_),v in pairs.items():
        if {'baseline','constraint_aware'}<=v.keys(): clusters.setdefault(sid,[]).append(v['constraint_aware']-v['baseline'])
    values=[statistics.mean(v) for v in clusters.values()]
    if not values:return None
    rng=random.Random(seed); sims=[statistics.mean(rng.choices(values,k=len(values))) for _ in range(2000)]
    return {'scenario_clusters':len(values),'matched_pairs':sum(map(len,clusters.values())),'mean_delta':statistics.mean(values),'bootstrap_95':[percentile(sims,.025),percentile(sims,.975)] if len(values)>1 else None}


def cluster_effect(values_by_scenario, seed=42):
    """Equal weight per scenario, deterministic cluster bootstrap (exploratory)."""
    values=[statistics.mean(v) for v in values_by_scenario.values()]
    if not values:return None
    rng=random.Random(seed)
    sims=[statistics.mean(rng.choices(values,k=len(values))) for _ in range(2000)]
    return {'pairs':sum(map(len,values_by_scenario.values())), 'scenario_clusters':len(values),
            'mean_delta':statistics.mean(values), 'bootstrap_95':[percentile(sims,.025),percentile(sims,.975)] if len(values)>1 else None}


def research_analysis(rows):
    """Matched noise contrasts and strategy effects; never impute failed runs."""
    conditions=sorted({r['condition'] for r in rows})
    good=[r for r in rows if r['status']=='ok']
    # Within-strategy matched clean/noisy turns: same scenario and repetition.
    noise=[]
    for strategy in sorted({r['strategy'] for r in rows}):
        pairs={}
        for r in good:
            if r['strategy']==strategy: pairs.setdefault((r['scenario'],r['repeat']),{})[r['condition']]=r
        matched=[(sid,v['clean'],v['noise10']) for (sid,_),v in pairs.items() if {'clean','noise10'}<=v.keys()]
        effects={}
        for metric in ('wer','score','total_ms'):
            clusters={}
            for sid,clean,noisy in matched: clusters.setdefault(sid,[]).append(noisy[metric]-clean[metric])
            effects[metric]=cluster_effect(clusters)
        noise.append({'strategy':strategy,'matched_pairs':len(matched),'effects_noise_minus_clean':effects})
    comparisons=[]
    for cond in ['all',*conditions]:
        pairs={}
        for r in good:
            if cond=='all' or r['condition']==cond: pairs.setdefault((r['scenario'],r['condition'],r['repeat']),{})[r['strategy']]=r
        matched=[(sid,v['baseline'],v['constraint_aware']) for (sid,_,_),v in pairs.items() if {'baseline','constraint_aware'}<=v.keys()]
        effects={}
        for metric in ('score','total_ms','wer'):
            clusters={}
            for sid,base,aware in matched: clusters.setdefault(sid,[]).append(aware[metric]-base[metric])
            effects[metric]=cluster_effect(clusters)
        comparisons.append({'condition':cond,'matched_pairs':len(matched),'effects_aware_minus_baseline':effects})
    return {'by_condition':[{'condition':c,**s} for c in conditions for s in summarize([r for r in rows if r['condition']==c])],
            'matched_noise':noise,'matched_strategy':comparisons,
            'completion':{'planned':len(rows),'ok':len(good),'errors':sum(r['status']=='error' for r in rows),'pending':sum(r['status']=='pending' for r in rows)},
            'notes':['Complete-case estimates; missingness may bias results.','Equal scenario weighting; 2,000 cluster-bootstrap draws; intervals exploratory.','Latency includes any within-turn retry wait on new runs; excludes recording and playback.','Synthetic speech and lexical rubric, not human preference or real-world accuracy.']}
