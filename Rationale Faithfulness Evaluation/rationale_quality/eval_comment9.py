#!/usr/bin/env python3
"""Supplementary rationale quality evaluation: fixed prompt, blinded scoring, resume and paired summary."""
import argparse, csv, hashlib, json, os, random, re, statistics, time
from pathlib import Path
import requests

MODEL = "gemini-2.5-flash"
TEMPERATURE = 0.1
METRICS = ("Factuality_Score", "Biophysical_Soundness_Score")

def make_prompt(hla_seq, pep_seq, reasoning):
    """Render the original template without changing its wording or whitespace."""
    template = Path(__file__).with_name('judge_prompt.txt').read_text(encoding='utf-8')
    values = {'hla_seq': hla_seq, 'pep_seq': pep_seq, 'reasoning': reasoning}
    return re.sub(r'\{(hla_seq|pep_seq|reasoning)\}',
                  lambda match: values[match.group(1)], template)

def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding='utf-8-sig').splitlines() if l.strip()]

def append_jsonl(path, row):
    with Path(path).open('a',encoding='utf-8') as f:
        f.write(json.dumps(row,ensure_ascii=False)+'\n'); f.flush(); os.fsync(f.fileno())

def request_score(session, url, key, row, retries):
    prompt=make_prompt(row['hla_seq'],row['peptide_seq'],row['reasoning_content'])
    payload={'model':MODEL,'messages':[{'role':'user','content':prompt}], 'temperature':TEMPERATURE,'response_format':{'type':'json_object'}}
    # Source, pair ID, corruption type, prediction metadata and gold label are not sent.
    for attempt in range(1,retries+1):
        try:
            response=session.post(url,headers={'Authorization':f'Bearer {key}','Content-Type':'application/json'},json=payload,timeout=120)
            if response.status_code in (400,401,403,404):
                raise SystemExit(f'API HTTP {response.status_code}: verify credentials, URL, model and JSON response-format support.')
            response.raise_for_status(); raw=response.json(); content=raw['choices'][0]['message']['content'].strip()
            content=re.sub(r'^```(?:json)?\s*|\s*```$','',content,flags=re.MULTILINE).strip()
            score=json.loads(content)
            for m in METRICS:
                value=score[m]
                if isinstance(value,bool) or float(value) not in (1,2,3,4,5): raise ValueError('Score outside integer rubric 1–5')
                score[m]=int(float(value))
            if not isinstance(score.get('Evaluation_Reasoning'),str): raise ValueError('Missing justification')
            return {m:score[m] for m in METRICS}|{'Evaluation_Reasoning':score['Evaluation_Reasoning'],'returned_model':raw.get('model'),'response_id':raw.get('id'),'attempts':attempt}
        except (requests.RequestException,ValueError,TypeError,KeyError,IndexError,AttributeError) as exc:
            # Avoid logging API tokens or raw response bodies.
            reason=type(exc).__name__
            if isinstance(exc,requests.HTTPError) and exc.response is not None: reason+=f' HTTP {exc.response.status_code}'
            if attempt<retries: time.sleep(min(2**attempt,30))
    raise RuntimeError(reason)

def write_csv(path, rows, fields):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def summarize(rows, done, out):
    groups=['ImmuneLLM (Original)','Qwen3-235B (Teacher)','ImmuneLLM (Corrupted)']; stats=[]
    for g in groups:
        items=[r for r in rows if r['group']==g]; scores=[done[r['sample_id']] for r in items if r['sample_id'] in done]
        s={'group':g,'n_selected':len(items),'n_scored':len(scores),'n_pending':len(items)-len(scores)}
        for m in METRICS: s[m+'_mean']=round(statistics.mean([d[m] for d in scores]),6) if scores else ''
        stats.append(s)
    write_csv(out/'evaluation_summary.csv',stats,list(stats[0]));
    pairs=[]
    for r in rows:
        if r['group']!='ImmuneLLM (Original)': continue
        p=r['pair_id']; o=done.get(p+'-O'); c=done.get(p+'-C');
        if o is None or c is None: continue
        m=METRICS[0 if r['corruption_type']=='residue_identity' else 1]
        pairs.append({'pair_id':p,'corruption_type':r['corruption_type'],'target_metric':m,**{f'{k}_{v}':d[k] for k in METRICS for v,d in [('original',o),('corrupted',c)]},**{f'{k}_drop':o[k]-c[k] for k in METRICS},'target_drop':o[m]-c[m]})
    pf=['pair_id','corruption_type','target_metric']+[f'{k}_{v}' for k in METRICS for v in ('original','corrupted')]+[f'{k}_drop' for k in METRICS]+['target_drop']
    write_csv(out/'paired_results.csv',pairs,pf)
    ps=[]
    for typ in ('residue_identity','biophysical_statement','all'):
        values=[p['target_drop'] for p in pairs if typ=='all' or p['corruption_type']==typ]; n=len(values)
        ps.append({'corruption_type':typ,'n_complete_pairs':n,'mean_target_drop':round(statistics.mean(values),6) if n else '', 'lower':sum(x>0 for x in values),'tied':sum(x==0 for x in values),'higher':sum(x<0 for x in values),'lower_fraction':round(sum(x>0 for x in values)/n,6) if n else ''})
    write_csv(out/'paired_summary.csv',ps,list(ps[0]));
    for s in stats: print(s)
    for s in ps: print(s)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',default='judge_inputs.jsonl');ap.add_argument('--output_dir',default='results');ap.add_argument('--limit',type=int,default=0,help='Maximum new evaluations; 0 = all pending.');ap.add_argument('--retries',type=int,default=3);ap.add_argument('--summary_only',action='store_true');a=ap.parse_args()
    if a.limit<0 or a.retries<1: ap.error('limit >= 0 and retries >= 1 required')
    path=Path(a.input); rows=read_jsonl(path);out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    assert len({r['sample_id'] for r in rows})==len(rows), 'Duplicate sample ID'
    config={'input_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'model':MODEL,'temperature':TEMPERATURE,'prompt_sha256':hashlib.sha256(make_prompt('H','P','R').encode()).hexdigest()}
    cfg=out/'run_config.json'; result=out/'evaluation_results.jsonl'
    if cfg.exists():
        if json.loads(cfg.read_text())!=config: raise SystemExit('Existing run configuration differs. Use another output_dir.')
    else:
        if result.exists(): raise SystemExit('Existing results lack run_config.json; use another output_dir.')
        cfg.write_text(json.dumps(config,indent=2),encoding='utf-8')
    done={}
    if result.exists():
        for r in read_jsonl(result):
            if r['sample_id'] in done: raise SystemExit('Duplicate saved result ID')
            done[r['sample_id']]=r
    if not a.summary_only:
        key=os.environ.get('JUDGE_API_KEY');url=os.environ.get('JUDGE_API_URL')
        if not key or not url: raise SystemExit('Set JUDGE_API_KEY and JUDGE_API_URL (full chat/completions endpoint) first.')
        pending=[r for r in rows if r['sample_id'] not in done]; pending=pending[:a.limit] if a.limit else pending
        with requests.Session() as session:
            for i,r in enumerate(pending,1):
                try:
                    score=request_score(session,url,key,r,a.retries)
                    entry={'sample_id':r['sample_id'],'group':r['group'],'pair_id':r.get('pair_id'),'corruption_type':r.get('corruption_type'),**score}
                    append_jsonl(result,entry); done[r['sample_id']]=entry;print(f'[{i}/{len(pending)}] {r["sample_id"]}: {score[METRICS[0]]}, {score[METRICS[1]]}',flush=True)
                except RuntimeError as exc:
                    append_jsonl(out/'evaluation_failures.jsonl',{'sample_id':r['sample_id'],'error':str(exc)});print(f'[{i}/{len(pending)}] {r["sample_id"]}: failed; retried on next run',flush=True)
    summarize(rows,done,out)
if __name__=='__main__':main()
