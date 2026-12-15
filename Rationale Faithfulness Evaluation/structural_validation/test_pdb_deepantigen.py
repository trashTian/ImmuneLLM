#!/usr/bin/env python3
"""DeepAntigen sequence-level reference on the ImmuneLLM PDB cohort.

Uses the existing local DeepGCN, featurizer and trusted checkpoint. No training,
no threshold tuning, no replacement of unsupported inputs. All cohorts contain
positive examples only; report sensitivity, not ROC-AUC or specificity.
"""
import argparse
import csv
import hashlib
import inspect
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
AA = set('ACDEFGHIKLMNPQRSTVWY')
COHORTS = [('Full', None), ('Pair-disjoint', 'pair_disjoint'),
           ('pTCR-disjoint', 'tcr_peptide_cdr3_disjoint'),
           ('Joint-disjoint', 'joint_peptide_cdr3_disjoint')]


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def read_jsonl(path):
    with path.open(encoding='utf-8-sig') as f:
        return [json.loads(s) for s in f if s.strip()]


def index(rows, name):
    result = {}
    for r in rows:
        k = r['pdbid']
        if not k or k in result:
            raise ValueError(f'{name}: empty/duplicate ID {k!r}')
        result[k] = r
    return result


def seq(s):
    return str(s).strip().upper()


def check_inputs(a):
    rows = read_csv(a.input)
    if not rows:
        raise ValueError('Empty input')
    ids = index(rows, 'input')
    overlap = index(read_csv(a.overlap), 'overlap')
    immune = index(read_jsonl(a.immunellm), 'ImmuneLLM')
    if set(ids) != set(overlap) or set(ids) != set(immune):
        raise ValueError('Input, overlap and ImmuneLLM ID sets differ')
    for r in rows:
        k = r['pdbid']; o = overlap[k]; im = immune[k]
        p, t = seq(r['peptide']), seq(r['tcr'])
        if (p,t) != (seq(o['pep_seq']),seq(o['cdr3_seq'])) or (p,t) != (seq(im['peptide_seq']),seq(im['tcr_seq'])):
            raise ValueError(f'{k}: inconsistent sequences')
        if float(r['label']) != 1 or im['ground_truth'] != 1:
            raise ValueError(f'{k}: expected positive label')
        if im.get('status') != 'ok' or im['prediction'] not in (0,1):
            raise ValueError(f'{k}: invalid ImmuneLLM result')
        for _, flag in COHORTS[1:]:
            if o[flag] not in ('0','1'):
                raise ValueError(f'{k}: invalid overlap flag {flag}')
        r.update(peptide=p,tcr=t,label=1,immunellm_prediction=int(im['prediction']))
        r.update({flag:int(o[flag]) for _,flag in COHORTS[1:]})
        r.update(status='pending',reason='',score_class0=None,score_class1=None,prediction=None,
                 peptide_nodes=None,tcr_nodes=None,peptide_padded_nodes=None,tcr_padded_nodes=None)
        if not p or not t or not set(p)<=AA or not set(t)<=AA:
            r.update(status='unsupported_sequence',reason='Empty or noncanonical sequence; no substitution')
    return rows


def normalize_key(k):
    return '.'.join(x for x in k.split('.') if x != 'module')


def adapt_state(saved, model_state):
    lookup={}
    for k,v in saved.items():
        n=normalize_key(k)
        if n in lookup: raise ValueError(f'Duplicate checkpoint key after normalization: {n}')
        lookup[n]=(k,v)
    mapped={}; used=set(); missing=[]; wrong=[]
    for k,v in model_state.items():
        n=normalize_key(k)
        if n not in lookup:
            missing.append(k); continue
        old,w=lookup[n]
        if tuple(w.shape)!=tuple(v.shape):
            wrong.append((k,list(w.shape),list(v.shape))); continue
        mapped[k]=w; used.add(old)
    extra=sorted(set(saved)-used)
    if missing or wrong or extra:
        raise RuntimeError(f'Checkpoint mismatch: missing={missing}; shape={wrong}; extra={extra}')
    return mapped


def write_csv(path, rows):
    if not rows: raise ValueError(f'No rows for {path}')
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def summarize(rows):
    result=[]
    for name,flag in COHORTS:
        cohort=[r for r in rows if flag is None or r[flag]]
        common=[r for r in cohort if r['status']=='ok']
        for model,col,subset,scope in [('DeepAntigen','prediction',common,'common_valid'),
                                       ('ImmuneLLM','immunellm_prediction',common,'common_valid'),
                                       ('ImmuneLLM','immunellm_prediction',cohort,'all_inputs')]:
            n=len(subset); tp=sum(r[col]==1 for r in subset)
            result.append(dict(cohort=name,scope=scope,model=model,N_initial=len(cohort),N=n,
                               TP=tp,FN=n-tp,sensitivity=tp/n if n else None,
                               not_evaluated=len(cohort)-n))
    return result


def infer(a, rows):
    # Local repository imports, exactly as in the historical test script.
    sys.path.insert(0,str(a.repo.resolve()))
    import torch
    from rdkit import Chem, rdBase
    import torch_geometric
    from torch_geometric.data import Data, Batch
    from load_dataset.featurizer import MolGraphConvFeaturizer
    from networks.pTCR_seq import DeepGCN
    torch.manual_seed(a.seed)
    device=torch.device(a.device if a.device!='auto' else ('cuda' if torch.cuda.is_available() else 'cpu'))
    if device.type=='cuda': torch.cuda.manual_seed_all(a.seed)
    # Historical checkpoint is a local trusted file; older PyTorch lacks weights_only.
    kwargs={'map_location':'cpu'}
    if 'weights_only' in inspect.signature(torch.load).parameters: kwargs['weights_only']=False
    ck=torch.load(str(a.checkpoint),**kwargs)
    if not isinstance(ck,dict) or not {'args','model'}<=set(ck):
        raise ValueError('Expected historical checkpoint with args and model entries')
    model_args=dict(ck['args']); model_args['batchsize']=a.batch_size
    model=DeepGCN(model_args)
    mapped=adapt_state(ck['model'], model.state_dict())
    model.load_state_dict(mapped,strict=True); model.to(device).eval()
    print(f'Checkpoint strictly loaded: {len(mapped)} state entries; device={device}',flush=True)
    cache={}; errors={}
    def graph(s):
        if s in errors: raise ValueError(errors[s])
        if s in cache: return cache[s]
        try:
            mol=Chem.MolFromSequence(s)
            if mol is None: raise ValueError('RDKit MolFromSequence returned None')
            feat=MolGraphConvFeaturizer(use_edges=True)._featurize(mol)
            g=Data(x=torch.Tensor(feat.node_features),edge_index=torch.LongTensor(feat.edge_index),edge_attr=torch.Tensor(feat.edge_features))
            n=int(g.num_nodes)
            if n<=0: raise ValueError('Empty molecular graph')
            # Preserve historical minimum-node padding exactly; count its use.
            pad=max(0,20-n)
            if pad: g.x=torch.cat([g.x,torch.zeros((pad,g.x.size(1)),dtype=g.x.dtype)],dim=0)
            cache[s]=(g,n,pad); return cache[s]
        except Exception as e:
            errors[s]=f'{type(e).__name__}: {e}'; raise
    ready=[]
    for r in rows:
        if r['status']!='pending': continue
        try:
            pg,pn,pp=graph(r['peptide']); tg,tn,tp=graph(r['tcr'])
            r.update(peptide_nodes=pn,tcr_nodes=tn,peptide_padded_nodes=pp,tcr_padded_nodes=tp)
            ready.append((r,pg,tg))
        except Exception as e:
            r.update(status='graph_error',reason=f'{type(e).__name__}: {e}')
    print(f'Graphs ready: {len(ready)}/{len(rows)}',flush=True)
    if not ready: raise RuntimeError('No valid graphs; check featurizer/dependencies')
    with torch.no_grad():
        for start in range(0,len(ready),a.batch_size):
            batch=ready[start:start+a.batch_size]
            pg=Batch.from_data_list([x[1].clone() for x in batch]).to(device)
            tg=Batch.from_data_list([x[2].clone() for x in batch]).to(device)
            y=model(pg,tg)
            if not isinstance(y,torch.Tensor) or tuple(y.shape)!=(len(batch),2):
                raise RuntimeError(f'Expected model output [B,2]; got {type(y)} {getattr(y,"shape",None)}')
            values=y.detach().float().cpu()
            if not torch.isfinite(values).all(): raise RuntimeError('Non-finite model output')
            pred=values.argmax(dim=1).tolist()
            for (r,_,_),v,p in zip(batch,values.tolist(),pred):
                r.update(status='ok',score_class0=v[0],score_class1=v[1],prediction=p)
            print(f'Inference {min(start+len(batch),len(ready))}/{len(ready)}',flush=True)
    return {'torch_version':str(torch.__version__),'pyg_version':torch_geometric.__version__,
            'rdkit_version':rdBase.rdkitVersion,'device':str(device),'loaded_state_entries':len(mapped),
            'model_source':str(Path(inspect.getfile(DeepGCN)).resolve()),
            'model_source_sha256':sha256(Path(inspect.getfile(DeepGCN))),
            'featurizer_source':str(Path(inspect.getfile(MolGraphConvFeaturizer)).resolve()),
            'featurizer_source_sha256':sha256(Path(inspect.getfile(MolGraphConvFeaturizer))),
            'checkpoint_sha256':sha256(a.checkpoint)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path.cwd(),help='Local DeepAntigen root with networks/ and load_dataset/')
    p.add_argument('--checkpoint',type=Path,default=None,help='Trusted existing checkpoint; default REPO/checkpoints_tcr/best_tcr_model.pt')
    p.add_argument('--input',type=Path,default=ROOT/'pdb_contact_results/inference_all.csv')
    p.add_argument('--overlap',type=Path,default=ROOT/'pdb_overlap_results/pdb_overlap_details.csv')
    p.add_argument('--immunellm',type=Path,default=ROOT/'inference_results/predictions.jsonl')
    p.add_argument('--out-dir',type=Path,default=ROOT/'deepantigen_results')
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--device',default='auto')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--limit',type=int,default=None)
    p.add_argument('--validate-only',action='store_true',help='Check data without importing model dependencies')
    a=p.parse_args()
    if a.batch_size<1 or (a.limit is not None and a.limit<1): p.error('batch size and limit must be positive')
    a.repo=a.repo.resolve()
    a.checkpoint=(a.checkpoint or a.repo/'checkpoints_tcr/best_tcr_model.pt').resolve()
    rows=check_inputs(a)
    print('Input audit:',json.dumps({'N':len(rows),'status':dict(Counter(r['status'] for r in rows)),
          'unsupported_ids':[r['pdbid'] for r in rows if r['status']=='unsupported_sequence']}),flush=True)
    if a.validate_only: return
    rows=rows[:a.limit] if a.limit is not None else rows
    if not a.checkpoint.is_file(): raise FileNotFoundError(a.checkpoint)
    if a.out_dir.exists() and any(a.out_dir.iterdir()):
        raise FileExistsError(f'Nonempty output directory: {a.out_dir}; choose a fresh directory')
    a.out_dir.mkdir(parents=True,exist_ok=True)
    extra=infer(a,rows)
    if any(r['status']=='pending' for r in rows): raise RuntimeError('Incomplete inference')
    summaries=summarize(rows)
    write_csv(a.out_dir/'predictions.csv',rows)
    write_csv(a.out_dir/'classification_summary.csv',summaries)
    summary={'input_records':len(rows),'status_counts':dict(Counter(r['status'] for r in rows)),
             'failed_ids':[r['pdbid'] for r in rows if r['status']!='ok'],
             'padded_records':sum(bool(r['peptide_padded_nodes'] or r['tcr_padded_nodes']) for r in rows),
             'results':summaries}
    config={**{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},**extra,
            'input_sha256':sha256(a.input),'overlap_sha256':sha256(a.overlap),'immunellm_sha256':sha256(a.immunellm),
            'decision':'argmax over raw model outputs, identical to historical script; scores not assumed probabilities',
            'graph_padding':'Historical zero-node-feature padding to minimum 20 nodes; no added edges',
            'overlap_scope':'ImmuneLLM development corpora only, not DeepAntigen training corpus'}
    for filename,obj in [('run_config.json',config),('classification_summary.json',summary)]:
        (a.out_dir/filename).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('\n========== DEEPANTIGEN REFERENCE SUMMARY ==========')
    print(json.dumps(summary,indent=2,allow_nan=False))

if __name__=='__main__': main()
