#!/usr/bin/env python3
"""Evaluate frozen, contact-blind residue citations against structural contacts.
Requires numpy and scipy. Primary comparison uses input CDR3/JUNCTION positions.
Random baselines are exact expectations, not a single random draw.
"""
import argparse,csv,json,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import hypergeom

def jsonl(p):
    return [json.loads(s) for s in p.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
def csvrows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def keyed(rows):
    d={x['pdbid']:x for x in rows}
    if len(d)!=len(rows):raise ValueError('Duplicate record ID')
    return d
def write(p,rows):
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def metrics(s,t):
    h=len(s&t);return h/len(t),h/len(s) if s else 0.
def evaluate(a):
    c=keyed(jsonl(a.citations));r=keyed(jsonl(a.contacts));o=keyed(csvrows(a.overlap));p=keyed(jsonl(a.predictions));mp=defaultdict(dict)
    for x in csvrows(a.imgt):
        if x['role']!='cdr3':continue
        k=int(x['seq_pos']);d=mp[x['pdbid']];assert k not in d;d[k]=x
    assert set(c)==set(o)==set(p) and set(r)==set(mp) and set(r)<=set(c)
    assert all(c[i]['prediction']==p[i]['prediction'] and c[i]['ground_truth']==p[i]['ground_truth']==1 for i in c)
    assert all(c[i]['tcr_seq']==p[i]['tcr_seq']==o[i]['cdr3_seq'] and c[i]['peptide_seq']==p[i]['peptide_seq']==o[i]['pep_seq'] for i in c)
    groups={'Full':lambda i:True,'Pair-disjoint':lambda i:int(o[i]['pair_disjoint'])==1,'pTCR-disjoint':lambda i:int(o[i]['tcr_peptide_cdr3_disjoint'])==1,'Joint-disjoint':lambda i:int(o[i]['joint_peptide_cdr3_disjoint'])==1,'Correct':lambda i:c[i]['prediction']==1,'Incorrect':lambda i:c[i]['prediction']==0}
    methods=['Random-5','Length-matched random','All CDR3','Central five','ImmuneLLM','ImmuneLLM (invalid citations penalized)']
    details=[];methods_rows=[]; tests={}; byid={}; rng=np.random.default_rng(a.seed)
    for i,t in r.items():
        q=c[i];seq=t['cdr3_seq'];pep=t['peptide_seq']; L=len(seq);U=set(range(1,L+1));T=set(t['cdr3_contact_positions']);S=set(q['cdr3_cited_positions']); V=set(t['peptide_contact_positions']);W=set(q['peptide_cited_positions']);
        assert seq==q['tcr_seq'] and pep==q['peptide_seq'] and t['contact_cutoff_angstrom']==5.0
        assert set(mp[i])==U and all(mp[i][j]['aa']==seq[j-1] for j in U) and len({x['imgt_label'] for x in mp[i].values()})==L
        assert S<=U and T<=U and T and V and W<=set(range(1,len(pep)+1)) and V<=set(range(1,len(pep)+1))
        # Verify equality of hit counts under one-to-one IMGT conversion.
        imgt=lambda s:{mp[i][j]['imgt_label'] for j in s}
        assert len(imgt(S)&imgt(T))==len(S&T)
        K=len(T);m=len(S);h=len(S&T);inv=len({tuple(x) for x in q['cdr3_invalid_citations']});pinv=len({tuple(x) for x in q['peptide_invalid_citations']});
        rec,prec=metrics(S,T); strict=h/(m+inv) if m+inv else 0.
        k=min(5,L);start=(L-k)//2+1; central=set(range(start,start+k));
        vals={'Random-5':(k/L,K/L),'Length-matched random':(m/L,K/L if m else 0.),'All CDR3':metrics(U,T),'Central five':metrics(central,T),'ImmuneLLM':(rec,prec),'ImmuneLLM (invalid citations penalized)':(rec,strict)}
        pval=float(hypergeom.sf(h-1,L,K,m))
        probs=hypergeom.pmf(np.arange(min(K,m)+1),L,K,m);tests[i]=(probs,h,pval)
        pr,pp=metrics(W,V); ph=len(W&V);both_h=h+ph;both_m=m+len(W)
        row=dict(pdbid=i,prediction=q['prediction'],answer_only=int(q['answer_only']),cdr3_length=L,cdr3_contacts=K,cdr3_citations=m,cdr3_hits=h,invalid_cdr3_claims=inv,invalid_peptide_claims=pinv,unresolved_claims=len(q['unresolved_citations']),cdr3_contact_positions=json.dumps(sorted(T)),cdr3_citation_positions=json.dumps(sorted(S)),cdr3_contact_imgt=json.dumps(sorted(imgt(T))),cdr3_citation_imgt=json.dumps(sorted(imgt(S))),peptide_contact_positions=json.dumps(sorted(V)),peptide_citation_positions=json.dumps(sorted(W)),hypergeom_p=pval,peptide_recall=pr,peptide_precision=pp,peptide_strict_precision=ph/(len(W)+pinv) if len(W)+pinv else 0.,joint_recall=both_h/(K+len(V)),joint_precision=both_h/both_m if both_m else 0.,joint_strict_precision=both_h/(both_m+inv+pinv) if both_m+inv+pinv else 0.,**{k:int(o[i][k]) for k in ['pair_disjoint','tcr_peptide_cdr3_disjoint','joint_peptide_cdr3_disjoint']})
        for method,(rr,prr) in vals.items():
            methods_rows.append(dict(pdbid=i,method=method,recall=rr,precision=prr))
        details.append(row);byid[i]=(row,vals)
    # Each structure is a distinct PDB accession for these inputs. Bootstrap at accession level.
    assert len({i.split('_')[0].lower() for i in r})==len(r),'Repeated PDB accession requires clustered resampling.'
    summary=[]; distributions=[]; sig=[]; classification=[]; deltas=[]; side=[]
    for group,fn in groups.items():
        allids=[i for i in c if fn(i)]; ids=[i for i in r if fn(i)];n=len(ids); assert n
        if group not in ('Correct','Incorrect'):
            classification.append(dict(subset=group,n=len(allids),positive=sum(c[i]['prediction']==1 for i in allids),negative=sum(c[i]['prediction']==0 for i in allids),sensitivity=sum(c[i]['prediction']==1 for i in allids)/len(allids),structural_n=n,structural_positive=sum(c[i]['prediction']==1 for i in ids),structural_negative=sum(c[i]['prediction']==0 for i in ids)))
        ix=rng.integers(0,n,size=(a.bootstrap,n));
        def stats(v):
            z=v[ix].mean(axis=1);lo,hi=np.quantile(z,[.025,.975]);return float(v.mean()),float(lo),float(hi)
        for method in methods:
            vals=np.array([byid[i][1][method] for i in ids]); rr=stats(vals[:,0]);pr=stats(vals[:,1]);summary.append(dict(subset=group,method=method,n=n,recall=rr[0],recall_ci_low=rr[1],recall_ci_high=rr[2],precision=pr[0],precision_ci_low=pr[1],precision_ci_high=pr[2]))
            for j,metric in enumerate(('recall','precision')):
                q=np.quantile(vals[:,j],[0,.25,.5,.75,1]);distributions.append(dict(subset=group,method=method,metric=metric,n=n,min=q[0],q1=q[1],median=q[2],q3=q[3],max=q[4]))
        for base in ('Length-matched random','Central five'):
            v=np.array([np.subtract(byid[i][1]['ImmuneLLM'],byid[i][1][base]) for i in ids]);rr=stats(v[:,0]);pr=stats(v[:,1]);deltas.append(dict(subset=group,baseline=base,n=n,recall_delta=rr[0],recall_ci_low=rr[1],recall_ci_high=rr[2],precision_delta=pr[0],precision_ci_low=pr[1],precision_ci_high=pr[2]))
        # Exact conditional null distribution of total hits, assuming independent random sets per record.
        pmf=np.array([1.]); observed=0
        for i in ids:
            probs,h,pval=tests[i];pmf=np.convolve(pmf,probs);observed+=h
        sig.append(dict(subset=group,n=n,observed_hits=observed,expected_hits=sum(byid[i][0]['cdr3_citations']*byid[i][0]['cdr3_contacts']/byid[i][0]['cdr3_length'] for i in ids),conditional_total_hit_p=float(pmf[observed:].sum()),per_complex_p_lt_005=sum(tests[i][2]<.05 for i in ids),per_complex_bonferroni_lt_005=sum(tests[i][2]<.05/n for i in ids)))
        for scope in ('peptide','joint'):
            vals=np.array([[byid[i][0][scope+'_'+m] for m in ('recall','precision','strict_precision')] for i in ids]); rr,pr,st=(stats(vals[:,j]) for j in range(3));side.append(dict(subset=group,scope=scope,n=n,recall=rr[0],recall_ci_low=rr[1],recall_ci_high=rr[2],precision=pr[0],precision_ci_low=pr[1],precision_ci_high=pr[2],strict_precision=st[0],strict_precision_ci_low=st[1],strict_precision_ci_high=st[2]))
    a.out_dir.mkdir(parents=True,exist_ok=True)
    for filename,rows in [('per_complex.csv',details),('per_complex_methods.csv',methods_rows),('structural_summary.csv',summary),('distribution_summary.csv',distributions),('hypergeom_summary.csv',sig),('classification_summary.csv',classification),('paired_deltas.csv',deltas),('peptide_joint_summary.csv',side)]:write(a.out_dir/filename,rows)
    meta={'n_input':len(c),'n_structural':len(r),'excluded':sorted(set(c)-set(r)),'seed':a.seed,'bootstrap_replicates':a.bootstrap,'ci':'95% percentile bootstrap of macro means over PDB records; random methods use per-record analytical expectations; no adjustment for shared peptide/CDR3 across different PDBs','primary':'CDR3 input JUNCTION positions including terminal anchors; valid mapped citations only; zero precision on empty sets; strict precision counts unique chain-assigned invalid identity/position claims as additional false positives; unresolved chain claims not allocated','central_five':'floor((L-5)/2) zero-based start; five consecutive residues','random':'uniform without replacement, fixed five or matched valid mapped count; exact expectation; zero precision and recall for m=0','hypergeom':'one-sided per-complex enrichment; conditional total-hit null via convolution, assumes independent random draws per fixed structure, not biological generalization; per-complex Bonferroni within each subset','scope':'exact overlap against supplied development corpora only; citation localization, not proof of pairwise interaction or mechanism','inputs':{k:hashlib.sha256(getattr(a,k).read_bytes()).hexdigest() for k in ('citations','contacts','overlap','predictions','imgt')}}
    (a.out_dir/'evaluation_config.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps(classification,indent=2));print('\nFull dataset:');
    for x in summary:
        if x['subset']=='Full':print(x['method'],*[round(x[k]*100,2) for k in ('recall','recall_ci_low','recall_ci_high','precision','precision_ci_low','precision_ci_high')])
    print('\nConditional null:',sig[0])
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for flag,default in [('citations','pdb_citation_results/citations.jsonl'),('contacts','pdb_contact_results/contact_references.jsonl'),('imgt','pdb_imgt_results/imgt_residue_mapping.csv'),('overlap','pdb_overlap_results/pdb_overlap_details.csv'),('predictions','inference_results/predictions.jsonl'),('out-dir','pdb_structural_evaluation')]:p.add_argument('--'+flag,type=Path,default=Path(default))
    p.add_argument('--seed',type=int,default=42);p.add_argument('--bootstrap',type=int,default=10000);evaluate(p.parse_args())
