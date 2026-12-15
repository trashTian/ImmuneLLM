#!/usr/bin/env python3
"""Exact sequence overlap against supplied development corpora (portable reconstruction)."""
import argparse, csv, json
from pathlib import Path
from collections import Counter

def read(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as f:
        r=csv.DictReader(f)
        if not set(fields).issubset(r.fieldnames or []):
            raise ValueError(f"{path}: required fields {fields}; found {r.fieldnames}")
        yield from r

def seq(x):
    s=x.strip().upper()
    if not s or not s.isascii() or not s.isalpha() or s in {"NA","NAN","NULL","NONE"}: raise ValueError(f"Invalid sequence: {x!r}")
    return s

def save(path,rows,fields):
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--pdb",type=Path,default=Path("info_noredudant.csv"))
    a.add_argument("--tcr",type=Path,required=True);a.add_argument("--hla",type=Path,required=True)
    a.add_argument("--tcr-col",default="tcr");a.add_argument("--out-dir",type=Path,default=Path("pdb_overlap_results"));a=a.parse_args()
    rows=list(read(a.pdb,["pdbid","pep_seq","cdr3_seq"]))
    if not rows or len({r['pdbid'] for r in rows})!=len(rows): raise ValueError("Empty or duplicate structural IDs")
    peps={seq(r['pep_seq']) for r in rows}|{'SLLMWITQV'};cdrs={seq(r['cdr3_seq']) for r in rows};pairs={(seq(r['pep_seq']),seq(r['cdr3_seq'])) for r in rows}
    tp,hp,tc,pp=Counter(),Counter(),Counter(),Counter();counts={}
    for task,path in [('pTCR',a.tcr),('pHLA',a.hla)]:
        n=pos=0
        for r in read(path,['peptide','label']+([a.tcr_col] if task=='pTCR' else [])):
            p=seq(r['peptide']);y=r['label'].strip()
            if y not in {'0','0.0','1','1.0'}:raise ValueError(f"Invalid label {y}")
            y=int(float(y));n+=1;pos+=y
            if task=='pTCR':
                t=seq(r[a.tcr_col]);
                if p in peps:tp[p,y]+=1
                if t in cdrs:tc[t,y]+=1
                if (p,t) in pairs:pp[p,t,y]+=1
            elif p in peps:hp[p,y]+=1
        if not n:raise ValueError(f"Empty corpus: {path}")
        counts[task]={'rows':n,'positive':pos,'negative':n-pos};print(task,counts[task])
    def total(c,*key):return sum(c[(*key,y)] for y in (0,1))
    original_fields=list(rows[0]);out=[]
    for r in rows:
        p,t=seq(r['pep_seq']),seq(r['cdr3_seq']);b,h,c,d=total(tp,p),total(hp,p),total(tc,t),total(pp,p,t)
        out.append(dict(r,tcr_peptide_count=b,hla_peptide_count=h,tcr_cdr3_count=c,tcr_pair_count=d,tcr_pair_positive_count=pp[p,t,1],tcr_pair_negative_count=pp[p,t,0],tcr_peptide_seen=int(b>0),hla_peptide_seen=int(h>0),any_peptide_seen=int(b+h>0),cdr3_seen=int(c>0),pair_seen=int(d>0),pair_disjoint=int(d==0),tcr_peptide_cdr3_disjoint=int(b==0 and c==0),joint_peptide_cdr3_disjoint=int(b==0 and h==0 and c==0)))
    a.out_dir.mkdir(parents=True,exist_ok=True);save(a.out_dir/'pdb_overlap_details.csv',out,list(out[0]))
    flags=['tcr_peptide_seen','hla_peptide_seen','any_peptide_seen','cdr3_seen','pair_seen','pair_disjoint','tcr_peptide_cdr3_disjoint','joint_peptide_cdr3_disjoint'];summary=[]
    for flag in flags:
        k=sum(r[flag] for r in out);summary.append(dict(category=flag,n=k,total=len(out),percentage=round(100*k/len(out),6)));print(flag,k,len(out))
    save(a.out_dir/'pdb_overlap_summary.csv',summary,list(summary[0]))
    for flag,name in [('pair_disjoint','pdb_pair_disjoint.csv'),('tcr_peptide_cdr3_disjoint','pdb_tcr_disjoint.csv'),('joint_peptide_cdr3_disjoint','pdb_joint_disjoint.csv')]:
        save(a.out_dir/name,[{k:r[k] for k in original_fields} for r in out if r[flag]],original_fields)
    target='SLLMWITQV';ny={'peptide':target,'structural_records':sum(seq(r['pep_seq'])==target for r in rows),'pTCR_positive':tp[target,1],'pTCR_negative':tp[target,0],'pHLA_positive':hp[target,1],'pHLA_negative':hp[target,0]}
    (a.out_dir/'audit_metadata.json').write_text(json.dumps({'corpora':counts,'ny_eso_1':ny,'scope':'Supplied development corpora; exact sequence matching, all labels included.'},indent=2)+'\n');print(json.dumps(ny,indent=2))
if __name__=='__main__':main()
