#!/usr/bin/env python3
"""Blind extraction of explicit sequence-indexed residue citations.
Reads only predictions.jsonl (sequence and rationale text). No contact or PDB data.
The output is a conservative citation inventory, not a semantic interaction parser.
"""
import argparse, csv, hashlib, json, re
from collections import Counter
from pathlib import Path

AA3 = dict(zip('Ala Arg Asn Asp Cys Gln Glu Gly His Ile Leu Lys Met Phe Pro Ser Thr Trp Tyr Val'.split(), 'ARNDCQEGHILKMFPSTWYV'))
FULL = dict(zip('Alanine Arginine Asparagine Aspartate Cysteine Glutamine Glutamate Glycine Histidine Isoleucine Leucine Lysine Methionine Phenylalanine Proline Serine Threonine Tryptophan Tyrosine Valine'.split(), 'ARNDCQEGHILKMFPSTWYV'))
FULL.update({'Aspartic acid':'D','Glutamic acid':'E'})
NAMES = {k.lower():v for k,v in {**AA3,**FULL}.items()}
AA = 'ACDEFGHIKLMNPQRSTVWY'
NAME = '(?:'+'|'.join(re.escape(x) for x in sorted(NAMES,key=len,reverse=True))+')'
RES = r'(?:(?i:'+NAME+r')|['+AA+r'])'
# Capture the model's literal identity/position, never infer the amino acid from the input.
DIRECT = re.compile(r'(?<![\w])(?P<aa>'+RES+r')\s*[- ]?\s*(?:at\s+(?:position|residue)\s+)?(?P<pos>\d{1,3})(?!\w|\.\d)')
POSITIONAL = re.compile(r'(?<![\w])(?P<aa>'+RES+r')\s*(?:\(\s*|at\s+)(?:(?P<chain>TCR(?:\s+CDR3)?|CDR3|peptide)\s+)?(?i:position|residue)\s+(?P<pos>\d{1,3})(?!\w|\.\d)')
REVERSE = re.compile(r'(?i:\b(?:residue|position)\s+)(?P<pos>\d{1,3})\s*[:=–-]\s*(?P<aa>'+RES+r')(?![A-Za-z0-9_])')
# Explicit residue-letter motifs with stated endpoints. No bare region claims.
RANGE = re.compile(r'(?i:\b(?:residues|positions)\s+)(\d{1,3})\s*[-–—]\s*(\d{1,3})(?:\s+of\s+[A-Z]{5,})?\s*(?:[:=,]\s*|\s*\(\s*)(['+AA+r'](?:[- ]?['+AA+r'])+)(?![A-Za-z])')
DUAL_RANGE = re.compile(r'(?i:\b(?:residues|positions)\s+)(\d{1,3})\s*[-–—]\s*(\d{1,3})\s*\(0-indexed:\s*positions\s+(\d{1,3})\s*[-–—]\s*(\d{1,3})\)\s*of\s+[A-Z]{5,}\s*=\s*(['+AA+r']+)(?![A-Za-z])')
ROLE = r'(?:TCR(?:\s+CDR3)?|CDR3|peptide)'
POST = re.compile(r'^\s*\(\s*('+ROLE+r')(?:\s+(?:center|core|residues?))?\s*\)', re.I)
PRE = re.compile(r'\b('+ROLE+r')\s*(?:[\-:]\s*|\s+(?:residue\s+)?)$',re.I)
# Slash/comma/and joined references share explicit chain tags only when tagged as a group.
JOIN = re.compile(r'^(?:\s*[/,]\s*|\s+and\s+)$',re.I)
LAB = re.compile(r'^(?:[-+•]\s*|\d+[.)]\s*)?\s*(?:TCR\s+)?(CDR3|TCR|Peptide)(?:\s+[\w-]+){0,5}\s*:',re.I)
TAG = re.compile(r'\b('+ROLE+r')\b', re.I)

def role(s): return 'peptide' if s.lower()=='peptide' else 'cdr3'
def aa(s): return NAMES.get(s.lower(),s.upper())
def clean(s):
    return s.translate(str.maketrans('⁰¹²³⁴⁵⁶⁷⁸⁹','0123456789')).replace('**','').replace('`','').replace('*','')

def spans(line):
    found=[]
    for pat in (POSITIONAL,DIRECT,REVERSE):
        for m in pat.finditer(line):
            # e.g. Gly7, R7, Residue 7: Glycine. Exclude decimal pKa, full sequence strings.
            if any(m.start() < x['end'] and m.end() > x['start'] for x in found): continue
            found.append({'start':m.start(),'end':m.end(),'aa':aa(m['aa']),'pos':int(m['pos']),'source':'explicit_residue','literal':m.group(),'inline_role':m.groupdict().get('chain')})
    for m in DUAL_RANGE.finditer(line):
        a,b,c,d=map(int,m.groups()[:4]); motif=m[5]
        if a==c+1 and b==d+1 and b-a+1==len(motif):
            for i,letter in enumerate(motif):
                found.append({'start':m.start(),'end':m.end(),'aa':letter,'pos':a+i,'source':'explicit_motif_range','literal':m.group(),'inline_role':None})
    for m in RANGE.finditer(line):
        a,b=int(m[1]),int(m[2]); motif=re.sub(r'[- ]','',m[3]);
        if b-a+1==len(motif) and 1<=len(motif)<=30:
            for i,letter in enumerate(motif):
                found.append({'start':m.start(),'end':m.end(),'aa':letter,'pos':a+i,'source':'explicit_motif_range','literal':m.group(),'inline_role':None})
    return sorted(found,key=lambda x:(x['start'],x['end'],x['pos']))

def extract(row):
    seqs={'cdr3':row['tcr_seq'],'peptide':row['peptide_seq']}; ledger=[]; scope=None; scope_indent=-1
    txt=row['reasoning_content']
    for li,raw in enumerate(txt.splitlines(),1):
        line=clean(raw); stripped=line.strip(); indent=len(line)-len(line.lstrip())
        if not stripped: continue
        if stripped.startswith('#'):
            scope=None; scope_indent=-1; continue
        label=LAB.match(stripped)
        # Scope applies to the named list and its indented children. Never to later sibling analysis.
        if label:
            scope=role(label[1]); scope_indent=indent
        elif indent<=scope_indent:
            scope=None; scope_indent=-1
        items=spans(line)
        if not items: continue
        # Group adjacent slash/comma/and separated references, retaining all motif members.
        groups=[]
        for it in items:
            if groups and (it['start']<groups[-1][-1]['end'] or JOIN.fullmatch(line[groups[-1][-1]['end']:it['start']])): groups[-1].append(it)
            else: groups.append([it])
        for g in groups:
            lo=min(t['start'] for t in g); hi=max(t['end'] for t in g)
            post=POST.match(line[hi:]); pre=PRE.search(line[:lo]); explicit=[]
            if post: explicit.append(role(post[1]))
            if pre: explicit.append(role(pre[1]))
            for it in g:
                # A range statement often has a local chain marker before the range.
                chosen=None; evidence='none'
                if it.get('inline_role'): chosen=role(it['inline_role']); evidence='inline_chain_tag'
                elif len(set(explicit))==1: chosen=explicit[0]; evidence='adjacent_chain_tag'
                elif len(set(explicit))>1: evidence='conflicting_chain_tags'
                elif scope and len(set(role(m[1]) for m in TAG.finditer(line)))<=1:
                    chosen=scope; evidence='named_list_scope'
                elif it['source']=='explicit_motif_range':
                    before=line[:lo]; tags=list(TAG.finditer(before))
                    if tags and lo-tags[-1].end()<=100:
                        chosen=role(tags[-1][1]); evidence='range_context'
                p,a=it['pos'],it['aa']; matches=[k for k,s in seqs.items() if 1<=p<=len(s) and s[p-1]==a]
                if chosen is None and evidence!='conflicting_chain_tags' and len(matches)==1:
                    chosen=matches[0]; evidence='unique_exact_sequence_match'
                if chosen is None: status='ambiguous_chain' if len(matches)>1 or evidence=='conflicting_chain_tags' else 'unresolved_identity_or_index'
                elif not 1<=p<=len(seqs[chosen]): status='out_of_range'
                elif seqs[chosen][p-1]!=a: status='identity_mismatch'
                else: status='mapped'
                ledger.append(dict(pdbid=row['pdbid'],line_no=li,**it,role=chosen or '',role_evidence=evidence,status=status,matching_roles=';'.join(matches),text=raw))
    # Deduplicate citations by chain, identity, and original position; count positions only once.
    mapped={k:sorted({c['pos'] for c in ledger if c['role']==k and c['status']=='mapped'}) for k in seqs}
    invalid={k:sorted({(c['aa'],c['pos']) for c in ledger if c['role']==k and c['status'] in ('out_of_range','identity_mismatch')}) for k in seqs}
    unresolved=sorted({(c['aa'],c['pos'],c['status']) for c in ledger if not c['role']})
    empty=bool(re.fullmatch(r'\s*\[\[(?:Yes|No)\]\]\s*',txt,re.I)) or not txt.strip()
    rec=dict(pdbid=row['pdbid'],tcr_seq=seqs['cdr3'],peptide_seq=seqs['peptide'],prediction=row['prediction'],ground_truth=row['ground_truth'],answer_only=empty,
             cdr3_cited_positions=mapped['cdr3'],peptide_cited_positions=mapped['peptide'],cdr3_invalid_citations=invalid['cdr3'],peptide_invalid_citations=invalid['peptide'],unresolved_citations=unresolved,mention_events=len(ledger))
    return rec,ledger

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,default=Path('inference_results/predictions.jsonl'));p.add_argument('--out-dir',type=Path,default=Path('pdb_citation_results'));a=p.parse_args()
    rows=[json.loads(l) for l in a.input.read_text(encoding='utf-8-sig').splitlines() if l.strip()]
    if len({r['pdbid'] for r in rows})!=len(rows): raise ValueError('Duplicate IDs')
    recs=[];ledger=[]
    for r in rows:
        x,l=extract(r);recs.append(x);ledger.extend(l)
    a.out_dir.mkdir(parents=True,exist_ok=True)
    (a.out_dir/'citations.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in recs),encoding='utf-8')
    fields=['pdbid','line_no','start','end','aa','pos','source','literal','inline_role','role','role_evidence','status','matching_roles','text']
    with (a.out_dir/'citation_audit.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(ledger)
    summary={'n_records':len(recs),'answer_only':sum(r['answer_only'] for r in recs),'no_mapped_cdr3':sum(not r['cdr3_cited_positions'] for r in recs),'no_mapped_peptide':sum(not r['peptide_cited_positions'] for r in recs),
             'mean_mapped_cdr3':sum(len(r['cdr3_cited_positions']) for r in recs)/len(recs),'mean_mapped_peptide':sum(len(r['peptide_cited_positions']) for r in recs)/len(recs),
             'records_with_chain_assigned_invalid':sum(bool(r['cdr3_invalid_citations'] or r['peptide_invalid_citations']) for r in recs),'records_with_unresolved':sum(bool(r['unresolved_citations']) for r in recs),
             'mention_event_status':dict(Counter(c['status'] for c in ledger)),'role_evidence':dict(Counter(c['role_evidence'] for c in ledger)),
             'input_sha256':hashlib.sha256(a.input.read_bytes()).hexdigest(),'extractor_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             'policy':'Explicit identity plus 1-based position (including explicit consistent motif spans); no index repair; adjacent chain tag/named list/range context, otherwise unique exact input match; ambiguous claims logged, not mapped; no contact data read. Counts citations, not asserted contacts.'}
    (a.out_dir/'citation_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8');print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
