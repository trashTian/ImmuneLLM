#!/usr/bin/env python3
"""Annotate existing sequence-to-mmCIF mappings using ANARCI IMGT numbering.
No rationale, predictions or true contacts are read. No mappings are changed.
Requires ANARCI and HMMER on PATH; Python 3.9+.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from importlib import metadata


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader(); w.writerows(rows)


def read_fasta(path):
    result = {}; name = None
    for line in path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line: continue
        if line.startswith('>'):
            name = line[1:].split()[0]
            if name in result: raise ValueError('Duplicate FASTA ID: '+name)
            result[name] = ''
        else:
            if name is None: raise ValueError('Invalid FASTA')
            result[name] += line.upper()
    return result


def annotate(seq, rows, domains, details):
    if not domains: raise ValueError('no_numbered_domain')
    if not details or len(domains) != len(details): raise ValueError('inconsistent_domain_details')
    target = sorted(rows, key=lambda r: int(r['seq_pos']))
    positions = [int(r['label_seq_id']) for r in target]
    if not positions or [int(r['seq_pos']) for r in target] != list(range(1,len(target)+1)):
        raise ValueError('invalid_input_position_mapping')
    if positions != list(range(positions[0],positions[0]+len(target))):
        raise ValueError('noncontiguous_polymer_mapping')
    if positions[0]<1 or positions[-1]>len(seq) or ''.join(r['aa'] for r in target) != seq[positions[0]-1:positions[-1]]:
        raise ValueError('existing_mapping_sequence_mismatch')
    candidates=[]
    for (numbering,start,end), detail in zip(domains, details):
        if detail.get('chain_type') != 'B': continue
        nongap=[(int(n),str(ins).strip(),aa) for (n,ins),aa in numbering if aa!='-']
        # ANARCI indices are zero-based and inclusive; check explicitly.
        if start<0 or end>=len(seq) or ''.join(x[2] for x in nongap)!=seq[start:end+1]:
            raise ValueError('anarci_domain_sequence_or_offset_mismatch')
        bypos={start+i+1:(n,ins,aa) for i,(n,ins,aa) in enumerate(nongap)}
        if all(p in bypos for p in positions): candidates.append(bypos)
    if len(candidates)!=1:
        raise ValueError('no_unique_beta_domain_covering_input')
    bypos=candidates[0]
    output=[]
    for r in target:
        n,ins,aa=bypos[int(r['label_seq_id'])]
        if aa != r['aa']: raise ValueError('numbered_residue_identity_mismatch')
        output.append(dict(r,imgt_number=n,imgt_insertion=ins,imgt_label=f'{n}{ins}',
                           imgt_region='CDR3' if 105<=n<=117 else 'anchor' if n in (104,118) else 'other'))
    # Record boundary conventions, never silently trim or extend original inputs.
    nums=[r['imgt_number'] for r in output]
    if nums[0]==104 and nums[-1]==118 and all(104<=n<=118 for n in nums): boundary='junction_104_118'
    elif all(105<=n<=117 for n in nums): boundary='within_cdr3_105_117'
    elif all(104<=n<=118 for n in nums): boundary='partial_junction'
    else: boundary='extends_outside_junction'
    return output,boundary


def run(args):
    from anarci import anarci
    import shutil
    if not shutil.which('hmmscan'): raise RuntimeError('hmmscan not found on PATH')
    src=args.structure_dir; out=args.out_dir; out.mkdir(parents=True,exist_ok=True)
    statuses=read_csv(src/'structure_status.csv')
    fasta=read_fasta(src/'tcr_full_chains.fasta')
    maps=defaultdict(list)
    for row in read_csv(src/'residue_mapping.csv'):
        if row['role']=='cdr3': maps[row['pdbid']].append(row)
    if len({r['pdbid'] for r in statuses})!=len(statuses): raise ValueError('Duplicate structure IDs')
    results=[]; output=[]
    for i,s in enumerate(statuses,1):
        rid=s['pdbid']; st={'pdbid':rid,'structure_status':s['status'],'imgt_status':'not_attempted','reason':'','boundary':''}
        if s['status']!='ok': st['reason']='structure_exclusion: '+s['reason']
        else:
            try:
                seq=fasta[rid]
                numbered,details,_=anarci([(rid,seq)],scheme='imgt',output=False,ncpu=1)
                ann,boundary=annotate(seq,maps[rid],numbered[0],details[0])
                output.extend(ann); st.update(imgt_status='ok',boundary=boundary)
            except Exception as exc:
                st.update(imgt_status='failed',reason=f'{type(exc).__name__}: {exc}')
        results.append(st)
        print(f'[{i}/{len(statuses)}] {rid}: {st["imgt_status"]} {st["boundary"]} {st["reason"]}',flush=True)
    fields=['pdbid','role','seq_pos','aa','auth_chain','label_chain','label_seq_id','auth_seq_id','insertion_code','altloc','n_heavy_atoms','imgt_number','imgt_insertion','imgt_label','imgt_region']
    write_csv(out/'imgt_residue_mapping.csv',output,fields)
    write_csv(out/'imgt_status.csv',results,['pdbid','structure_status','imgt_status','reason','boundary'])
    n=sum(r['structure_status']=='ok' for r in results); good=sum(r['imgt_status']=='ok' for r in results)
    try: version=metadata.version('anarci')
    except metadata.PackageNotFoundError: version='unknown (record environment separately)'
    summary={'input_records':len(results),'structure_eligible':n,'imgt_mapped':good,'imgt_failed':n-good,
             'imgt_not_attempted':len(results)-n,'imgt_failure_rate':(n-good)/n if n else None,
             'boundary_counts':dict(Counter(r['boundary'] for r in results if r['imgt_status']=='ok')),
             'failure_reasons':dict(Counter(r['reason'] for r in results if r['imgt_status']=='failed')),
             'anarci_version':version,'scheme':'imgt','policy':'Number full polymer sequence, require a unique TCR beta domain covering all original input residues, verify identity and coordinate offsets. Preserve input boundaries. No contact-based adjustment.'}
    (out/'imgt_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print('\n========== IMGT SUMMARY ==========\n'+json.dumps(summary,indent=2))
    if n and not good: raise SystemExit('No numbered structures: inspect ANARCI installation and failures.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--structure-dir',type=Path,default=Path('pdb_contact_results'))
    p.add_argument('--out-dir',type=Path,default=Path('pdb_imgt_results'))
    run(p.parse_args())
