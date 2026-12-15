#!/usr/bin/env python3
"""Prepare sequence-indexed peptide–CDR3 contact references, blinded to predictions.
Python >=3.9; dependencies: biopython, numpy. No GPU or LLM API required.
"""
import argparse
import csv
import hashlib
import json
import re
import time
import urllib.request
from collections import defaultdict, Counter
from pathlib import Path
import Bio
import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.Data.PDBData import protein_letters_3to1_extended as AA

CUTOFF = 5.0
MISSING = {'.', '?', ''}
CANON = set('ACDEFGHIKLMNPQRSTVWY')

class AuditError(Exception):
    def __init__(self, stage, message):
        self.stage = stage
        super().__init__(message)


def col(d, k, n=None, default=None):
    if k not in d:
        if default is None or n is None:
            raise AuditError('cif_schema', 'Missing ' + k)
        return [default] * n
    v = d[k]
    v = v if isinstance(v, list) else [v]
    if n is not None and len(v) != n:
        raise AuditError('cif_schema', 'Inconsistent column length: ' + k)
    return v


def table(d, prefix, names, optional=None):
    optional = optional or {}
    first = col(d, prefix + names[0]); n = len(first)
    return zip(first, *(col(d, prefix+k, n, optional.get(k)) for k in names[1:]))


def download(pdb, directory, offline=False):
    directory.mkdir(parents=True, exist_ok=True)
    for name in (pdb.upper()+'.cif', pdb.lower()+'.cif'):
        path = directory/name
        if path.exists() and path.stat().st_size:
            return path
    path = directory/(pdb.upper()+'.cif')
    if offline:
        raise AuditError('download', 'Missing cached mmCIF: '+str(path))
    url = f'https://files.rcsb.org/download/{pdb.upper()}.cif'
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                data = response.read()
            if not data.lstrip().startswith(b'data_'):
                raise ValueError('Response is not mmCIF')
            tmp = path.with_suffix('.cif.tmp')
            tmp.write_bytes(data); tmp.replace(path)
            return path
        except Exception as exc:
            if attempt < 2:
                time.sleep(2**attempt)
    raise AuditError('download', f'Failed after 3 attempts: {url}')


def read_structure(path):
    try:
        d = MMCIF2Dict(str(path))
    except Exception as exc:
        raise AuditError('cif_parse', str(exc)) from exc
    # Canonical polymer sequence includes unresolved residues. Do not reconstruct
    # sequence from coordinates, which would shift indices after missing residues.
    entity = {eid: re.sub(r'\s+', '', s).upper() for eid, s in table(d, '_entity_poly.', ['entity_id','pdbx_seq_one_letter_code_can'])}
    asym = dict(table(d, '_struct_asym.', ['id','entity_id']))
    names = ['label_asym_id','auth_asym_id','label_seq_id','auth_seq_id','pdbx_PDB_ins_code',
             'label_comp_id','label_atom_id','type_symbol','label_alt_id','occupancy',
             'Cartn_x','Cartn_y','Cartn_z','pdbx_PDB_model_num']
    models = col(d, '_atom_site.pdbx_PDB_model_num', len(col(d, '_atom_site.label_asym_id')), '1')
    model = models[0]
    auth_to_asym = defaultdict(set)
    atoms = defaultdict(list)
    for a, auth, pos, authpos, ins, comp, atom, elem, alt, occ, x,y,z,m in table(d, '_atom_site.', names, {'pdbx_PDB_model_num':'1','label_alt_id':'.','pdbx_PDB_ins_code':'?','occupancy':'1'}):
        if m != model or pos in MISSING or a not in asym or asym[a] not in entity:
            continue
        auth_to_asym[auth].add(a)
        # Non-polymer entities, water and hydrogen/deuterium excluded.
        if elem.upper() in {'H','D','T'} or comp.upper() not in AA:
            continue
        try:
            occ = float(occ); xyz = tuple(float(v) for v in (x,y,z)); pos = int(pos)
        except ValueError as exc:
            raise AuditError('cif_schema', f'Invalid atom coordinate/occupancy/index in {a}') from exc
        if not np.isfinite(xyz).all() or not np.isfinite(occ):
            raise AuditError('cif_schema', 'Non-finite coordinate/occupancy')
        if occ <= 0:
            continue
        atoms[a,pos].append((comp.upper(),atom,alt,occ,xyz,authpos,'' if ins in MISSING else ins))
    return entity, asym, auth_to_asym, atoms, model


def locate(auth, query, entity, asym, auth_to_asym, role):
    # Use metadata's designated author chain only; never search other chains or contacts.
    matches = []
    for a in sorted(auth_to_asym.get(auth, ())):
        seq = entity[asym[a]]
        for m in re.finditer('(?='+re.escape(query)+')', seq):
            matches.append((a, m.start()+1, seq))
    if len(matches) != 1:
        raise AuditError('sequence_mapping', f'{role} author chain {auth}: {len(matches)} exact contiguous matches for {query}')
    return matches[0]


def select_atoms(raw, expected):
    # Choose a consistent residue-level alternate conformer by mean occupancy,
    # then lexicographic tie-break; shared blank-alt atoms are retained.
    alts = sorted({v[2] for v in raw if v[2] not in MISSING})
    chosen = min(alts, key=lambda a: (-np.mean([v[3] for v in raw if v[2]==a]), a)) if alts else None
    keep = [v for v in raw if v[2] in MISSING or v[2]==chosen]
    if not keep:
        return [], '', '', ''
    ids = {(AA[v[0]],v[5],v[6]) for v in keep}
    if len(ids)!=1:
        raise AuditError('coordinate_mapping','Ambiguous residue identity/author numbering')
    aa,authpos,ins = next(iter(ids))
    if aa != expected:
        raise AuditError('coordinate_mapping', f'Coordinate amino acid {aa} differs from input {expected}')
    by_name = {}
    for v in keep:
        if v[1] not in by_name or v[3] > by_name[v[1]][3]:
            by_name[v[1]] = v
    return [v[4] for v in by_name.values()], authpos, ins, chosen or ''


def residue_map(record, role, query, auth, loc, atoms):
    a, start, full_seq = loc
    rows=[]; coords=[]
    for i, aa in enumerate(query,1):
        label_pos = start+i-1
        xyz, authpos, ins, alt = select_atoms(atoms.get((a,label_pos),[]), aa)
        rows.append({'pdbid':record,'role':role,'seq_pos':i,'aa':aa,'auth_chain':auth,
                     'label_chain':a,'label_seq_id':label_pos,'auth_seq_id':authpos,
                     'insertion_code':ins,'altloc':alt,'n_heavy_atoms':len(xyz)})
        coords.append(xyz)
    return rows,coords


def contacts(pcoords, tcoords):
    pairs=[]
    for i, p in enumerate(pcoords,1):
        for j, t in enumerate(tcoords,1):
            delta=np.asarray(p)[:,None,:]-np.asarray(t)[None,:,:]
            dist2=float(np.min(np.sum(delta*delta,axis=2)))
            if dist2 <= CUTOFF**2:
                pairs.append((i,j,round(dist2**0.5,6)))
    return pairs


def write_csv(path, rows, fields):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)


def run(args):
    with args.input.open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    if not rows or not {'pdbid','pep_seq','cdr3_seq'}.issubset(rows[0]):
        raise ValueError('Expected pdbid, pep_seq, cdr3_seq columns')
    if len({r['pdbid'] for r in rows}) != len(rows):
        raise ValueError('Duplicate structural record IDs')
    if args.limit is not None: rows=rows[:args.limit]
    args.out_dir.mkdir(parents=True,exist_ok=True)
    statuses=[]; maps=[]; refs=[]; pairrows=[]; fastas=[]; inputs=[]
    for i,r in enumerate(rows,1):
        rid=r['pdbid']; p=r['pep_seq'].strip().upper(); t=r['cdr3_seq'].strip().upper()
        inputs.append({'pdbid':rid,'peptide':p,'tcr':t,'label':1})
        st={'pdbid':rid,'status':'failed','stage':'metadata','reason':'','model':'','cif_sha256':'','pep_missing':'','cdr3_missing':''}
        try:
            parts=rid.split('_')
            if len(parts)!=4 or not re.fullmatch(r'[0-9][A-Za-z0-9]{3}',parts[0]) or not all(parts[1:]) or parts[1]==parts[3]:
                raise AuditError('metadata','Expected PDB_peptide_HLA_TCR chain identifier')
            pdb, pa, _, ta=parts
            if not p or not t or set(p+t)-CANON:
                raise AuditError('metadata','Noncanonical/empty input sequence')
            path=download(pdb,args.cif_dir,args.offline)
            st['cif_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
            entity,asym,auth,atoms,model=read_structure(path); st['model']=model
            pl=locate(pa,p,entity,asym,auth,'peptide'); tl=locate(ta,t,entity,asym,auth,'CDR3')
            fastas.append((rid,tl[2]))
            pm,pc=residue_map(rid,'peptide',p,pa,pl,atoms)
            tm,tc=residue_map(rid,'cdr3',t,ta,tl,atoms)
            maps.extend(pm+tm)
            mp=[j for j,c in enumerate(pc,1) if not c]; mt=[j for j,c in enumerate(tc,1) if not c]
            st['pep_missing']=json.dumps(mp); st['cdr3_missing']=json.dumps(mt)
            if mp or mt:
                raise AuditError('missing_coordinates', f'Peptide missing {mp}; CDR3 missing {mt}')
            pairs=contacts(pc,tc)
            pp=sorted({a for a,b,d in pairs}); tt=sorted({b for a,b,d in pairs})
            # Zero-contact cases are preserved, not filtered for a favorable outcome.
            refs.append({'pdbid':rid,'peptide_seq':p,'cdr3_seq':t,'peptide_contact_positions':pp,
                         'cdr3_contact_positions':tt,'peptide_length':len(p),'cdr3_length':len(t),
                         'n_contact_pairs':len(pairs),'contact_cutoff_angstrom':CUTOFF})
            pairrows.extend({'pdbid':rid,'peptide_pos':a,'cdr3_pos':b,'min_distance_angstrom':d} for a,b,d in pairs)
            st.update(status='ok',stage='complete',reason='')
        except AuditError as exc:
            st.update(stage=exc.stage,reason=str(exc))
        except Exception as exc:
            st.update(stage='unexpected_error',reason=f'{type(exc).__name__}: {exc}')
        statuses.append(st)
        print(f'[{i}/{len(rows)}] {rid}: {st["status"]} {st["reason"]}',flush=True)
    out=args.out_dir
    write_csv(out/'structure_status.csv', statuses,['pdbid','status','stage','reason','model','cif_sha256','pep_missing','cdr3_missing'])
    write_csv(out/'residue_mapping.csv',maps,['pdbid','role','seq_pos','aa','auth_chain','label_chain','label_seq_id','auth_seq_id','insertion_code','altloc','n_heavy_atoms'])
    write_csv(out/'contact_pairs.csv',pairrows,['pdbid','peptide_pos','cdr3_pos','min_distance_angstrom'])
    write_csv(out/'inference_all.csv',inputs,['pdbid','peptide','tcr','label'])
    (out/'contact_references.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in refs),encoding='utf-8')
    (out/'tcr_full_chains.fasta').write_text(''.join(f'>{rid}\n{seq}\n' for rid,seq in fastas),encoding='utf-8')
    summary={'input_records':len(rows),'mapped_complete_records':len(refs),'failed_records':len(rows)-len(refs),
             'failure_stages':dict(Counter(s['stage'] for s in statuses if s['status']!='ok')),
             'zero_contact_records':sum(r['n_contact_pairs']==0 for r in refs),
             'cutoff_angstrom':CUTOFF,'biopython':Bio.__version__,'numpy':np.__version__,
             'mapping':'Unique exact contiguous match on canonical polymer sequence of metadata author chain; first coordinate model; label_seq_id maps to coordinates; no contact-based adjustments.',
             'coordinate_policy':'Recognized polymer amino acids, positive occupancy heavy atoms; residue-level alternate conformer by mean occupancy; exclude incomplete target residue coordinates from contact metrics; retain all for classification.',
             'imgt_status':'Not performed; full TCR polymer sequences exported for subsequent ANARCI validation.'}
    (out/'structure_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print('\n========== STRUCTURE SUMMARY ==========\n'+json.dumps(summary,indent=2),flush=True)
    return summary


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',type=Path,default=Path('info_noredudant.csv'))
    ap.add_argument('--cif-dir',type=Path,default=Path('pdb_cif'))
    ap.add_argument('--out-dir',type=Path,default=Path('pdb_contact_results'))
    ap.add_argument('--offline',action='store_true',help='Use existing mmCIF cache only')
    ap.add_argument('--limit',type=int,help='Smoke-test first N records; use separate output directory')
    args=ap.parse_args()
    if args.limit is not None and args.limit<1: ap.error('--limit must be positive')
    run(args)
