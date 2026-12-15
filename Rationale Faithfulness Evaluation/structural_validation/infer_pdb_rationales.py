#!/usr/bin/env python3
"""Generate one full rationale per structural input using the original ImmuneLLM implementation.
Single GPU, no structure/contact data or empirical labels in generation prompts.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import random
import re
import sys
from pathlib import Path


def answer(text):
    # Require a single unambiguous terminal marker; do not silently infer a label.
    matches = list(re.finditer(r'\[\[\s*(Yes|No)\s*\]\]', text, re.I))
    if not matches or len({m.group(1).lower() for m in matches}) != 1:
        return None
    if not re.fullmatch(r'[\s*._`!]*', text[matches[-1].end():]):
        return None
    return int(matches[-1].group(1).lower() == 'yes')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=Path('pdb_contact_results/inference_all.csv'))
    p.add_argument('--base-script', type=Path, required=True)
    p.add_argument('--checkpoint-path', type=Path, required=True)
    p.add_argument('--qwen-path', type=Path, required=True)
    p.add_argument('--esm-path', type=Path, required=True)
    p.add_argument('--num-queries', type=int, default=64)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max-new-tokens', type=int, default=2048)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--limit', type=int)
    p.add_argument('--allow-missing-weights', action='store_true', help='Only after verifying intentional missing checkpoint keys.')
    a = p.parse_args()
    import numpy as np
    import pandas as pd
    import torch
    from transformers import AutoTokenizer
    from tqdm import tqdm
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; select a single GPU with CUDA_VISIBLE_DEVICES.')
    a.output_dir.mkdir(parents=True, exist_ok=True)
    out = a.output_dir / 'predictions.jsonl'
    if out.exists():
        raise FileExistsError(f'{out} exists; use a fresh output directory to avoid mixing runs.')
    with a.input.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows or not {'pdbid','peptide','tcr','label'}.issubset(rows[0]):
        raise ValueError('Expected pdbid, peptide, tcr, label')
    if len({r['pdbid'] for r in rows}) != len(rows):
        raise ValueError('Duplicate PDB record IDs')
    if any(r['label'] != '1' for r in rows):
        raise ValueError('Expected experimentally resolved positive complexes only')
    if a.limit is not None:
        rows = rows[:a.limit]
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    source = a.base_script.resolve()
    sys.path.insert(0, str(source.parent))
    spec = importlib.util.spec_from_file_location('immune_original', source)
    base = importlib.util.module_from_spec(spec); spec.loader.exec_module(base)
    base.QWEN_PATH = str(a.qwen_path)
    base.ESM_PATH = str(a.esm_path)
    base.MAX_NEW_TOKENS = a.max_new_tokens
    qt = AutoTokenizer.from_pretrained(base.QWEN_PATH, trust_remote_code=True)
    if qt.pad_token is None: qt.pad_token = qt.eos_token
    et = AutoTokenizer.from_pretrained(base.ESM_PATH)
    model = base.ESMToQwenHybridModel(a)
    state = torch.load(a.checkpoint_path, map_location='cpu')
    incompatible = model.load_state_dict(state, strict=False)
    del state
    audit = {'missing_keys': list(incompatible.missing_keys), 'unexpected_keys': list(incompatible.unexpected_keys)}
    (a.output_dir/'checkpoint_keys.json').write_text(json.dumps(audit, indent=2))
    if audit['unexpected_keys'] or (audit['missing_keys'] and not a.allow_missing_weights):
        raise RuntimeError('Checkpoint keys differ. Inspect checkpoint_keys.json before proceeding; do not ignore unverified weights.')
    model = model.to('cuda:0').eval()
    config = {k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    config.update(base_script_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), input_sha256=hashlib.sha256(a.input.read_bytes()).hexdigest(), batch_size=1, generation='original generate_text; do_sample=True, temperature=0.1 in supplied original script', torch_version=torch.__version__)
    (a.output_dir/'run_config.json').write_text(json.dumps(config,indent=2))
    counts = {'positive_prediction':0,'negative_prediction':0,'invalid_answer':0,'generation_error':0}
    # Process every row, including the noncanonical sequence, without repairing sequences or using contacts.
    with out.open('x',encoding='utf-8') as f:
        for r in tqdm(rows):
            record = {'pdbid':r['pdbid'],'tcr_seq':r['tcr'],'peptide_seq':r['peptide'],'ground_truth':1,'prediction':None,'reasoning_content':'','status':'generation_error','error':''}
            try:
                ds = base.HybridInferenceDataset(pd.DataFrame([r]), qt, et)
                b = base.collate_fn([ds[0]],qt.pad_token_id)
                b = {k:v.to('cuda:0') for k,v in b.items()}
                with torch.inference_mode(): ids = model.generate_text(b)
                text = qt.batch_decode(ids,skip_special_tokens=True)[0]
                record['reasoning_content'] = text
                record['prediction'] = answer(text)
                record['status'] = 'ok' if record['prediction'] is not None else 'invalid_answer'
            except Exception as e:
                record['error'] = f'{type(e).__name__}: {e}'
                if isinstance(e,torch.cuda.OutOfMemoryError): torch.cuda.empty_cache()
            key = ('positive_prediction' if record['prediction']==1 else 'negative_prediction') if record['status']=='ok' else record['status']
            counts[key]+=1
            f.write(json.dumps(record,ensure_ascii=False)+'\n'); f.flush()
    valid = counts['positive_prediction'] + counts['negative_prediction']
    summary = {'input_records':len(rows), **counts, 'valid_predictions':valid, 'sensitivity_among_valid':counts['positive_prediction']/valid if valid else None,'positive_prediction_fraction_all_inputs':counts['positive_prediction']/len(rows) if rows else None}
    (a.output_dir/'inference_summary.json').write_text(json.dumps(summary,indent=2))
    print('\n========== INFERENCE SUMMARY ==========\n'+json.dumps(summary,indent=2))


if __name__=='__main__': main()
