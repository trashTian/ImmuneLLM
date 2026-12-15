#!/usr/bin/env python3
"""Freeze a simple random sample of 30 false-negative pTCR rationales."""
import argparse
import hashlib
import json
import random
from pathlib import Path


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, default=Path('.'))
    args = p.parse_args()
    records = read_jsonl(args.input)
    assert len(records) == 133 and len({r['pdbid'] for r in records}) == 133
    assert all(r['ground_truth'] == 1 and r['prediction'] in (0, 1) and r['status'] == 'ok' for r in records)
    pool = sorted((r for r in records if r['prediction'] == 0), key=lambda r: r['pdbid'])
    assert len(pool) == 77
    selected = random.Random(42).sample(pool, 30)
    inputs, mapping = [], []
    for i, r in enumerate(selected, 1):
        sid = f'FN{i:02d}'
        inputs.append({'sample_id': sid, 'group': 'ImmuneLLM (Incorrect)', 'pair_id': None,
                       'corruption_type': None, 'hla_seq': r['tcr_seq'], 'peptide_seq': r['peptide_seq'],
                       'reasoning_content': r['reasoning_content']})
        mapping.append({'sample_id': sid, 'pdbid': r['pdbid'], 'ground_truth': r['ground_truth'], 'prediction': r['prediction']})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / 'judge_inputs_incorrect.jsonl'
    path.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in inputs), encoding='utf-8')
    manifest = {'source_sha256': hashlib.sha256(args.input.read_bytes()).hexdigest(),
                'judge_input_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'pool_size': len(pool), 'sample_size': len(inputs), 'seed': 42,
                'selection': 'Sort all valid false negatives by pdbid; random.Random(42).sample without replacement. No rationale quality or contact scores used.',
                'samples': mapping}
    (args.out_dir/'sampling_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    print(f'Frozen sample: {len(inputs)}/{len(pool)} false negatives. Empty rationales: {sum(not r["reasoning_content"].strip() for r in inputs)}')


if __name__ == '__main__':
    main()
