#!/usr/bin/env python3
"""Summarize raw scores from the existing Comment 9 evaluator, independent of its group summary."""
import argparse
import json
from pathlib import Path
from statistics import mean


def read_jsonl(p):
    return [json.loads(line) for line in p.read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=Path('judge_inputs_incorrect.jsonl'))
    p.add_argument('--results', type=Path, required=True)
    a = p.parse_args()
    inputs = read_jsonl(a.input)
    expected = {r['sample_id'] for r in inputs}
    assert len(inputs) == len(expected) == 30
    results = {}
    metrics = ['Factuality_Score', 'Biophysical_Soundness_Score']
    for r in read_jsonl(a.results):
        sid = r['sample_id']
        if sid not in expected:
            raise ValueError(f'Unexpected sample ID: {sid}; use a separate output directory.')
        if sid in results:
            raise ValueError(f'Duplicate sample ID: {sid}')
        if any(type(r.get(k)) not in (int, float) or r[k] not in (1, 2, 3, 4, 5) for k in metrics):
            raise ValueError(f'Invalid scores for {sid}')
        results[sid] = r
    summary = {'group': 'ImmuneLLM (Incorrect; pTCR)', 'n_selected': len(expected), 'n_scored': len(results),
               'n_pending': len(expected - results.keys()), 'pending_ids': sorted(expected - results.keys()),
               'returned_models': sorted({str(r.get('returned_model', 'unreported')) for r in results.values()})}
    for k in metrics:
        summary[k+'_mean'] = round(mean(r[k] for r in results.values()), 6) if results else None
    output = a.results.parent / 'incorrect_summary.json'
    output.write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
