# Rationale Quality Evaluation

This directory accompanies the supplementary rationale quality evaluation of ImmuneLLM (Appendix D). The original evaluation prompt, including the full five-point rubric, is provided in `judge_prompt.txt`. The script `eval_comment9.py` implements the supplementary evaluation using Gemini-2.5-Flash (temperature 0.1). It sends only the receptor sequence, peptide sequence, and generated rationale to the judge; empirical binding labels, group identifiers and corruption annotations are withheld. The prompt is rendered without changes to its wording or whitespace.

## Setup and evaluation

Use Python 3.10 or later and install `requests`:

```bash
python -m pip install requests
```

Configure a compatible Chat Completions endpoint that serves `gemini-2.5-flash` and supports JSON-object responses:

```bash
export JUDGE_API_URL='<full-chat-completions-endpoint>'
read -rsp 'Judge API key: ' JUDGE_API_KEY; echo
export JUDGE_API_KEY
```

With the supplementary inputs (`judge_inputs.jsonl`) in this directory, run:

```bash
python eval_comment9.py --input judge_inputs.jsonl --output_dir results --limit 3
python eval_comment9.py --input judge_inputs.jsonl --output_dir results
```

The second command resumes the run and skips successfully scored samples. Use one endpoint/model configuration per output directory. Do not run concurrent processes in the same directory. Outputs include individual scores and justifications, group means, and paired perturbation statistics. The API may be stochastic; reruns need not reproduce the historical scores exactly.

## Supplementary evaluation inputs

The supplementary evaluation comprises 90 rationales: 30 original ImmuneLLM rationales accompanying correct pHLA ID predictions, their 30 paired corrupted counterparts, and 30 historical teacher-generated pHLA training rationales (Qwen3-235B, `blind_correct`). The original ImmuneLLM rationales were selected in a seed-42 randomized candidate order for amenability to controlled local corruption, without using judge scores. Each corruption modifies one span (15 residue-identity and 15 biophysical-statement corruptions), retaining the input sequences and final answer. Teacher rationales are a descriptive reference, not a matched test-set comparison. The independent unguided general-LLM condition is not included.

Each input JSONL record contains `sample_id`, `group`, `pair_id`, `corruption_type`, `hla_seq`, `peptide_seq` and `reasoning_content`. For paired records the sample IDs are `<pair_id>-O` and `<pair_id>-C`; the corruption type is `residue_identity` or `biophysical_statement`. Additional metadata is retained in the released input file but is not sent to the judge.

If the optional supplementary data and archived scores are provided alongside these files, `corruption_audit.csv` records the edits and `reference_results/` contains the frozen score records and summaries. To reproduce the reported group and paired statistics without any API calls:

```bash
python eval_comment9.py --input judge_inputs.jsonl --output_dir reference_results --summary_only
```

This script reproduces the supplementary 90-rationale experiment, not the original 300-rationale run, the separate human-consensus evaluation, or the structural contact evaluation. The original 300-rationale historical individual judge scores were not recovered. The archived supplementary scores use the API-reported model identifier; this identifier alone does not independently verify the provider's underlying model implementation.
