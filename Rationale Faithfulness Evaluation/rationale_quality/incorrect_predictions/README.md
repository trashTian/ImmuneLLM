# Incorrect pTCR predictions

This addendum contains the fixed sample of 30 false-negative rationales from the 77 valid false negatives in the 133-record structural cohort. Sampling was without replacement after sorting by PDB ID (seed 42). It reuses the original Gemini-2.5-Flash judge prompt and rubric at temperature 0.1, without supplying empirical labels or contact annotations. The historical `hla_seq` field contains the TCR CDR3 sequence in this experiment.

From the parent `rationale_quality` directory, use the existing `eval_comment9.py` and environment variables `JUDGE_API_KEY` and `JUDGE_API_URL`:

```bash
python eval_comment9.py --input incorrect_predictions/judge_inputs_incorrect.jsonl --output_dir incorrect_predictions/results_incorrect
python incorrect_predictions/summarize_incorrect_judge.py --input incorrect_predictions/judge_inputs_incorrect.jsonl --results incorrect_predictions/results_incorrect/evaluation_results.jsonl
```

The author-reported summary (4.80 factuality, 4.60 biophysical soundness) is transcribed from the terminal. Add the original `results_incorrect/evaluation_results.jsonl` and `incorrect_summary.json` before public release if available. No individual judge scores have been reconstructed. The pTCR results should not be directly interpreted as a correctness effect relative to the pHLA controls.
