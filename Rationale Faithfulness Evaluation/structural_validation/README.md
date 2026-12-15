# Structural validation of ImmuneLLM

This directory supports the 3D structural validation and Supplementary Structural Validation in the revised manuscript. The archived data and outputs allow the structural statistics and distribution figure to be reproduced without downloading model weights or running GPU inference.

## 1. Reproduce the reported structural results (CPU)

Run from this directory using Python 3.10 or later:

```bash
python -m pip install numpy scipy pandas matplotlib
python extract_pdb_citations.py --out-dir reproduced/citations
python evaluate_pdb_contacts.py --citations reproduced/citations/citations.jsonl --out-dir reproduced/evaluation
python plot_structural_distributions.py --input reproduced/evaluation/per_complex_methods.csv --output reproduced/structural_distributions
```

The archived predictions, contact reference sets, IMGT mapping, overlap details and citation sets are provided in their respective subdirectories. The eight archived CSV tables are in `pdb_structural_evaluation/`. The figure uses the `ImmuneLLM (invalid citations penalized)` rows, displayed as ImmuneLLM. The two ImmuneLLM rows in the CSVs are retained to document the difference between valid-only and error-penalized precision; the latter is used in the manuscript.

Expected full-cohort results (macro means): 79.46% recall and 54.66% precision for ImmuneLLM, on 132 structurally eligible complexes. The classification cohort contains all 133 records (56 positive and 77 negative predictions; all ground-truth labels are positive).

## 2. Input provenance and evaluation protocol

The initial 133 records come from Dataset 11 of [DeepAntigen](https://github.com/JiangBioLab/deepAntigen) (Que et al., cited in the manuscript). Structures are obtained from [RCSB PDB](https://www.rcsb.org/). One record, `3d39_C_A_E`, contains a noncanonical peptide residue and is excluded from contact evaluation, not ImmuneLLM classification. The 132 remaining records were mapped to the supplied sequence boundaries, corresponding to IMGT junctions (104–118), with ANARCI numbering. The contact threshold is 5 Å between heavy atoms. Citations use explicit residue identities and one-based input positions, extracted without contact annotations; ambiguous chain assignments are not mapped and distinct chain-assigned invalid citations are counted as false positives. Empty citation sets receive zero scores. The extractor is rule-based, not a complete semantic parser.

Random-5 and length-matched random scores are analytical expectations under uniform sampling without replacement, with length matching based on valid mapped citations. All CDR3 and Central five refer to the original input junction region. The central-five window starts at `floor((L-5)/2)` in zero-based indexing. The one-sided hypergeometric test conditions on the valid citation counts and fixed structures; aggregate probabilities assume independent random draws per record. Macro means and 95% percentile bootstrap intervals use 10,000 PDB-record resamples (seed 42), without adjustment for shared peptide/CDR3 across different PDBs. These results measure contact localization, not the validity of specific mechanistic claims.

The exact-overlap audit uses the pTCR and pHLA development corpora, including both labels. Pair-disjoint excludes identical peptide–CDR3 pairs, pTCR-disjoint excludes either sequence overlapping the pTCR corpus, and joint-disjoint additionally excludes peptides overlapping pHLA. These checks do not establish absence from all pretraining data or the DeepAntigen training set.

## 3. Re-run preprocessing and inference (optional)

Use a separate working copy to avoid overwriting the archived evaluation outputs. Supply the original UnifyImmun development CSVs (`peptide`, `label`, and `tcr` for pTCR). The portable overlap-audit script reconstructs the historical matching procedure; its original server script is not archived here. The archived overlap table is the actual evaluation input.

```bash
python audit_pdb_overlap.py --tcr /path/to/data_TCR/dataset.csv --hla /path/to/data_HLA/dataset.csv --out-dir reproduced/overlap
python -m pip install biopython
python prepare_pdb_contacts.py --input info_noredudant.csv --cif-dir pdb_cif --out-dir reproduced/contacts
# In an environment with ANARCI and HMMER installed:
python validate_imgt_mapping.py --structure-dir reproduced/contacts --out-dir reproduced/imgt
```

The original structure run used Biopython 1.88, NumPy 1.24.1, ANARCI 1.3 and HMMER 3.4. Current PDB files and software versions may differ; the archived contact and numbering tables are authoritative for reproducing the reported statistics. Full original mmCIF files, preprocessing logs and FASTA files are not bundled.

For GPU inference, use the main ImmuneLLM repository environment and its `modules.py` (make its parent directory available via `PYTHONPATH`). Supply the original checkpoint and local backbone directories; no weights are redistributed here. `infer_sfted_cot_qwen.py` is the historical base implementation with local path configuration removed. The PDB wrapper overrides model paths, retains the original abbreviated rule representation and uses full generation (seed 42, sampling, temperature 0.1, batch size 1, max new tokens 2048, 64 queries). The original and released base-script hashes are recorded in `inference_results/run_config.json`. GPU reruns are not guaranteed to reproduce sampled text byte-for-byte.

```bash
export PYTHONPATH="/path/to/ImmuneLLM:${PYTHONPATH:-}"
CUDA_VISIBLE_DEVICES=0 python infer_pdb_rationales.py --base-script infer_sfted_cot_qwen.py --input pdb_contact_results/inference_all.csv --qwen-path /path/to/Qwen --esm-path /path/to/ESM --checkpoint-path /path/to/pytorch_model.bin --output-dir reproduced/inference
```

## 4. DeepAntigen classification reference

Use the existing DeepAntigen sequence-level implementation and the checkpoint used in the manuscript experiment. The original experiment used batch size 16 and argmax over model outputs. No graph padding was required. Unsupported sequences are recorded, not replaced. The dataset is positive-only, so sensitivity (TP/N) is reported; ROC-AUC and specificity are not applicable.

```bash
python test_pdb_deepantigen.py --validate-only
CUDA_VISIBLE_DEVICES=0 python test_pdb_deepantigen.py --repo /path/to/deepAntigen --checkpoint /path/to/best_tcr_model.pt --out-dir reproduced/deepantigen
```

The author-reported terminal summary is in `reported_summaries/deepantigen_summary_from_terminal.json`: on the 132 common valid inputs, DeepAntigen detected 26 positives and ImmuneLLM detected 55. This summary is explicitly transcribed from the terminal, not a substitute for the original predictions. The original DeepAntigen per-record outputs, checkpoint hash and training provenance need to be supplied separately. The comparison is a classification reference, not a verified common independent test.

## 5. Release checks and file provenance

All five historical structural-evaluation input hashes match the archived evaluation configuration. The inference CSV is reconstructed from the source metadata and matches the historical input hash exactly. The extracted citation JSONL was reproduced byte-for-byte, and all eight evaluation CSVs were reproduced numerically. Plot generation and Python syntax checks passed. The original GPU models, external development corpora, PDB downloads and API calls were not rerun during packaging. Local path configuration was sanitized in the two inference scripts; no evaluation logic was intentionally modified.

The data and code are accompanied by their original sources; confirm applicable redistribution permissions before publishing. See the upstream repositories for their licenses and cite the original studies as appropriate.
