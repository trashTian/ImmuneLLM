# Structural citation evaluation

Run from comment3_structural/ after S1–S5.1:

```bash
python evaluate_pdb_contacts.py
```

Dependencies: numpy, scipy. Explicit input paths can be passed with --citations, --contacts, --imgt, --overlap, --predictions. See --help.

Primary metrics are macro averages over CDR3/JUNCTION input positions, with zero precision for empty predictions. Random baselines are exact conditional expectations for uniform draws without replacement. The length-matched baseline uses the number of successfully mapped citations, not all text claims. The alternative precision penalizes chain-assigned invalid citations; unresolved citations are reported separately. Bootstrap confidence intervals use 10,000 PDB-record resamples (seed 42); repeated peptide/CDR3 sequences across distinct PDBs are not modeled. Hypergeometric total-hit probabilities use independent random draws conditional on these fixed structures. Results measure residue citation localization, not whether specific claimed interactions or mechanistic explanations are correct.

The upstream extractor is unchanged from the contact-blind extraction stage. The results are conditional on this rule-based extractor, which may miss or misassign citations.
