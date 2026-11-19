# Vinas: manuscript results

This directory contains aggregate results and a figure script associated with *Learning the language of viral coding sequences with Vinas*.

- `data/figure2_summary.csv` and `data/figure2_splits.csv` contain Figure 2 accuracy summaries and split-level results.
- `data/figure5_annotation.csv`, `data/figure5_ranking.csv` and `data/figure5_aav2.csv` contain selected aggregate Figure 5 results.
- `figure2.py` draws Figure 2 from its aggregate tables. It requires Python, NumPy, Matplotlib and Pillow; run `python figure2.py` from this directory. Outputs are written to `output/`.
- `analysis/vinas_gpt_annotation/` contains the frozen-feature annotation analysis used for the supplementary Vinas-GPT results.

Figure 2 standard deviations summarize three split seeds. The two original sequence-source fits that reached the iteration limit were checked separately; the model ranking was unchanged. Figure 5 contamination labels describe the source contig, while the classifier input is a single coding sequence. Full ESM in the ranking comparison uses additional features and a historical alternative training scheme. The AAV2 CMV and Rep production measurements are from two libraries in the same study.

These tables contain aggregate metrics rather than source sequences, per-sample predictions or model checkpoints. They do not constitute complete source data or analysis code for every panel. The versions and accession lists for the Figure 2 datasets remain to be documented. Reuse of source datasets remains subject to their original terms.

## Data sources

The Figure 5 phage annotation tasks use PhageBench data; the phage-host ranking task uses PhageHostLearn data; and the AAV2 results use data from Ogden and colleagues. Evaluation details are reported in the manuscript and supplementary information.

- Hou et al. PhageBench. *Findings of ACL* (2026). https://doi.org/10.18653/v1/2026.findings-acl.1432
- Boeckaerts et al. Prediction of Klebsiella phage-host specificity at the strain level. *Nature Communications* 15, 4355 (2024). https://doi.org/10.1038/s41467-024-48675-6
- Ogden et al. Comprehensive AAV capsid fitness landscape reveals a viral gene and enables machine-guided design. *Science* 366, 1139–1143 (2019). https://doi.org/10.1126/science.aaw2900
