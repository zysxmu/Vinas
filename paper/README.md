# Vinas: manuscript results

This directory contains aggregate results and a figure script associated with *Learning the language of viral coding sequences with Vinas*.

- `data/figure2_summary.csv` and `data/figure2_splits.csv` contain Figure 2 accuracy summaries and split-level results.
- `data/figure5_annotation.csv`, `data/figure5_ranking.csv` and `data/figure5_aav2.csv` contain aggregate Figure 5 results.
- `figures/figure2.py` draws Figure 2 from its aggregate tables. It requires Python, NumPy, Matplotlib and Pillow; run `python figures/figure2.py` from this directory. Outputs are written to `output/`.

Figure 2 standard deviations summarize three split seeds. The two original sequence-source fits that reached the iteration limit were checked separately; the model ranking was unchanged. Figure 5 contamination labels describe the source contig, while the classifier input is a single coding sequence. Full ESM in the ranking comparison uses additional features and a historical alternative training scheme. The AAV2 CMV and Rep production measurements are from two libraries in the same study.

These tables contain aggregate metrics rather than source sequences or model checkpoints. Dataset citations and evaluation details are reported in the manuscript. Reuse of source datasets remains subject to their original terms.
