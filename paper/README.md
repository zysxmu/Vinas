# Vinas: manuscript results

This directory contains aggregate results and figure scripts associated with *Learning the language of viral coding sequences with Vinas*. The files cover the six sequence-classification benchmarks in Figure 2 and the summary comparisons in Figure 5.

## Files

- `data/figure2_summary.csv` and `data/figure2_splits.csv` contain the Figure 2 mean, sample standard deviation and split-level accuracy records.
- `data/figure5_annotation.csv` contains the primary and deduplicated sensitivity summaries for contamination and phage lifestyle. The `figure5_annotation_primary.csv` and `figure5_annotation_splits.csv` files provide the higher-precision primary results used by the Figure 5 plot.
- `data/figure5_ranking.csv` contains the host counts at ranks 1, 3 and 5. All rates use 200 hosts as the denominator.
- `data/figure5_aav2.csv` contains the mean production RMSE for the CMV and Rep libraries.
- `figures/figure2.py` renders the two-panel Figure 2 from its aggregate tables.
- `figures/figure5.py` updates Figure 5 panels b and c and selected labels and colours using `figures/figure5_template.pdf` and the corresponding annotation summaries. It does not reconstruct the other panels from raw data.

The scripts use Python, NumPy, Matplotlib, Pillow and PyMuPDF. Run `python figures/figure2.py` or `python figures/figure5.py` from this directory; outputs are written to `output/`. Figure 5 requires the Arial font.

## Reading the results

The six Figure 2 tasks use common partitions across encoders within each task. The sequence-source task uses a stratified holdout, and the other five tasks use pooled predictions from cross-validation. Reported standard deviations summarize three split seeds. For sequence-source classification, two original fits reached the iteration limit; a convergence check retained the model ranking. See Supplementary Methods and Table S1 for details.

For contamination, the input is an individual coding sequence and the label describes its source contig. The primary and deduplicated analyses use different datasets and splitting procedures. In the ranking comparison, Full ESM uses additional phage-wide protein features and coding-sequence composition under a historical alternative training scheme. The AAV2 CMV and Rep results are from two libraries in the same study and are averaged across three position-grouped splits.

These files contain aggregate metrics, not input sequences, fitted models or model checkpoints. Dataset citations and the full methods are provided in the manuscript and its supplementary information. Publication and reuse of source datasets remain subject to their original terms.
