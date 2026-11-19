# Vinas-GPT annotation analysis

These scripts reproduce the frozen-feature annotation analysis reported for Vinas-GPT in the supplementary results.

- `encode_annotation.py` extracts sequence representations from the frozen base checkpoint.
- `evaluate_annotation.py` fits and evaluates the downstream classifiers across the predefined split seeds.
- `recheck_saved_statistics.py` independently recomputes the saved summary statistics.
- `package_results.py` assembles the result tables and run manifests.

The base checkpoint is identified by SHA-256 in the repository-level `MODEL_WEIGHTS.md`. Dataset paths and output directories are supplied at run time and are not embedded in the code.
