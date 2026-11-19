# Tests

Run the regression tests from the `vinas_gpt` directory:

```bash
python -m unittest discover -s tests -v
```

`test_data_pipeline.py` checks the pre-training and fine-tuning data
preparation paths. `test_model_transfer.py` checks that supervised fine-tuning
preserves the pre-trained model parameters and initializes unseen species from
the pre-trained embedding mean.
