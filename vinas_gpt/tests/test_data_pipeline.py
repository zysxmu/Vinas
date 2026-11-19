import csv
import pickle
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]


class DataPipelineTest(unittest.TestCase):
    def run_script(self, script: str, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(REPO_ROOT / script), *args],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )

    def test_pretrain_and_three_sft_branches(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            pretrain_csv = root / "pretrain.csv"
            with pretrain_csv.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["sequence", "species"])
                for index in range(30):
                    writer.writerow(
                        ["AUGGCUUUAGAACCC" + "AUG" * (index % 3), f"species_{index % 5}"]
                    )

            pretrain_dir = root / "data" / "virus-v3"
            self.run_script(
                "scripts/prepare_pretrain_data.py",
                "--input",
                str(pretrain_csv),
                "--output-dir",
                str(pretrain_dir),
                "--val-fraction",
                "0.2",
            )
            with (pretrain_dir / "meta.pkl").open("rb") as handle:
                pretrain_meta = pickle.load(handle)
            self.assertEqual(pretrain_meta["data_stage"], "pretrain")
            self.assertEqual(pretrain_meta["vocab_size"], 69)
            self.assertEqual(pretrain_meta["species_vocab_size"], 6)
            self.run_script(
                "scripts/preflight.py",
                "pretrain",
                "--data-root",
                str(root / "data"),
                "--dataset",
                "virus-v3",
                "--block-size",
                "4",
                "--skip-gpu",
            )

            for branch_index in range(3):
                dataset_name = f"branch_{branch_index + 1}"
                sft_csv = root / f"{dataset_name}.csv"
                with sft_csv.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(["sequence"])
                    for index in range(20):
                        writer.writerow(["AUGGCUUUAGAA" + "GCU" * (index % 4)])

                self.run_script(
                    "scripts/prepare_sft_data.py",
                    "--input",
                    str(sft_csv),
                    "--dataset-name",
                    dataset_name,
                    "--output-root",
                    str(root / "data"),
                    "--pretrain-meta",
                    str(pretrain_dir / "meta.pkl"),
                    "--val-fraction",
                    "0.2",
                    "--test-fraction",
                    "0.2",
                )
                output_dir = root / "data" / dataset_name
                with (output_dir / "meta.pkl").open("rb") as handle:
                    sft_meta = pickle.load(handle)
                self.assertEqual(sft_meta["data_stage"], "sft")
                self.assertEqual(sft_meta["vocab_size"], pretrain_meta["vocab_size"])
                self.assertEqual(
                    sft_meta["species_vocab_size"],
                    pretrain_meta["species_vocab_size"] + 1,
                )
                self.assertEqual(
                    sft_meta["special_species_id"],
                    pretrain_meta["species_vocab_size"],
                )

                for split in ("train", "val"):
                    tokens = np.memmap(
                        output_dir / f"{split}.bin", dtype=np.uint16, mode="r"
                    )
                    species = np.memmap(
                        output_dir / f"species_token_{split}.bin",
                        dtype=np.uint16,
                        mode="r",
                    )
                    self.assertEqual(len(tokens), len(species))
                    self.assertTrue(
                        np.all(species == sft_meta["special_species_id"])
                    )
                    self.assertLess(int(tokens.max()), sft_meta["vocab_size"])
                    del tokens
                    del species

    def test_server_pretrain_config_is_medium_model(self) -> None:
        config = runpy.run_path(
            str(REPO_ROOT / "config" / "train_gptvirus_medium.py")
        )
        self.assertEqual(config["model_type"], "gpt2-medium")
        self.assertEqual(config["n_layer"], 24)
        self.assertEqual(config["n_head"], 16)
        self.assertEqual(config["n_embd"], 1024)
        self.assertEqual(config["block_size"], 512)

    def test_vinas_headerless_eleven_column_format(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            raw_path = root / "virus_rna_sequence_withtaxo_filerno3.txt"
            with raw_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                for index in range(12):
                    writer.writerow(
                        [
                            "AUGGCUUUAGAA" + "GCU" * (index % 3),
                            str(10_000 + index % 2),
                            "Viruses",
                            "Realm",
                            "Kingdom",
                            "Phylum",
                            "Class",
                            "Order",
                            "Family",
                            f"Species {index % 2}",
                            f"Virus {index}",
                        ]
                    )

            output_dir = root / "data" / "virus-v3"
            self.run_script(
                "scripts/prepare_pretrain_data.py",
                "--input",
                str(raw_path),
                "--no-header",
                "--sequence-column",
                "0",
                "--species-column",
                "1",
                "--output-dir",
                str(output_dir),
                "--val-fraction",
                "0.25",
                "--expected-records",
                "12",
                "--expected-species-vocab-size",
                "3",
            )
            with (output_dir / "meta.pkl").open("rb") as handle:
                meta = pickle.load(handle)
            self.assertEqual(meta["num_sequences"], 12)
            self.assertEqual(meta["species_vocab_size"], 3)
            self.assertEqual(len(meta["data_source_sha256"]), 64)
            self.assertEqual(
                sum(split["unknown_tokens"] for split in meta["splits"].values()),
                0,
            )

if __name__ == "__main__":
    unittest.main()
