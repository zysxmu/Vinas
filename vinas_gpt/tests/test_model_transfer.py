import os
import tempfile
import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed in this environment")
class ModelTransferTest(unittest.TestCase):
    def test_unannotated_species_embedding_is_pretrained_mean(self) -> None:
        from model_virus_sft import GPT, GPTConfig

        base = GPT(
            GPTConfig(
                block_size=8,
                vocab_size=69,
                n_layer=1,
                n_head=1,
                n_embd=8,
                dropout=0.0,
                bias=True,
                species_vocab_size=3,
            )
        )
        pretrained_species = torch.tensor(
            [[1.0] * 8, [3.0] * 8, [8.0] * 8], dtype=torch.float32
        )
        with torch.no_grad():
            base.species_embedding.weight.copy_(pretrained_species)

        descriptor, checkpoint_path = tempfile.mkstemp(suffix=".pt")
        os.close(descriptor)
        try:
            torch.save(
                {
                    "model": base.state_dict(),
                    "model_args": {
                        "block_size": 8,
                        "vocab_size": 69,
                        "n_layer": 1,
                        "n_head": 1,
                        "n_embd": 8,
                        "bias": True,
                        "species_vocab_size": 3,
                        "use_species_embeddings": True,
                    },
                    "iter_num": 1,
                    "best_val_loss": 1.0,
                },
                checkpoint_path,
            )
            transferred = GPT.load_pretrained_for_sft(
                checkpoint_path,
                {
                    "vocab_size": 69,
                    "species_vocab_size": 4,
                    "dropout": 0.0,
                },
            )
            self.assertEqual(transferred.config.block_size, 8)
            self.assertTrue(
                torch.equal(
                    transferred.species_embedding.weight[:3],
                    pretrained_species,
                )
            )
            self.assertTrue(
                torch.allclose(
                    transferred.species_embedding.weight[3],
                    pretrained_species.mean(dim=0),
                )
            )
        finally:
            os.remove(checkpoint_path)


if __name__ == "__main__":
    unittest.main()
