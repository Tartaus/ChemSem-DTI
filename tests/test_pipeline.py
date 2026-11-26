"""CPU integration tests with synthetic pairs and synthetic cached features."""
import csv
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from chemsem_dti.data import PairDataset, make_loader, cache_name
from chemsem_dti.encoders import sequence_hash
from chemsem_dti.runtime import read_json, config_path, seed_all, write_json
from chemsem_dti.train_single_view import train_expert, predict, make_expert
from chemsem_dti.inference import load_expert, load_model, equal_logits
from chemsem_dti.metrics import compute_metrics, select_validation_threshold
from chemsem_dti.oof import generate, load_oof, validate_folds
from chemsem_dti.train import train_readout
from chemsem_dti.evaluate import evaluate
from chemsem_dti.ablations import transform_tokens


def fixture(root):
    config = read_json(config_path("expert"))
    config.update(graph_dim=16, set_dim=16, target_hidden=16, hidden_dim=32,
        max_nodes=16, max_edges=32, max_fragments=32, max_protein_tokens=8,
        target_dim=16, epochs=2, batch_size=8, eval_batch_size=8, seed=0,
        chemical_ablation="full")
    smiles = dict(train=["CCO", "CCN", "CCCl", "c1ccccc1", "CC(=O)O", "CCC"],
                  valid=["CNC", "CCOC"], test=["CCF", "CCCC"])
    seqs = dict(train=["M" + "A" * (8 + i) + "G" for i in range(6)],
                valid=["MCCCGGG", "MDDDEEE"], test=["MFFFGGG", "MHHHIII"])
    rng = np.random.RandomState(5)
    cache = root / cache_name(config)
    cache.mkdir(parents=True)
    for split in ("train", "valid", "test"):
        folder = root / split
        folder.mkdir()
        for name, key, values in (("smiles.csv", "smiles", smiles[split]),
                                  ("sequence.csv", "sequence", seqs[split])):
            with (folder / name).open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["id", key])
                writer.writerows(enumerate(values))
        with (folder / "samples.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["smiles", "sequence", "interactions"])
            writer.writerows((d, t, d % 2) for t in range(len(seqs[split]))
                             for d in range(len(smiles[split])))
        for sequence in seqs[split]:
            values = rng.randn(8, 16).astype(np.float16)
            np.savez_compressed(cache / (sequence_hash(sequence) + ".npz"),
                pooled=values.astype(np.float32).mean(0), tokens=values, mask=np.ones(8, bool))
    return config


class PipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_validation_threshold(self):
        logits = torch.tensor([[0., np.log(p / (1 - p))] for p in (.1, .2, .3, .4)])
        threshold = select_validation_threshold([0, 0, 1, 1], logits, split="valid")
        metric = compute_metrics([0, 0, 1, 1], logits, validation_threshold=threshold)
        self.assertEqual(metric["f1_val_selected"], 1.)
        self.assertEqual(metric["f1_at_0_5"], 0.)
        with self.assertRaises(ValueError):
            select_validation_threshold([0, 0, 1, 1], logits, split="test")

    def test_multiset_intervention(self):
        tokens = np.asarray([13, 13, 13, 50, 50, 90, 0])
        mask = tokens > 0
        result, active = transform_tokens(tokens, mask, "presence_only")
        self.assertEqual(result[active].tolist(), [13, 50, 90])
        result, active = transform_tokens(tokens, mask, "no_functional_groups")
        self.assertEqual(result[active].tolist(), [50, 50, 90])

    def test_fold_leakage(self):
        with self.assertRaises(ValueError):
            validate_folds(np.asarray([0, 1, 2, 0]), ["same", "same", "p2", "p3"])

    def test_full_pipeline(self):
        with tempfile.TemporaryDirectory(prefix="chemsem_test_") as temp:
            root = Path(temp)
            data = root / "data"
            config = fixture(data)
            # Feature extraction and training do not require test labels.
            test = data / "test"
            hidden = data / "heldout_test"
            test.rename(hidden)
            for view in ("structure", "semantic"):
                train_expert(data, root / view, view, 0, "cpu", config)
            generate(data, root / "oof", 0, config, "cpu")
            train = PairDataset(data, "train", config)
            _, folds, _ = load_oof(root / "oof/oof_scores.npz", train, 0, config)
            validate_folds(folds, train.sequences)
            settings = read_json(config_path("readout"))
            settings.update(epochs=2, hidden_dim=8, fusion_rank=4, batch_size=8)
            structure, semantic = root / "structure/model_best.pt", root / "semantic/model_best.pt"
            train_readout(data, root / "readout", structure, semantic,
                          root / "oof/oof_scores.npz", settings, device="cpu")
            readout = root / "readout/interaction_best.pt"
            model, _ = load_model(structure, semantic, readout, "cpu")
            batch = next(iter(make_loader(train, config, "valid")))
            with torch.no_grad():
                output, details = model(batch)
            self.assertEqual(tuple(output.shape), (8, 2))
            self.assertTrue(torch.isfinite(output).all())
            base, _ = load_model(structure, semantic, device="cpu")
            with torch.no_grad():
                predicted, parts = base(batch)
                expected, _ = equal_logits(parts["structure_logits"], parts["semantic_logits"])
            self.assertTrue(torch.equal(predicted, expected))
            hidden.rename(test)
            for name, extra in (("base", {}), ("full", dict(readout=readout))):
                result = evaluate(data, root / ("eval_" + name), structure, semantic, device="cpu", **extra)
                self.assertEqual(result["test"]["prediction"]["validation_threshold"],
                                 result["thresholds"]["prediction"])
            train_readout(data, root / "standalone", config=dict(settings, epochs=1),
                device="cpu", without_expert_base=True, expert_config=config, seed=0)
            result = evaluate(data, root / "eval_standalone",
                readout=root / "standalone/interaction_best.pt", device="cpu")
            self.assertEqual(set(result["test"]), {"prediction"})
            # Removing a recorded checkpoint or changing OOF labels invalidates the receipt.
            receipt_file = root / "oof/oof_receipt.json"
            receipt = read_json(receipt_file)
            receipt["folds"][0]["fit_indices"] = receipt["folds"][0]["heldout_indices"]
            write_json(receipt_file, receipt)
            with self.assertRaises(ValueError):
                load_oof(root / "oof/oof_scores.npz", train, 0, config)

    def test_all_chemical_models_and_joint(self):
        from chemsem_dti.train_joint import train_joint, load_joint
        with tempfile.TemporaryDirectory(prefix="chemsem_controls_") as temp:
            root = Path(temp)
            config = fixture(root / "data")
            for arm in ("presence_only", "no_functional_groups", "no_target_condition", "count_morgan"):
                cfg = dict(config, chemical_ablation=arm, epochs=1)
                train_expert(root / "data", root / arm, "semantic", 0, "cpu", cfg)
                model, _ = load_expert(root / arm / "model_best.pt", "semantic")
                data = PairDataset(root / "data", "valid", cfg)
                _, scores = predict(model, make_loader(data, cfg, "valid"), "cpu")
                self.assertTrue(torch.isfinite(scores).all())
            cfg = dict(config, epochs=1)
            train_joint(root / "data", root / "joint", 0, cfg, "cpu")
            model, _ = load_joint(root / "joint/model_best.pt")
            data = PairDataset(root / "data", "valid", cfg)
            _, scores = predict(model, make_loader(data, cfg, "valid"), "cpu")
            self.assertTrue(torch.isfinite(scores).all())


if __name__ == "__main__":
    unittest.main()
