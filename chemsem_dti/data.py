"""Fixed-split pairs and deduplicated, read-only molecular/protein features."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from .encoders import (smiles_to_graph, smiles_to_chemical_semantic_tokens,
                       chemical_semantic_vocab_size, sequence_hash, environment_key,
                       stable_hash_bucket)
from .runtime import sha256
from .training import seed_worker, make_loader_generator


def read_table(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def lookup_table(rows, column):
    if not rows or column not in rows[0]:
        raise ValueError("missing nonempty column: " + column)
    # Original released loader uses explicit `id`, otherwise positional indexing.
    return {int(row["id"]) if "id" in row else i: str(row[column])
            for i, row in enumerate(rows)}


def read_pairs(data_dir, split):
    folder = Path(data_dir) / split
    samples = read_table(folder / "samples.csv")
    drugs = lookup_table(read_table(folder / "smiles.csv"), "smiles")
    targets = lookup_table(read_table(folder / "sequence.csv"), "sequence")
    if not samples:
        raise ValueError("empty split: " + split)
    smiles = [drugs[int(row["smiles"])] for row in samples]
    sequences = [targets[int(row["sequence"])] for row in samples]
    labels = np.asarray([int(row["interactions"]) for row in samples], dtype=np.int64)
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("binary labels required")
    return smiles, sequences, labels


def pair_digest(smiles, sequences, labels):
    digest = hashlib.sha256()
    for d, t, y in zip(smiles, sequences, labels):
        digest.update(json.dumps([d, t, int(y)], ensure_ascii=False,
                                 separators=(",", ":")).encode("utf-8") + b"\n")
    return digest.hexdigest()


def cache_name(config):
    return "dec_esm_token_cache_%s_mt%d_td%d" % (
        config["esm_model"], config["max_protein_tokens"], config["target_dim"])


class PairDataset(Dataset):
    def __init__(self, data_dir, split, config, cache_dir=None):
        self.folder, self.split = Path(data_dir) / split, split
        self.config = dict(config)
        self.smiles, self.sequences, self.labels = read_pairs(data_dir, split)
        self.semantic_vocab = chemical_semantic_vocab_size(config["ecfp_bins"])
        drugs, proteins = sorted(set(self.smiles)), sorted(set(self.sequences))
        dl, pl = {x: i for i, x in enumerate(drugs)}, {x: i for i, x in enumerate(proteins)}
        self.drug_indices = [dl[x] for x in self.smiles]
        self.protein_indices = [pl[x] for x in self.sequences]
        self.graphs, self.semantic, self.proteins = [], [], []
        for drug in drugs:
            nodes, adj, edges, bonds, edge_mask, node_mask = smiles_to_graph(
                drug, config["max_nodes"], config["max_edges"])
            if not node_mask.any():
                raise ValueError("invalid or empty molecular graph: " + drug)
            self.graphs.append({k: torch.from_numpy(v) for k, v in dict(
                node_feats=nodes, adj=adj, edge_index=edges, edge_attr=bonds,
                edge_mask=edge_mask, node_mask=node_mask).items()})
            tokens, mask = smiles_to_chemical_semantic_tokens(
                drug, config["max_fragments"], config["ecfp_bins"])
            arm = config.get("chemical_ablation", "full")
            if arm != "full":
                from .ablations import transform_tokens
                tokens, mask = transform_tokens(tokens, mask, arm)
            self.semantic.append({"semantic_tokens": torch.from_numpy(tokens),
                                  "semantic_mask": torch.from_numpy(mask)})
        self.cache_dir = Path(cache_dir) if cache_dir else Path(data_dir) / cache_name(config)
        cache_hashes = {}
        for sequence in proteins:
            file = self.cache_dir / (sequence_hash(sequence) + ".npz")
            if not file.is_file():
                raise FileNotFoundError("ESM cache missing; run prepare_features first: " + str(file))
            with np.load(file, allow_pickle=False) as pack:
                pooled, tokens, mask = pack["pooled"], pack["tokens"], pack["mask"]
                if (pooled.shape != (config["target_dim"],) or
                    tokens.shape != (config["max_protein_tokens"], config["target_dim"]) or
                    mask.shape != (config["max_protein_tokens"],) or
                    mask.dtype != np.bool_ or not mask.any() or
                    not np.isfinite(tokens).all() or not np.isfinite(pooled).all()):
                    raise ValueError("invalid ESM cache: " + str(file))
                self.proteins.append({"target": torch.from_numpy(pooled.astype(np.float32)),
                    "target_tokens": torch.from_numpy(tokens.astype(np.float16)),
                    "target_token_mask": torch.from_numpy(mask.copy())})
            cache_hashes[file.name] = sha256(file)
        self.environments = [stable_hash_bucket(environment_key(d, t, config["env_source"]),
                                                 config["env_bins"])
                             for d, t in zip(self.smiles, self.sequences)]
        self.manifest = {"split": split, "count": len(self),
            "pair_order_sha256": pair_digest(self.smiles, self.sequences, self.labels),
            "csv_sha256": {name: sha256(self.folder / name) for name in
                           ("samples.csv", "smiles.csv", "sequence.csv")},
            "cache_sha256": cache_hashes}
        if config.get("chemical_ablation") == "count_morgan":
            from .ablations import count_morgan
            self.fingerprints = [torch.from_numpy(count_morgan(x)) for x in drugs]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        di, pi = self.drug_indices[index], self.protein_indices[index]
        result = dict(self.graphs[di], **self.semantic[di], **self.proteins[pi],
            label=torch.tensor(int(self.labels[index])), sample_index=torch.tensor(index),
            target_group=torch.tensor(pi), env=torch.tensor(self.environments[index]))
        if hasattr(self, "fingerprints"):
            result["morgan_counts"] = self.fingerprints[di]
        return result


def make_loader(dataset, config, split, device="cpu"):
    return DataLoader(dataset, batch_size=config["batch_size"] if split == "train"
                      else config["eval_batch_size"], shuffle=split == "train",
                      num_workers=config["num_workers"], pin_memory=torch.device(device).type == "cuda",
                      worker_init_fn=seed_worker, generator=make_loader_generator(
                          config["seed"], {"train": 0, "valid": 1, "test": 2, "oof": 3}[split]))
