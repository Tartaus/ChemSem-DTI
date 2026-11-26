"""Verify fixed benchmark files without re-splitting or deduplicating pairs."""
import argparse
from pathlib import Path
from .data import read_pairs, pair_digest
from .runtime import read_json, write_json, sha256, config_path

DATASETS = ("bindingdb/cold", "bindingdb/cluster", "biosnap/cold", "biosnap/cluster")


def audit_data(data_dir):
    result, pairs = {}, {}
    for split in ("train", "valid", "test"):
        d, t, y = read_pairs(data_dir, split)
        pairs[split] = (set(d), set(t))
        result[split] = dict(count=len(y), positive_count=int(y.sum()),
            pair_order_sha256=pair_digest(d, t, y),
            csv_sha256={name: sha256(Path(data_dir) / split / name) for name in
                        ("samples.csv", "smiles.csv", "sequence.csv")})
    for split in ("valid", "test"):
        if pairs["train"][0] & pairs[split][0] or pairs["train"][1] & pairs[split][1]:
            raise ValueError("training/heldout drug or complete-sequence overlap: " + split)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", required=True, help="Root containing bindingdb/ and biosnap/")
    p.add_argument("--out", required=True)
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    args = p.parse_args()
    expected = read_json(config_path("benchmark_manifest"))
    found = {name: audit_data(Path(args.data_root) / name) for name in args.datasets}
    for name in args.datasets:
        for split in ("train", "valid", "test"):
            if found[name][split] != expected[name][split]:
                raise ValueError("files differ from the manuscript benchmark: " + name + "/" + split)
    write_json(args.out, found)
    print("Selected benchmarks match the manuscript manifest.")


if __name__ == "__main__":
    main()
