"""Fetch the 36 original fixed-split CSV files and verify their SHA-256 hashes."""
import argparse
import hashlib
import urllib.request
import time
from pathlib import Path
from .runtime import config_path, read_json, sha256
from .prepare_data import DATASETS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    p.add_argument("--ref", default="main", help="Upstream Git revision; file hashes are always checked")
    a = p.parse_args()
    expected = read_json(config_path("benchmark_manifest"))
    for dataset, splits in expected.items():
        if dataset not in a.datasets:
            continue
        for split, info in splits.items():
            for name, digest in info["csv_sha256"].items():
                relative = dataset + "/" + split + "/" + name
                path = Path(a.out) / relative
                if path.is_file():
                    if sha256(path) != digest:
                        raise ValueError("existing file differs; preserved: " + str(path))
                    continue
                url = "https://raw.githubusercontent.com/qianwindfeng/ESP-DTI/" + a.ref + "/" + relative
                for attempt in range(5):
                    try:
                        with urllib.request.urlopen(url, timeout=45) as response:
                            data = response.read()
                        if hashlib.sha256(data).hexdigest() != digest:
                            raise ValueError("upstream file differs from the manuscript; not saved: " + relative)
                        break
                    except ValueError:
                        raise
                    except Exception:
                        if attempt == 4:
                            raise
                        time.sleep(attempt + 1)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                print(relative, flush=True)


if __name__ == "__main__":
    main()
