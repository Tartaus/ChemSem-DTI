"""Precompute frozen ESM-2 global/residue features with resumable caching."""
import argparse
import inspect
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm
from .data import read_pairs, cache_name
from .encoders import (ESM_LAYERS, sequence_hash, fit_feature_dim, compress_residue_tokens)
from .runtime import config_path, read_json, write_json, seed_all, runtime_details


def load_esm_weights(file=None, url=None):
    loader = torch.load if file is not None else torch.hub.load_state_dict_from_url
    kwargs = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(loader).parameters:
        kwargs["weights_only"] = False
    return loader(file if file is not None else url, **kwargs)


def prepare(data_dir, config, device="cuda:0", cache_dir=None, weights=None):
    import esm
    folder = Path(cache_dir) if cache_dir else Path(data_dir) / cache_name(config)
    folder.mkdir(parents=True, exist_ok=True)
    sequences = sorted(set(x for split in ("train", "valid", "test")
                           for x in read_pairs(data_dir, split)[1]))
    missing = [s for s in sequences if not (folder / (sequence_hash(s) + ".npz")).is_file()]
    if not missing:
        print("ESM cache already complete")
        return
    seed_all(0)
    model_name = config["esm_model"]
    if weights:
        file = Path(weights)
        if file.stem != model_name:
            raise ValueError("ESM weight filename/model configuration differ")
        # Official ESM checkpoints contain their model configuration as Python
        # objects. Use the upstream trusted-checkpoint format explicitly so
        # PyTorch's changed weights_only default does not break fair-esm 2.0.
        model_data = load_esm_weights(file=file)
        regression = file.with_name(file.stem + "-contact-regression.pt")
        regression_data = load_esm_weights(file=regression) if regression.is_file() else None
    else:
        model_data = load_esm_weights(url="https://dl.fbaipublicfiles.com/fair-esm/models/" + model_name + ".pt")
        regression_data = load_esm_weights(url="https://dl.fbaipublicfiles.com/fair-esm/regression/" + model_name + "-contact-regression.pt")
    model, alphabet = esm.pretrained.load_model_and_alphabet_core(model_name, model_data, regression_data)
    model.eval().requires_grad_(False).to(device)
    converter = alphabet.get_batch_converter()  # No sequence truncation, matching the original cache.
    layer = ESM_LAYERS[config["esm_model"]]
    batch_size = config["esm_batch_size"]
    with torch.no_grad():
        for start in tqdm(range(0, len(missing), batch_size), desc="ESM-2 cache"):
            seqs = missing[start:start + batch_size]
            _, _, tokens = converter([(str(i), seq) for i, seq in enumerate(seqs)])
            # Fail on an encoding error; never replace ESM features with fallback descriptors.
            representations = model(tokens.to(device), repr_layers=[layer],
                                     return_contacts=False)["representations"][layer].cpu()
            for i, sequence in enumerate(seqs):
                length = min(len(sequence), representations.shape[1] - 2)
                residues = representations[i, 1:length + 1].numpy().astype(np.float32)
                if not len(residues) or not np.isfinite(residues).all():
                    raise ValueError("empty/nonfinite ESM residue features")
                pooled = fit_feature_dim(residues.mean(0), config["target_dim"])
                segments, mask = compress_residue_tokens(residues, config["max_protein_tokens"],
                                                          config["target_dim"])
                file = folder / (sequence_hash(sequence) + ".npz")
                temp = file.with_suffix(".tmp")
                with temp.open("wb") as stream:
                    np.savez_compressed(stream, pooled=pooled.astype(np.float32),
                                        tokens=segments.astype(np.float16), mask=mask)
                temp.replace(file)
    write_json(folder / "feature_preparation.json", dict(model=config["esm_model"],
        sequences=len(sequences), generated=len(missing), fallback_features=False,
        truncation=False, runtime=runtime_details(device)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--cache-dir")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--config", default=str(config_path("expert")))
    p.add_argument("--esm-weights", help="Optional local ESM .pt weights for offline use")
    args = p.parse_args()
    prepare(args.data_dir, read_json(args.config), args.device, args.cache_dir, args.esm_weights)


if __name__ == "__main__":
    main()
