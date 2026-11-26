# ChemSem-DTI

PyTorch implementation of ChemSem-DTI for drug–target interaction prediction.
The model combines structural and chemical-property multiset experts with
frozen ESM-2 protein features.

## Installation

```bash
conda env create -f environment-paper.yml
conda activate chemsem-dti-paper
```

Alternatively, install a suitable PyTorch build and run `pip install -r requirements.txt`.

## Data and features

Download the selected [ESP-DTI benchmark](https://github.com/qianwindfeng/ESP-DTI)
and prepare its protein features:

```bash
python -m chemsem_dti.download_data --out data --datasets bindingdb/cluster
python -m chemsem_dti.prepare_data --data-root data --datasets bindingdb/cluster --out data_identity.json
python -m chemsem_dti.prepare_features --data-dir data/bindingdb/cluster --device cuda:0
```

Available settings: `bindingdb/cold`, `bindingdb/cluster`, `biosnap/cold`, `biosnap/cluster`.
The first feature-preparation run downloads ESM-2 weights; `--esm-weights FILE`
accepts local weights. Existing feature caches can be reused with `--cache-dir DIR`.

## Training and evaluation

Run from this directory:

```bash
python -m chemsem_dti.reproduce --data-root data --datasets bindingdb/cluster --out runs --device cuda:0
```

This trains and evaluates the complete model with seed 0. Use `--seeds 42` or
`--seeds 42 123` to choose other runs. Component experiments are optional.
`--phase train` and `--phase test` run the phases separately; `--dry-run` lists commands.

Test results are saved under `runs/bindingdb/cluster/seed0/eval_full/`.
To summarize multiple runs:

```bash
python -m chemsem_dti.summarize --runs runs --out results
```

Checkpoint selection uses validation AUROC. Test F1 uses a threshold selected
on validation; its output field is `f1_val_selected`.

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for individual stages and optional controls,
and [NOTICE.md](NOTICE.md) for data and dependency attribution.
