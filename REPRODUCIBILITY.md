# Configuration and additional commands

`configs/expert.json` defines the two independently trained experts.
`configs/readout.json` defines the centered paired readout. The default `full`
recipe reproduces the complete predictor; `--experiments base` trains only the
experts and evaluates their fixed equal-weight logit fusion.

## Individual stages

```bash
python -m chemsem_dti.train_single_view --data-dir data/bindingdb/cluster --view structure --seed 0 --out demo/structure
python -m chemsem_dti.train_single_view --data-dir data/bindingdb/cluster --view semantic --seed 0 --out demo/semantic
python -m chemsem_dti.oof --data-dir data/bindingdb/cluster --seed 0 --out demo/oof
python -m chemsem_dti.train --data-dir data/bindingdb/cluster --structure demo/structure/model_best.pt --semantic demo/semantic/model_best.pt --oof demo/oof/oof_scores.npz --out demo/full
python -m chemsem_dti.evaluate --data-dir data/bindingdb/cluster --structure demo/structure/model_best.pt --semantic demo/semantic/model_best.pt --readout demo/full/interaction_best.pt --out demo/eval_full
```

Omit `--readout` to evaluate equal-weight fusion. For a single expert, use
`evaluate --expert FILE --view structure` or `--view semantic`.
Python inference is available through `chemsem_dti.inference.load_model`.
Each command provides its options with `--help`.

## Training protocol

- AdamW, learning rate and weight decay `3e-4`, batch size 128, label smoothing 0.04.
- At most 200 epochs, cosine schedule, validation-AUROC patience 50, minimum improvement `1e-4`.
- FP32 with TF32 disabled. The recorded training stack uses Python 3.9 / PyTorch 1.12.1;
  `requirements-tested.txt` records the newer stack used for local release checks.
- The full predictor fits its readout with three-fold protein-grouped OOF scores.
  Original assignments for the paper runs are in `configs/oof_folds/`.
- Four drug and four protein references are selected from training entities with reference seed 17.
- The preserved readout implementations are selected by dataset identity:
  decomposed centered forward for BindingDB cluster and anchored forward for the other settings.

Benchmark files are checked against `configs/benchmark_manifest.json`. Model
training does not read `reference_results/`; those CSV values are comparison records.
Interrupted fits are preserved. Move an unfinished fit aside before restarting;
completed steps can be resumed with the same command and configuration.

## Optional controls

```bash
python -m chemsem_dti.reproduce --data-root data --datasets bindingdb/cluster --out controls --experiments full base joint multiset count_morgan no_expert
```

Choose only the experiments needed. `multiset` retrains the no-repeats, no-FG and
no-target semantic variants; `count_morgan` uses count ECFP4; `joint` uses shared
fusion supervision; `no_expert` trains the readout with a zero expert base.
Repeats are selected through `--seeds`, without a required count.

## Tests

```bash
python -B -m unittest discover -s tests -v
```

The tests use synthetic pairs and cached features, covering training, loading,
OOF isolation, component controls and validation-threshold evaluation.
