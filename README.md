# GraphCB

This repository contains the implementation of GraphCB, a context-aware causal backtracking framework for fair graph learning that generates counterfactual ego-graphs using conditional invertible flows. This is a preview release. The final release may differ.


## Repository structure

```text
graphCB/
|-- configs/          # Main-experiment configurations
|-- dataset/          # Processed Bail, Credit, and Pokec-n files
|-- scripts/          # Convenience launch scripts
|-- train.py          # End-to-end training entry point
|-- datasets.py       # Data loading, graph construction, and splits
|-- ego.py            # Ego-graph construction and editable masks
|-- models.py         # Conditional RealNVP and ego-graph classifier
|-- metrics.py        # Utility and fairness evaluation metrics
|-- state.py          # Local-state encoding and decoding utilities
`-- environment.yml   # Conda environment specification
```

## Environment

The provided environment was prepared for Python 3.8, PyTorch 1.10, CUDA 11.3, and DGL 1.0.1.

```bash
conda env create -f environment.yml
conda activate graphcb
```

For a GPU installation with a different CUDA version, install compatible PyTorch and DGL builds before running the experiments.

## Reproducing the main experiments

Run the following commands from the repository root:

```bash
python train.py --config configs/bail.yaml --stage all
python train.py --config configs/credit.yaml --stage all
python train.py --config configs/pokec_n.yaml --stage all
```

Each configuration runs five seeds (`0` through `4`) and reports the mean and standard deviation of the test metrics. The shell scripts in `scripts/` provide the same commands for Linux or macOS:

```bash
bash scripts/run_bail.sh
bash scripts/run_credit.sh
bash scripts/run_pokec_n.sh
```


## Evaluation metrics

The implementation reports the following test metrics:

| Metric | Interpretation | Preferred direction |
|:--|:--|:--:|
| AUC | Predictive utility | Higher |
| ΔSP | Statistical parity difference | Lower |
| ΔEO | Equal opportunity difference | Lower |
| PFR | Prediction flip rate under sensitive intervention | Lower |
| PD | Mean absolute factual/counterfactual prediction difference | Lower |


## Outputs

By default, outputs are stored under `results/<dataset>/`:

```text
results/<dataset>/
|-- run_logs/<timestamp>.log    # Console output for one experiment run
`-- summary.log                 # Five-seed summary lines
```

The default five-seed protocol reuses counterfactual objects in memory. To persist the ego, flow, and counterfactual banks to disk, add `persist_cf_cache_to_disk: true` to a configuration. The `results/` directory is listed in `.gitignore`, so logs, checkpoints, and generated artifacts are not included in version control.

