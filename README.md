# Log Parser Evaluation

This project evaluates 14 statistical log parsers and LogPPT using the Loghub-2.0 benchmark datasets. It includes experiment runners, analysis scripts, and a snapshot of the completed experimental results.

## Requirements

- Python 3
- Git
- Loghub-2.0 benchmark repository and datasets

The statistical parsers and LogPPT use separate Python environments because their dependencies are incompatible. **Do not install both dependency lists into the same environment.**

## Setup

Clone both repositories into the same parent directory:

```bash
git clone https://github.com/Daniel-Kreifels/CS6030-final-project.git
git clone https://github.com/logpai/loghub-2.0.git
```

Check out the benchmark revision used for this project:

```bash
cd loghub-2.0
git checkout ac4aad2ea86f561e5a0acbc6587fa28b487259f9
cd ../CS6030-final-project
```

Set `LOGHUB_RPR` to the benchmark checkout. If both repositories are in the same parent directory, run:

```bash
export LOGHUB_RPR="$(realpath ../loghub-2.0)"
```

The runners use `~/projects/loghub-2.0` as the default benchmark location if `LOGHUB_RPR` is not set.

### Statistical Parser Environment

Create and activate the main environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

This environment is used for the statistical parser experiments, evaluation, and analysis scripts.

### LogPPT Environment

Create and activate the separate LogPPT environment:

```bash
python3 -m venv .venv-logppt
source .venv-logppt/bin/activate
pip install -r requirements-logppt.txt
```

This environment is used only for LogPPT training. The runner invokes the two environments separately, using `.venv-logppt` for training and `.venv` for evaluation.

## Running Experiments

Run commands from the project root with the appropriate environment activated.

### Statistical Parsers

Activate `.venv`, then run an experiment configuration:

```bash
source .venv/bin/activate
python3 scripts/run_experiment.py master_2k.json
```

Available configurations:

| Configuration | Experiments |
|---|---|
| `master_2k.json` | All 14 statistical parsers on the 2k datasets |
| `master.json` | All 14 statistical parsers on the full datasets |
| `fast_2k.json` | Selected faster parsers on the 2k datasets |
| `fast_full.json` | Selected faster parsers on the full datasets |

Full-dataset experiments can take substantial time to complete.

The runner records completed parser/dataset combinations in `results/index.json` and skips combinations already marked complete. To rerun an individual experiment, remove its completion entry from the index and delete its corresponding output directory under `results/`.

### LogPPT

Activate `.venv-logppt` and run:

```bash
source .venv-logppt/bin/activate
python3 scripts/run_logppt_experiment.py
```

The LogPPT runner uses both environments automatically. It processes the full-dataset collection and skips datasets already recorded as complete.

## Results and Analysis

Live experiment output is written to `results/`. This directory is excluded from Git so that local experiment progress and temporary outputs are not committed.

The submitted snapshot of completed experiments is included in `artifacts/`:

- `artifacts/results/`: parser metrics and template inventories, organized by dataset type, parser, and dataset.
- `artifacts/results/experiment_summary.json`: completion records, run IDs, runtimes, and artifact-relative output locations.
- `artifacts/results/timings.csv`: recorded timing information.
- `artifacts/graphs/`: generated analysis graphs.
- `artifacts/logs/`: available experiment logs.
- `artifacts/metadata/`: experiment configurations, run manifests, and benchmark provenance.

To regenerate analysis graphs from local experiment output, activate `.venv` and run:

```bash
python3 analysis/run_analysis.py
```

Graphs are written to `analysis/graphs/`. The analysis script skips graphs that already exist. To regenerate them, delete the existing graph images first:

```bash
rm analysis/graphs/*/*.png
python3 analysis/run_analysis.py
```

The submitted graph images can be viewed in `artifacts/graphs/` without rerunning the experiments.

## Reproducibility Notes

The benchmark repository revision used is recorded in `artifacts/metadata/benchmark_source.txt`. The SLCT executable was rebuilt locally for the experiments, and the LogPPT timing file contains the measurements collected during the completed runs.

The artifact snapshot preserves the completed results and relevant run metadata. It does not include the local progress index or incomplete experiment output. A fresh checkout can run the configurations from the beginning.