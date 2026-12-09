# Log Parser Evaluation

## Requirements

- Python 3.10+
- Git
- The Loghub-2.0 benchmark repository and its datasets

## Setup

Clone this repository:

```bash
git clone https://github.com/Daniel-Kreifels/CS6030-final-project.git
cd CS6030-final-project
```

Create a virtual environment and install the project dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Clone the benchmark repository separately:

```bash
git clone https://github.com/logpai/loghub-2.0.git ~/projects/loghub-2.0
```

Set `LOGHUB_RPR` to the location of the benchmark repository:

```bash
export LOGHUB_RPR=~/projects/loghub-2.0
```

The benchmark repository must contain the required datasets and parser implementations.

## Running Experiments

Experiment configurations are stored in `configs/`.

- `master_2k.json`: all 14 statistical parsers on the 2k datasets.
- `master.json`: all 14 statistical parsers on the full datasets.
- `fast_2k.json`: selected faster parsers on the 2k datasets.
- `fast_full.json`: selected faster parsers on the full datasets.

Run a configuration with:

```bash
python scripts/run_experiment.py master_2k.json
```

Replace the configuration filename to run a different experiment set.

LogPPT uses a separate environment and runner. Install its dependencies from the LogPPT benchmark directory, then use:

```bash
python scripts/run_logppt_experiment.py
```

## Results and Analysis

Experiment results are saved under `results/`. The runner records completed experiments and avoids rerunning experiments already present in its index.

To generate the analysis graphs:

```bash
python analysis/run_analysis.py
```

Graphs are saved under `analysis/graphs/`.

To reproduce the experiments from scratch, remove the existing experiment outputs from `results/` before running the configurations again.