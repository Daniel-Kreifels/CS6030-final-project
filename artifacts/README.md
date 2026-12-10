# Experimental artifacts

This directory contains the submitted snapshot of the experiments performed
for this project.

## Contents

- `results/`: parser metrics and template inventories, organized by dataset
  type, parser, and dataset. `experiment_summary.json` records run IDs,
  completion times, runtimes, and the artifact-relative output locations.
- `results/timings.csv`: timing data collected by the experiment runners, when
  available.
- `graphs/`: copies of the generated analysis graphs.
- `logs/`: available LogPPT training logs and per-combination log files.
- `metadata/configs/`: the experiment configuration files used by the project.
- `metadata/runs/`: individual run configurations and manifests. These are
  provenance records; they are not nested result directories.

## Important distinction

These files are a snapshot of completed work. The experiment runners' local
progress index (`results/index.json`) is intentionally not included here.
A fresh checkout starts with no experiments marked as completed and can run
the configurations from the beginning.

## Snapshot inventory

- Completed experiment records: 330
- Result files copied: 2350
- Graph files copied: 15
- Log files copied: 41
