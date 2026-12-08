# CS6030 Log Parser Reproduction Runner

This runner invokes the original evaluation scripts in the sibling RPR checkout:
`~/projects/loghub-2.0`.

## Run

From the project root:

```bash
python scripts/run_experiment.py master.json
```

The runner accepts either `master.json` (resolved under `configs/`) or a path
to a JSON file. Required fields are `parsers`, `datasets`, and `dataset_type`
(`full` or `2k`).

If RPR is in a different location, set:

```bash
export LOGHUB_RPR=/absolute/path/to/loghub-2.0
```

## Output and duplicate prevention

Each invocation creates `results/run_0001/`, incrementing the number for each
new invocation. `results/index.json` tracks completed parser/dataset/dataset-type
combinations globally. A completed combination is skipped on later attempts.
Failed combinations are not marked complete and can be retried.

For each successful combination, the runner keeps:
- one metrics CSV for all templates;
- one metrics CSV for the bottom 10% by ground-truth template frequency;
- one metrics CSV for the top 10% by ground-truth template frequency;
- one metrics CSV for 0-parameter templates;
- one metrics CSV for 1–4-parameter templates;
- one metrics CSV for 5+-parameter templates;
- the parser's compact template inventory CSV, including occurrence counts.

The large per-line `*_structured.csv` file is deleted after all six evaluations.
The original RPR checkout and its datasets are not copied into this repository.

## Important scope

This initial runner supports the 14 statistic-based parsers listed in
`benchmark/run_statistic_full.sh`. LogPPT and UniParser use separate GPU-oriented
environments and scripts in RPR; they are not included in this first runner.

The runner follows the repository's official launch-script convention: full
datasets run without oracle template correction, while 2k datasets run with
`-otc`. The evaluator summary filename records that setting.

The official evaluator reports GA, PA, FGA, PTA, RTA, and FTA. It does not
produce a metric named FPA. If FPA in the assignment means FTA, use the FTA
column. The official `--complex` categories are 0, 1–4, and 5+ wildcards in
the ground-truth templates.
