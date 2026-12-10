#!/usr/bin/env python3
"""Run LogPPT using the same results/index.json structure as run_experiment.py."""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = PROJECT_ROOT / "results"
CONFIG_PATH = PROJECT_ROOT / "configs" / "master.json"

RPR_ROOT = Path(os.environ.get(
    "LOGHUB_RPR",
    str(Path.home() / "projects" / "loghub-2.0")
)).expanduser().resolve()

LOGPPT_ROOT = RPR_ROOT / "benchmark" / "LogPPT"
INPUT_ROOT = RPR_ROOT / "full_dataset"
OUTPUT_ROOT = RPR_ROOT / "result" / "result_LogPPT_full"
SUMMARY_ROOT = OUTPUT_ROOT / "summaries"

TRAIN_PYTHON = PROJECT_ROOT / ".venv-logppt" / "bin" / "python"
EVAL_PYTHON = PROJECT_ROOT / ".venv" / "bin" / "python"
TRAIN_SCRIPT = PROJECT_ROOT / "scripts" / "logppt_train.py"

ANALYSES = [
    ("all_templates", 0, 0),
    ("parameter_count_0", 1, 0),
    ("parameter_count_1_to_4", 2, 0),
    ("parameter_count_5_plus", 3, 0),
    ("bottom_5_percent_frequency", 0, 5),
    ("top_5_percent_frequency", 0, -5),
    ("bottom_10_percent_frequency", 0, 10),
    ("top_10_percent_frequency", 0, -10),
    ("bottom_20_percent_frequency", 0, 20),
    ("top_20_percent_frequency", 0, -20),
]

def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path, default):
    if not path.exists():
        return default
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def atomic_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    temp.replace(path)


def next_run_directory():
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    existing = []

    for path in RESULTS_ROOT.glob("run_[0-9][0-9][0-9][0-9]"):
        try:
            existing.append(int(path.name.split("_")[1]))
        except (IndexError, ValueError):
            pass

    run_id = f"run_{max(existing, default=0) + 1:04d}"
    run_dir = RESULTS_ROOT / run_id
    run_dir.mkdir()
    return run_id, run_dir


def summary_filename(complex_mode, frequent_mode):
    return (
        f"summary_[otc=False,complex={complex_mode},"
        f"frequent={frequent_mode}].csv"
    )


def metrics_filename(dataset, analysis):
    return f"LogPPT__{dataset}__{analysis}__metrics.csv"


def combo_directory(run_dir, dataset):
    return run_dir / "runs" / f"LogPPT__{dataset}"


def summaries_complete(directory, dataset):
    for analysis, complex_mode, frequent_mode in ANALYSES:
        path = directory / metrics_filename(dataset, analysis)

        if not path.is_file() or path.stat().st_size == 0:
            return False

        try:
            with path.open(newline="", encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            if not any(row.get("Dataset") == dataset for row in rows):
                return False
        except (OSError, csv.Error):
            return False

    return True


def old_summaries_complete(dataset):
    directory = SUMMARY_ROOT / dataset

    for _, complex_mode, frequent_mode in ANALYSES:
        path = directory / summary_filename(complex_mode, frequent_mode)

        if not path.is_file() or path.stat().st_size == 0:
            return False

        try:
            with path.open(newline="", encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            if not any(row.get("Dataset") == dataset for row in rows):
                return False
        except (OSError, csv.Error):
            return False

    return True


def predictions_complete(dataset):
    structured = OUTPUT_ROOT / f"{dataset}_full.log_structured.csv"
    templates = OUTPUT_ROOT / f"{dataset}_full.log_templates.csv"

    return (
        structured.is_file() and structured.stat().st_size > 0
        and templates.is_file() and templates.stat().st_size > 0
    )


def read_parse_time(path):
    try:
        with path.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                value = row.get("parse_time")
                if value:
                    parsed = float(value)
                    return parsed if parsed >= 0 else None
    except (OSError, ValueError, csv.Error):
        pass
    return None


def write_timings_csv(index):
    path = RESULTS_ROOT / "timings.csv"
    temp = path.with_suffix(".csv.tmp")

    fields = [
        "dataset_type", "dataset", "parser", "parser_runtime_seconds",
        "parser_runtime_source", "first_evaluation_wall_seconds",
        "run_id", "completed_at",
    ]

    records = [
        {field: record.get(field, "") for field in fields}
        for record in index.get("completed", {}).values()
    ]
    records.sort(key=lambda r: (r["dataset_type"], r["dataset"], r["parser"]))

    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

    temp.replace(path)


def run_logged(command, cwd, env, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    print(f"Log: {log_path}", flush=True)

    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        assert process.stdout is not None

        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)

        returncode = process.wait()

    elapsed = time.perf_counter() - started

    if returncode != 0:
        raise RuntimeError(
            f"Command exited with status {returncode}. See {log_path}"
        )

    return elapsed


def extract_parse_time(log_path):
    text = log_path.read_text(encoding="utf-8", errors="replace")
    matches = re.findall(
        r"parsing time:\s*([0-9]+(?:\.[0-9]+)?)",
        text,
        flags=re.IGNORECASE,
    )
    return float(matches[-1]) if matches else None


def train_dataset(dataset, log_path):
    train_file = LOGPPT_ROOT / "datasets" / dataset / "32shot" / "2.json"
    validation_file = LOGPPT_ROOT / "datasets" / dataset / "test.json"
    log_file = INPUT_ROOT / dataset / f"{dataset}_full.log_structured.csv"

    for path in (train_file, validation_file, log_file):
        if not path.is_file():
            raise FileNotFoundError(f"Required input missing: {path}")

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["PYTHONPATH"] = str(LOGPPT_ROOT)

    command = [
        str(TRAIN_PYTHON),
        str(TRAIN_SCRIPT),
        "--mode", "prompt-tuning",
        "--train_file", str(train_file),
        "--validation_file", str(validation_file),
        "--model_name_or_path",
        str(LOGPPT_ROOT / "pretrained_models" / "roberta-base"),
        "--per_device_train_batch_size", "8",
        "--learning_rate", "5e-5",
        "--lr_scheduler_type", "polynomial",
        "--task_name", "log-parsing",
        "--num_warmup_steps", "20",
        "--max_train_steps", "200",
        "--log_file", str(log_file),
        "--shot", "32",
        "--dataset_name", dataset,
        "--task_output_dir", str(OUTPUT_ROOT),
    ]

    print(f"\n--- Training and parsing {dataset} ---", flush=True)
    wall_time = run_logged(command, LOGPPT_ROOT, env, log_path)

    if not predictions_complete(dataset):
        raise RuntimeError(
            f"{dataset}: training finished without producing both "
            "prediction files."
        )

    return extract_parse_time(log_path), wall_time


def evaluate_dataset(dataset, combo_dir, log_path, parse_time):
    # Import the already-patched evaluator used by evaluate_logppt.py.
    sys.path.insert(0, str(PROJECT_ROOT))
    sys.path.insert(0, str(RPR_ROOT / "benchmark"))

    from old_benchmark.Drain_benchmark import benchmark_settings
    from scripts.logppt_evaluation.utils.evaluator_main import (
        evaluator,
        prepare_results,
    )

    if dataset not in benchmark_settings:
        raise ValueError(f"Unknown LogPPT dataset: {dataset}")

    combo_name = f"LogPPT__{dataset}"
    setting = benchmark_settings[dataset]
    log_file = setting["log_file"].replace("_2k", "_full")

    # Remove partial metrics from an earlier interrupted evaluation.
    for analysis, complex_mode, frequent_mode in ANALYSES:
        (combo_dir / metrics_filename(dataset, analysis)).unlink(
            missing_ok=True
        )
        (combo_dir / summary_filename(complex_mode, frequent_mode)).unlink(
            missing_ok=True
        )

    for analysis, complex_mode, frequent_mode in ANALYSES:
        print(
            f"\n--- {dataset}: {analysis} "
            f"(complex={complex_mode}, frequent={frequent_mode}) ---",
            flush=True,
        )

        result_file = prepare_results(
            str(combo_dir), False, complex_mode, frequent_mode
        )

        evaluator(
            dataset=dataset,
            input_dir=str(INPUT_ROOT),
            output_dir=str(OUTPUT_ROOT),
            log_file=log_file,
            LogParser=None,
            param_dict={},
            otc=False,
            complex=complex_mode,
            frequent=frequent_mode,
            result_file=result_file,
            summary_dir=str(combo_dir),
        )

        source = combo_dir / result_file
        destination = combo_dir / metrics_filename(dataset, analysis)

        if not source.is_file():
            raise RuntimeError(
                f"{dataset}/{analysis}: evaluator did not create {source.name}"
            )

        # The evaluator reports -1 because parsing happened during training.
        # Replace it with the measured parser time when available.
        if parse_time is not None:
            rows = []
            with source.open(newline="", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                fields = reader.fieldnames
                rows = list(reader)

            if fields and "parse_time" in fields:
                for row in rows:
                    row["parse_time"] = str(parse_time)

                with source.open("w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)

        shutil.move(str(source), str(destination))

    template_source = OUTPUT_ROOT / f"{dataset}_full.log_templates.csv"
    if not template_source.is_file():
        raise RuntimeError(f"Missing predicted templates: {template_source}")

    shutil.copy2(
        template_source,
        combo_dir / f"{combo_name}__templates.csv",
    )

    if not summaries_complete(combo_dir, dataset):
        raise RuntimeError(f"{dataset}: one or more metrics files are incomplete.")


def migrate_existing(dataset, combo_dir, run_id):
    """Move already completed LogPPT results into the shared experiment layout."""
    if not old_summaries_complete(dataset):
        return False

    template_source = OUTPUT_ROOT / f"{dataset}_full.log_templates.csv"
    if not template_source.is_file():
        return False

    old_dir = SUMMARY_ROOT / dataset
    combo_dir.mkdir(parents=True, exist_ok=True)

    for analysis, complex_mode, frequent_mode in ANALYSES:
        source = old_dir / summary_filename(complex_mode, frequent_mode)
        destination = combo_dir / metrics_filename(dataset, analysis)
        shutil.copy2(source, destination)

    shutil.copy2(
        template_source,
        combo_dir / f"LogPPT__{dataset}__templates.csv",
    )

    return summaries_complete(combo_dir, dataset)


def main():
    with CONFIG_PATH.open(encoding="utf-8") as f:
        config = json.load(f)

    if config.get("dataset_type") != "full":
        raise ValueError("LogPPT runner requires dataset_type='full'.")

    datasets = config["datasets"]

    required = [
        TRAIN_SCRIPT, TRAIN_PYTHON, EVAL_PYTHON,
        LOGPPT_ROOT, INPUT_ROOT,
        RPR_ROOT / "benchmark" / "evaluation",
    ]
    for path in required:
        if not path.exists():
            raise FileNotFoundError(f"Required path missing: {path}")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

    run_id, run_dir = next_run_directory()
    index_path = RESULTS_ROOT / "index.json"
    index = read_json(index_path, {"completed": {}})
    index.setdefault("completed", {})

    manifest = {
        "run_id": run_id,
        "created_at": utc_now(),
        "config_file": str(CONFIG_PATH),
        "config": config,
        "parser": "LogPPT",
        "rpr_path": str(RPR_ROOT),
        "requested_combinations": [],
        "failures": [],
    }
    shutil.copy2(CONFIG_PATH, run_dir / "config.json")

    print(f"Created {run_dir}")
    print(f"Datasets: {len(datasets)}")
    print(f"LogPPT environment: {TRAIN_PYTHON}")
    print(f"Evaluation environment: {EVAL_PYTHON}")

    completed_count = 0
    failures = []

    for number, dataset in enumerate(datasets, start=1):
        key = f"full::LogPPT::{dataset}"
        combo_dir = combo_directory(run_dir, dataset)

        print(
            f"\n{'=' * 60}\n"
            f"DATASET {number}/{len(datasets)}: {dataset}\n"
            f"{'=' * 60}",
            flush=True,
        )

        if key in index["completed"]:
            print(f"SKIP {dataset}: already recorded as completed.")
            completed_count += 1
            continue

        manifest["requested_combinations"].append(key)
        atomic_json(run_dir / "manifest.json", manifest)

        try:
            combo_dir.mkdir(parents=True, exist_ok=True)

            # Import previously completed Proxifier/Linux results instead
            # of retraining or reevaluating them.
            if migrate_existing(dataset, combo_dir, run_id):
                parse_time = None
                training_wall = None
                print(f"Migrated existing results for {dataset}.")

            else:
                if predictions_complete(dataset):
                    print(f"Predictions already exist for {dataset}; skipping training.")
                    parse_time = None
                    training_wall = None
                else:
                    parse_time, training_wall = train_dataset(
                        dataset,
                        run_dir / f"{dataset}_training.log",
                    )

                evaluate_dataset(
                    dataset,
                    combo_dir,
                    run_dir / f"{dataset}_evaluation.log",
                    parse_time,
                )

            record = {
                "parser": "LogPPT",
                "dataset": dataset,
                "dataset_type": "full",
                "status": "completed",
                "analyses": [a[0] for a in ANALYSES],
                "parser_runtime_seconds": parse_time,
                "parser_runtime_source": (
                    "LogPPT training output: parsing time"
                    if parse_time is not None
                    else "not available from existing run"
                ),
                "training_wall_seconds": training_wall,
                "output_directory": str(combo_dir.relative_to(PROJECT_ROOT)),
                "completed_at": utc_now(),
                "run_id": run_id,
            }

            index["completed"][key] = record
            atomic_json(index_path, index)
            write_timings_csv(index)

            # The compact templates CSV and metrics are now safely stored.
            # The large per-line prediction file is no longer needed.
            structured = OUTPUT_ROOT / f"{dataset}_full.log_structured.csv"
            structured.unlink(missing_ok=True)

            completed_count += 1
            print(f"COMPLETED LogPPT/{dataset}", flush=True)

        except Exception as exc:
            failure = {
                "parser": "LogPPT",
                "dataset": dataset,
                "dataset_type": "full",
                "status": "failed",
                "error": str(exc),
                "failed_at": utc_now(),
                "run_id": run_id,
            }
            failures.append(failure)
            manifest["failures"].append(failure)
            atomic_json(run_dir / "manifest.json", manifest)
            print(f"FAILED LogPPT/{dataset}: {exc}", flush=True)

        print(
            f"Progress: {completed_count}/{len(datasets)} completed; "
            f"{len(failures)} failed.",
            flush=True,
        )

    manifest["finished_at"] = utc_now()
    manifest["completed_combinations"] = [
        key for key, record in index["completed"].items()
        if record.get("run_id") == run_id
    ]
    atomic_json(run_dir / "manifest.json", manifest)
    atomic_json(run_dir / "report.json", {
        "run_id": run_id,
        "completed": completed_count,
        "failures": failures,
        "finished_at": utc_now(),
    })
    write_timings_csv(index)

    print(f"\nFinished {run_id}. Results: {run_dir}")
    print(f"Shared index: {index_path}")
    print(f"Timing summary: {RESULTS_ROOT / 'timings.csv'}")
    print(f"Completed: {completed_count}/{len(datasets)}")

    if failures:
        print("\nFailures:")
        for failure in failures:
            print(f"  {failure['dataset']}: {failure['error']}")
        return 1

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
