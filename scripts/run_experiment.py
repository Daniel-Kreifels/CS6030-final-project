#!/usr/bin/env python3
"""Run selected Loghub-2.0 parser/dataset combinations.

Runs every parser for one dataset before moving to the next dataset. Keeps
compact metrics/template outputs, deletes per-line parsed logs, tracks
completed combinations globally, and records parser runtimes.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = PROJECT_ROOT / "results"
RPR_ROOT = Path(os.environ.get(
    "LOGHUB_RPR",
    str(Path.home() / "projects" / "loghub-2.0")
)).expanduser().resolve()
EVALUATION_DIR = RPR_ROOT / "benchmark" / "evaluation"

PARSERS = [
    "AEL", "Drain", "IPLoM", "LenMa", "LFA", "LogCluster", "LogLSHD",
    "LogMine", "Logram", "LogSig", "MoLFI", "SHISO", "SLCT", "Spell",
]

ANALYSES = [
    ("all_templates", []),
    ("bottom_10_percent_frequency", ["--frequent", "10"]),
    ("top_10_percent_frequency", ["--frequent", "-10"]),
    ("parameter_count_0", ["--complex", "1"]),
    ("parameter_count_1_to_4", ["--complex", "2"]),
    ("parameter_count_5_plus", ["--complex", "3"]),
]

TIMINGS_CSV = RESULTS_ROOT / "timings.csv"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_config(argument: str) -> tuple[Path, dict[str, Any]]:
    candidate = Path(argument).expanduser()
    if not candidate.exists():
        candidate = PROJECT_ROOT / "configs" / argument
        if candidate.suffix.lower() != ".json":
            candidate = candidate.with_suffix(".json")
    candidate = candidate.resolve()
    if not candidate.is_file():
        raise FileNotFoundError(f"Configuration file not found: {candidate}")

    with candidate.open(encoding="utf-8") as f:
        config = json.load(f)

    for field in ("parsers", "datasets", "dataset_type"):
        if field not in config:
            raise ValueError(f"Missing required config field: {field}")
    if not isinstance(config["parsers"], list) or not config["parsers"]:
        raise ValueError("'parsers' must be a non-empty JSON array.")
    if not isinstance(config["datasets"], list) or not config["datasets"]:
        raise ValueError("'datasets' must be a non-empty JSON array.")
    if config["dataset_type"] not in ("full", "2k"):
        raise ValueError("'dataset_type' must be either 'full' or '2k'.")

    unknown = sorted(set(config["parsers"]) - set(PARSERS))
    if unknown:
        raise ValueError(
            "Unsupported parser(s): " + ", ".join(unknown)
            + ". This runner currently supports the 14 statistic-based parsers."
        )
    return candidate, config


def next_run_directory() -> tuple[str, Path]:
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    existing = []
    for path in RESULTS_ROOT.glob("run_[0-9][0-9][0-9][0-9]"):
        try:
            existing.append(int(path.name.split("_")[1]))
        except (IndexError, ValueError):
            pass
    number = max(existing, default=0) + 1
    run_id = f"run_{number:04d}"
    run_dir = RESULTS_ROOT / run_id
    run_dir.mkdir()
    return run_id, run_dir


def read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def atomic_write_json(path: Path, data: Any) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    temp.replace(path)


def extract_dataset_list(source: str, variable: str) -> list[str]:
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == variable:
                    value = ast.literal_eval(node.value)
                    if isinstance(value, list):
                        return value
    raise RuntimeError(f"Could not find literal {variable} list in parser script.")


def supported_datasets(parser: str, dataset_type: str) -> list[str]:
    script = EVALUATION_DIR / f"{parser}_eval.py"
    if not script.is_file():
        return []
    variable = "datasets_full" if dataset_type == "full" else "datasets_2k"
    return extract_dataset_list(
        script.read_text(encoding="utf-8"), variable
    )


def experiment_scope(config: dict[str, Any]) -> tuple[list[str], list[str], int]:
    """Use master.json as the persistent campaign scope for split configs."""
    parsers = list(config["parsers"])
    datasets = list(config["datasets"])
    master_path = PROJECT_ROOT / "configs" / "master.json"

    if master_path.is_file():
        master = read_json(master_path, {})
        if (
            master.get("dataset_type") == config["dataset_type"]
            and set(config["parsers"]).issubset(set(master.get("parsers", [])))
            and set(config["datasets"]).issubset(set(master.get("datasets", [])))
        ):
            parsers = list(master["parsers"])
            datasets = list(master["datasets"])

    total = 0
    for parser in parsers:
        available = set(supported_datasets(parser, config["dataset_type"]))
        total += sum(1 for dataset in datasets if dataset in available)
    return parsers, datasets, total


def read_parse_time(csv_path: Path) -> float | None:
    """Read the official evaluator's parse_time field from a metrics CSV."""
    if not csv_path.is_file():
        return None
    try:
        with csv_path.open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                raw = row.get("parse_time")
                if raw is not None and raw.strip():
                    return float(raw)
    except (OSError, ValueError, csv.Error):
        return None
    return None


def create_logcluster_templates_csv(structured_path: Path) -> Path:
    """Reconstruct LogCluster's templates CSV from its structured CSV."""
    templates = {}

    with structured_path.open(
        "r", newline="", encoding="utf-8-sig"
    ) as source:
        reader = csv.DictReader(source)

        if not reader.fieldnames or "EventTemplate" not in reader.fieldnames:
            raise RuntimeError(
                f"LogCluster structured CSV has no EventTemplate column: "
                f"{structured_path}"
            )

        for row in reader:
            template = row["EventTemplate"]

            if template not in templates:
                event_id = hashlib.md5(
                    template.encode("utf-8")
                ).hexdigest()[:8]

                templates[template] = {
                    "EventId": event_id,
                    "EventTemplate": template,
                    "Occurrences": 0,
                }

            templates[template]["Occurrences"] += 1

    templates_path = structured_path.with_name(
        structured_path.name.removesuffix("_structured.csv")
        + "_templates.csv"
    )

    with templates_path.open(
        "w", newline="", encoding="utf-8"
    ) as destination:
        writer = csv.DictWriter(
            destination,
            fieldnames=["EventId", "EventTemplate", "Occurrences"],
        )
        writer.writeheader()
        writer.writerows(templates.values())

    return templates_path


def backfill_existing_parse_times(index: dict[str, Any]) -> None:
    """Recover timings for older completed runs from their saved all-template CSV."""
    changed = False
    for record in index.get("completed", {}).values():
        if record.get("parser_runtime_seconds") is not None:
            continue
        relative_dir = record.get("output_directory")
        if not relative_dir:
            continue
        combo_dir = PROJECT_ROOT / relative_dir
        parser = record.get("parser", "")
        dataset = record.get("dataset", "")
        combo_name = f"{parser}__{dataset}"
        metric_file = combo_dir / f"{combo_name}__all_templates__metrics.csv"
        parse_time = read_parse_time(metric_file)
        if parse_time is not None:
            record["parser_runtime_seconds"] = parse_time
            record["parser_runtime_source"] = "official evaluator parse_time"
            changed = True
    if changed:
        return


def write_timings_csv(index: dict[str, Any]) -> None:
    """Rebuild a single analysis-friendly timing table from the global index."""
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    temp = TIMINGS_CSV.with_suffix(".csv.tmp")
    fields = [
        "dataset_type", "dataset", "parser", "parser_runtime_seconds",
        "parser_runtime_source", "first_evaluation_wall_seconds",
        "run_id", "completed_at",
    ]
    records = []
    for record in index.get("completed", {}).values():
        records.append({field: record.get(field, "") for field in fields})
    records.sort(key=lambda r: (
        r["dataset_type"], r["dataset"], r["parser"]
    ))
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    temp.replace(TIMINGS_CSV)


def progress_counts(index: dict[str, Any], parsers: list[str],
                    datasets: list[str], dataset_type: str) -> tuple[int, int]:
    total = 0
    completed = 0
    done = index.get("completed", {})
    for parser in parsers:
        available = set(supported_datasets(parser, dataset_type))
        for dataset in datasets:
            if dataset not in available:
                continue
            total += 1
            key = f"{dataset_type}::{parser}::{dataset}"
            if key in done:
                completed += 1
    return completed, total


def print_progress(index: dict[str, Any], parsers: list[str],
                   datasets: list[str], dataset_type: str) -> None:
    completed, total = progress_counts(index, parsers, datasets, dataset_type)
    print(
        f"Overall progress: {completed}/{total} combinations completed; "
        f"{total - completed} remaining.",
        flush=True,
    )


def make_isolated_script(original: Path, parser: str, dataset: str,
                         output_dir: Path, dataset_type: str) -> Path:
    source = original.read_text(encoding="utf-8")
    dataset_variable = "datasets_full" if dataset_type == "full" else "datasets_2k"
    supported = extract_dataset_list(source, dataset_variable)
    if dataset not in supported:
        raise ValueError(f"{parser} does not list {dataset} in {dataset_variable}.")

    dataset_block = re.compile(
        r"(?m)^([ \t]*)if args\.full_data:[ \t]*\n"
        r"[ \t]*datasets[ \t]*=[ \t]*datasets_full[ \t]*\n"
        r"[ \t]*else:[ \t]*\n"
        r"[ \t]*datasets[ \t]*=[ \t]*datasets_2k[ \t]*"
    )
    source, replacements = dataset_block.subn(
        r'\1datasets = [os.environ["LOGHUB_DATASET"]]\n', source, count=1
    )
    if replacements != 1:
        raise RuntimeError(f"Could not isolate dataset selection in {original.name}.")

    output_assignment = re.compile(r"(?m)^([ \t]*)output_dir[ \t]*=.*$")
    source, replacements = output_assignment.subn(
        r'\1output_dir = os.environ["LOGHUB_OUTPUT_DIR"]', source, count=1
    )
    if replacements != 1:
        raise RuntimeError(f"Could not redirect output_dir in {original.name}.")

    source = re.sub(
        r"(?m)^([ \t]*)post_average\(.*\)[ \t]*$",
        r"\1# post_average suppressed by CS6030 reproduction runner",
        source,
    )

    temp_script = EVALUATION_DIR / f".runner_{parser}_{os.getpid()}.py"
    temp_script.write_text(source, encoding="utf-8")
    return temp_script


def expected_summary_name(analysis_args: list[str], otc: bool) -> str:
    complex_value = "0"
    frequent_value = "0"
    if "--complex" in analysis_args:
        complex_value = analysis_args[analysis_args.index("--complex") + 1]
    if "--frequent" in analysis_args:
        frequent_value = analysis_args[analysis_args.index("--frequent") + 1]
    return (
        f"summary_[otc={otc},complex={complex_value},"
        f"frequent={frequent_value}].csv"
    )


def run_combination(parser: str, dataset: str, dataset_type: str,
                    run_dir: Path) -> dict[str, Any]:
    original_script = EVALUATION_DIR / f"{parser}_eval.py"
    if not original_script.is_file():
        raise FileNotFoundError(f"Official evaluation script missing: {original_script}")

    combo_name = f"{parser}__{dataset}"
    combo_dir = run_dir / "runs" / combo_name
    combo_dir.mkdir(parents=True, exist_ok=True)
    working_dir = combo_dir / "_working"
    working_dir.mkdir()

    temp_script = make_isolated_script(
        original_script, parser, dataset, working_dir, dataset_type
    )
    env = os.environ.copy()
    env["LOGHUB_DATASET"] = dataset
    env["LOGHUB_OUTPUT_DIR"] = str(working_dir)

    completed_analyses = []
    parser_runtime_seconds = None
    first_evaluation_wall_seconds = None
    parser_runtime_source = "official evaluator parse_time"

    try:
        for analysis_name, analysis_args in ANALYSES:
            command = [sys.executable, str(temp_script)]
            otc = dataset_type == "2k"
            command.append("-full" if dataset_type == "full" else "-otc")
            command.extend(analysis_args)

            summary_name = expected_summary_name(analysis_args, otc=otc)
            summary_path = working_dir / summary_name
            if summary_path.exists():
                summary_path.unlink()

            log_path = combo_dir / "failed_run.log"
            started = time.perf_counter()
            with log_path.open("w", encoding="utf-8") as log:
                result = subprocess.run(
                    command, cwd=EVALUATION_DIR, env=env,
                    stdout=log, stderr=subprocess.STDOUT, check=False,
                )
            wall_seconds = time.perf_counter() - started

            if result.returncode != 0:
                raise RuntimeError(
                    f"{parser}/{dataset}: official script exited with "
                    f"status {result.returncode}; see {log_path}"
                )
            if not summary_path.is_file():
                raise RuntimeError(
                    f"{parser}/{dataset}: expected metric file was not created: "
                    f"{summary_path.name}"
                )

            destination = combo_dir / f"{combo_name}__{analysis_name}__metrics.csv"
            shutil.move(str(summary_path), str(destination))
            completed_analyses.append(analysis_name)

            if analysis_name == "all_templates":
                first_evaluation_wall_seconds = wall_seconds
                parser_runtime_seconds = read_parse_time(destination)
                structured = list(working_dir.glob("*_structured.csv"))

                if not structured or not any(p.stat().st_size > 0 for p in structured):
                    raise RuntimeError(
                        f"{parser}/{dataset}: no non-empty parsed output was produced."
                    )

                if parser == "LogCluster":
                    create_logcluster_templates_csv(structured[0])

        template_files = list(working_dir.glob("*_templates.csv"))
        if template_files:
            shutil.move(
                str(template_files[0]),
                str(combo_dir / f"{combo_name}__templates.csv"),
            )
        else:
            raise RuntimeError(
                f"{parser}/{dataset}: parser did not produce a templates CSV."
            )

        for path in working_dir.glob("*_structured.csv"):
            path.unlink(missing_ok=True)
        shutil.rmtree(working_dir, ignore_errors=True)
        log_path = combo_dir / "failed_run.log"
        log_path.unlink(missing_ok=True)

        return {
            "parser": parser,
            "dataset": dataset,
            "dataset_type": dataset_type,
            "status": "completed",
            "analyses": completed_analyses,
            "parser_runtime_seconds": parser_runtime_seconds,
            "parser_runtime_source": parser_runtime_source if parser_runtime_seconds is not None else "not reported by evaluator",
            "first_evaluation_wall_seconds": first_evaluation_wall_seconds,
            "output_directory": str(combo_dir.relative_to(PROJECT_ROOT)),
            "completed_at": utc_now(),
        }
    except Exception:
        for path in working_dir.glob("*_structured.csv"):
            path.unlink(missing_ok=True)
        shutil.rmtree(working_dir, ignore_errors=True)
        raise
    finally:
        temp_script.unlink(missing_ok=True)


def main() -> int:
    argp = argparse.ArgumentParser(
        description="Run selected Loghub-2.0 parser/dataset combinations."
    )
    argp.add_argument(
        "config",
        help="JSON filename in configs/ (or a path to a JSON configuration).",
    )
    args = argp.parse_args()

    config_path, config = load_config(args.config)
    if not EVALUATION_DIR.is_dir():
        raise FileNotFoundError(
            f"RPR evaluation directory not found: {EVALUATION_DIR}. "
            "Set LOGHUB_RPR if your RPR is elsewhere."
        )

    scope_parsers, scope_datasets, scope_total = experiment_scope(config)
    run_id, run_dir = next_run_directory()
    index_path = RESULTS_ROOT / "index.json"
    index = read_json(index_path, {"completed": {}})
    index.setdefault("completed", {})
    backfill_existing_parse_times(index)
    atomic_write_json(index_path, index)
    write_timings_csv(index)

    manifest = {
        "run_id": run_id,
        "created_at": utc_now(),
        "config_file": str(config_path),
        "config": config,
        "rpr_path": str(RPR_ROOT),
        "python_executable": sys.executable,
        "requested_combinations": [],
    }
    shutil.copy2(config_path, run_dir / "config.json")

    print(f"Created {run_dir}")
    print(f"Using RPR: {RPR_ROOT}")
    print(f"Using Python: {sys.executable}")
    print(
        f"Experiment scope: {scope_total} supported combinations "
        f"({config['dataset_type']})."
    )
    print_progress(index, scope_parsers, scope_datasets, config["dataset_type"])

    # Dataset is the outer loop: finish all requested parsers on one dataset
    # before starting the next dataset.
    for dataset in config["datasets"]:
        print(f"\n========== DATASET: {dataset} ==========", flush=True)
        for parser in config["parsers"]:
            script = EVALUATION_DIR / f"{parser}_eval.py"
            if not script.is_file():
                print(f"SKIP {parser}: no official evaluation script found.")
                continue
            supported = set(supported_datasets(parser, config["dataset_type"]))
            if dataset not in supported:
                print(f"SKIP {parser}/{dataset}: not supported by official script.")
                continue

            key = f"{config['dataset_type']}::{parser}::{dataset}"
            if key in index["completed"]:
                previous = index["completed"][key]
                print(
                    f"SKIP {parser}/{dataset}: already completed in "
                    f"{previous.get('run_id', 'an earlier run')}."
                )
                print_progress(index, scope_parsers, scope_datasets, config["dataset_type"])
                continue

            print(f"\n=== RUN {parser} / {dataset} ({config['dataset_type']}) ===", flush=True)
            manifest["requested_combinations"].append(key)
            atomic_write_json(run_dir / "manifest.json", manifest)

            try:
                record = run_combination(
                    parser, dataset, config["dataset_type"], run_dir
                )
                record["run_id"] = run_id
                index["completed"][key] = record
                atomic_write_json(index_path, index)
                write_timings_csv(index)
                print(
                    f"COMPLETED {parser}/{dataset} "
                    f"(parser time: "
                    f"{record['parser_runtime_seconds'] if record['parser_runtime_seconds'] is not None else 'not reported'} seconds)"
                )
            except Exception as exc:
                failure = {
                    "parser": parser,
                    "dataset": dataset,
                    "dataset_type": config["dataset_type"],
                    "status": "failed",
                    "error": str(exc),
                    "failed_at": utc_now(),
                    "run_id": run_id,
                }
                manifest.setdefault("failures", []).append(failure)
                atomic_write_json(run_dir / "manifest.json", manifest)
                print(f"FAILED {parser}/{dataset}: {exc}")

            print_progress(index, scope_parsers, scope_datasets, config["dataset_type"])

    manifest["finished_at"] = utc_now()
    manifest["completed_combinations"] = [
        key for key, value in index["completed"].items()
        if value.get("run_id") == run_id
    ]
    atomic_write_json(run_dir / "manifest.json", manifest)
    print(f"\nFinished {run_id}. Results: {run_dir}")
    print(f"Global duplicate-prevention index: {index_path}")
    print(f"Parser timing summary: {TIMINGS_CSV}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
