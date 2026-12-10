#!/usr/bin/env python3
"""Build a submission-ready artifacts/ snapshot without changing local results/.

The script copies:
  results/run_*/runs/<Parser__Dataset>/ -> artifacts/results/<dataset_type>/<parser>/<dataset>/
  analysis/graphs/                  -> artifacts/graphs/
  LogPPT training logs and failed-run logs -> artifacts/logs/
  configs, run configs, and manifests -> artifacts/metadata/

The local results/ and analysis/graphs/ directories are never modified.
The runner's progress index is converted into artifacts/results/experiment_summary.json;
it is NOT copied as results/index.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any


GENERATED_DIRS = ("results", "graphs", "logs", "metadata")


def load_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def safe_component(value: str) -> str:
    """Keep generated directory names portable and prevent path traversal."""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._")
    if not cleaned or cleaned in {".", ".."}:
        raise ValueError(f"Unsafe or empty path component: {value!r}")
    return cleaned


def copy_file(source: Path, destination: Path) -> bool:
    if not source.is_file():
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return True


def copy_tree_contents(source: Path, destination: Path) -> int:
    """Copy a directory's contents, not the directory itself."""
    if not source.is_dir():
        return 0
    count = 0
    for item in source.iterdir():
        target = destination / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
            count += sum(1 for p in item.rglob("*") if p.is_file())
        elif item.is_file():
            copy_file(item, target)
            count += 1
    return count


def sanitize_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    """Remove machine-specific paths while retaining experimental provenance."""
    cleaned = dict(manifest)
    if "rpr_path" in cleaned:
        cleaned["rpr_path"] = "$LOGHUB_RPR"
    if "python_executable" in cleaned:
        cleaned["python_executable"] = "<Python executable used for this run>"
    return cleaned


def copy_graphs(project: Path, artifact_root: Path) -> int:
    source = project / "analysis" / "graphs"
    destination = artifact_root / "graphs"
    return copy_tree_contents(source, destination)


def build(project: Path, artifacts: Path, force: bool = False) -> None:
    results = project / "results"
    index_path = results / "index.json"
    if not index_path.is_file():
        raise FileNotFoundError(
            f"Could not find {index_path}. Run this from the project root "
            "or pass --project-root."
        )

    index = load_json(index_path, {})
    completed = index.get("completed", {})
    if not isinstance(completed, dict):
        raise ValueError(f"{index_path} does not contain a 'completed' object.")

    if artifacts.exists() and any((artifacts / name).exists() for name in GENERATED_DIRS):
        if not force:
            raise FileExistsError(
                f"{artifacts} already contains generated artifact folders. "
                "Use --force to replace artifacts/results, graphs, logs, and metadata."
            )

    artifacts.mkdir(parents=True, exist_ok=True)
    for name in GENERATED_DIRS:
        target = artifacts / name
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)

    # Preserve the project's original experiment configurations.
    config_source = project / "configs"
    config_destination = artifacts / "metadata" / "configs"
    if config_source.is_dir():
        shutil.copytree(config_source, config_destination, dirs_exist_ok=True)

    # Copy every completed parser/dataset output into a semantic directory.
    # Run IDs are retained only in the summary/metadata, never as result folders.
    summary_records: list[dict[str, Any]] = []
    copied_result_files = 0
    missing_result_dirs: list[str] = []
    run_ids: set[str] = set()

    for key, raw_record in sorted(completed.items()):
        if not isinstance(raw_record, dict):
            continue
        record = dict(raw_record)
        parser = safe_component(str(record.get("parser", "unknown_parser")))
        dataset = safe_component(str(record.get("dataset", "unknown_dataset")))
        dataset_type = safe_component(str(record.get("dataset_type", "unknown_type")))
        relative_output = record.get("output_directory")
        run_id = str(record.get("run_id", "unknown_run"))
        if run_id != "unknown_run":
            run_ids.add(run_id)

        destination = artifacts / "results" / dataset_type / parser / dataset
        destination.mkdir(parents=True, exist_ok=True)

        source_output = None
        if relative_output:
            candidate = (project / str(relative_output)).resolve()
            # Do not allow an index entry to copy files from outside this project.
            try:
                candidate.relative_to(project.resolve())
            except ValueError:
                raise ValueError(
                    f"Output path for {key!r} points outside the project: {relative_output!r}"
                )
            source_output = candidate

        if source_output and source_output.is_dir():
            copied_result_files += copy_tree_contents(source_output, destination)
        else:
            missing_result_dirs.append(str(relative_output or key))

        record["source_run_id"] = run_id
        record["output_directory"] = (
            Path("results") / dataset_type / parser / dataset
        ).as_posix()
        summary_records.append({"experiment_key": key, **record})

    # Copy compact timing table, if present. It is data, not runner state.
    timings_source = results / "timings.csv"
    if timings_source.is_file():
        copy_file(timings_source, artifacts / "results" / "timings.csv")

    # Write a submission-oriented summary instead of copying index.json.
    summary = {
        "description": (
            "Snapshot of completed experiments. This file documents submitted "
            "results; it is not used by the experiment runners to skip work."
        ),
        "completed_experiment_count": len(summary_records),
        "experiments": summary_records,
        "missing_output_directories": missing_result_dirs,
    }
    write_json(artifacts / "results" / "experiment_summary.json", summary)

    # Copy run configurations and manifests as individual files, not run folders.
    metadata_runs = artifacts / "metadata" / "runs"
    metadata_runs.mkdir(parents=True, exist_ok=True)
    # Include manifests for every local run directory, even runs that ended
    # with failures and therefore have no completed record in index.json.
    for run_dir in sorted(results.glob("run_*")):
        if not run_dir.is_dir():
            continue
        run_id = run_dir.name
        config = run_dir / "config.json"
        manifest = run_dir / "manifest.json"
        if config.is_file():
            copy_file(config, metadata_runs / f"{safe_component(run_id)}_config.json")
        if manifest.is_file():
            data = load_json(manifest, {})
            if isinstance(data, dict):
                data = sanitize_manifest(data)
            write_json(metadata_runs / f"{safe_component(run_id)}_manifest.json", data)

    # Copy every log found under results/, including logs from failed or
    # partially completed combinations. Do not preserve run-number directories.
    logs_root = artifacts / "logs"
    copied_logs = 0
    output_lookup: dict[Path, tuple[str, str, str]] = {}
    logppt_log_lookup: dict[tuple[str, str], tuple[str, str, str]] = {}
    for raw_record in completed.values():
        if not isinstance(raw_record, dict):
            continue
        relative_output = raw_record.get("output_directory")
        if relative_output:
            output_path = (project / str(relative_output)).resolve()
            try:
                output_path.relative_to(project.resolve())
            except ValueError:
                continue
            identity = (
                safe_component(str(raw_record.get("dataset_type", "unknown_type"))),
                safe_component(str(raw_record.get("parser", "unknown_parser"))),
                safe_component(str(raw_record.get("dataset", "unknown_dataset"))),
            )
            output_lookup[output_path] = identity
            if identity[1].lower() == "logppt":
                logppt_log_lookup[(str(raw_record.get("run_id", "")), identity[2])] = identity

    for log_file in results.rglob("*.log"):
        if not log_file.is_file():
            continue
        identity = None

        # Parser/dataset output logs live inside a Parser__Dataset directory.
        for output_path, output_identity in output_lookup.items():
            try:
                log_file.relative_to(output_path)
                identity = output_identity
                break
            except ValueError:
                pass

        # LogPPT training logs live at the top level of their run directory.
        if identity is None:
            run_id = log_file.parent.name
            stem = log_file.stem
            if stem.endswith("_training"):
                dataset_name = stem[:-len("_training")]
                identity = logppt_log_lookup.get((run_id, dataset_name))

        if identity is None:
            # Preserve otherwise-unclassified logs without retaining run folders.
            destination = logs_root / "unclassified" / f"{log_file.parent.name}__{log_file.name}"
        else:
            dataset_type, parser_name, dataset_name = identity
            destination = logs_root / dataset_type / parser_name / dataset_name / log_file.name

        copied_logs += int(copy_file(log_file, destination))

    # Count distinct files in the final artifact, not copy operations.
    copied_logs = sum(1 for p in logs_root.rglob("*.log") if p.is_file())

    # Record the exact external benchmark revision used by the experiments.
    benchmark_info = (
        "Repository: https://github.com/logpai/loghub-2.0.git\n"
        "Commit: ac4aad2ea86f561e5a0acbc6587fa28b487259f9\n"
        "Environment variable: LOGHUB_RPR\n"
    )
    (artifacts / "metadata" / "benchmark_source.txt").write_text(
        benchmark_info, encoding="utf-8"
    )

    # Include graphs as a separate, easy-to-find artifact collection.
    graph_count = copy_graphs(project, artifacts)

    # A concise artifact README makes the snapshot self-describing.
    readme = f"""# Experimental artifacts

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

- Completed experiment records: {len(summary_records)}
- Result files copied: {copied_result_files}
- Graph files copied: {graph_count}
- Log files copied: {copied_logs}
"""
    (artifacts / "README.md").write_text(readme, encoding="utf-8")

    # Warn about GitHub's hard per-file limit and unusually large artifact sets.
    oversized = []
    large = []
    for path in artifacts.rglob("*"):
        if path.is_file():
            size = path.stat().st_size
            if size >= 100 * 1024 * 1024:
                oversized.append((size, path))
            elif size >= 50 * 1024 * 1024:
                large.append((size, path))

    total_bytes = sum(p.stat().st_size for p in artifacts.rglob("*") if p.is_file())
    print(f"Artifacts written to: {artifacts}")
    print(f"Completed experiments recorded: {len(summary_records)}")
    print(f"Result files copied: {copied_result_files}")
    print(f"Graph files copied: {graph_count}")
    print(f"Log files copied: {copied_logs}")
    print(f"Total artifact size: {total_bytes / (1024 * 1024):.2f} MiB")
    if missing_result_dirs:
        print(f"WARNING: {len(missing_result_dirs)} result directories were missing:")
        for item in missing_result_dirs:
            print(f"  - {item}")
    for size, path in large:
        print(f"WARNING: large file ({size / (1024 * 1024):.1f} MiB): {path}")
    for size, path in oversized:
        print(f"ERROR: file exceeds GitHub's 100 MiB limit ({size / (1024 * 1024):.1f} MiB): {path}")

    if oversized:
        raise SystemExit(
            "Artifact generation completed, but at least one file exceeds "
            "GitHub's 100 MiB per-file limit. Remove or handle those files before pushing."
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Copy local experiment results into a submission-ready artifacts/ folder."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path.cwd(),
        help="Project root (default: current directory).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Artifact directory (default: <project-root>/artifacts).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace existing generated artifact subfolders.",
    )
    args = parser.parse_args()

    project = args.project_root.expanduser().resolve()
    artifacts = (args.output or (project / "artifacts")).expanduser().resolve()

    if artifacts == project or project not in artifacts.parents:
        parser.error("Output must be a subdirectory of the project root.")
    try:
        build(project, artifacts, force=args.force)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
