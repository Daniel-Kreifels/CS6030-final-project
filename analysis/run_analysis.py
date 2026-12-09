import inspect
import json
import sys
import traceback
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
GRAPHS_DIR = PROJECT_ROOT / "analysis" / "graphs"

# Allow imports from the project root when this script is run directly.
sys.path.insert(0, str(PROJECT_ROOT))

from analysis import analyses


def load_json(path):
    """Load a JSON file."""
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def resolve_path(path):
    """Resolve a path stored in the experiment index."""
    path = Path(path)

    if path.is_absolute():
        return path

    return PROJECT_ROOT / path


def get_records(index):
    """Return experiment records from the results index."""
    if isinstance(index, dict):
        completed = index.get("completed")

        if isinstance(completed, dict):
            return list(completed.items())

        return [
            (key, value)
            for key, value in index.items()
            if isinstance(value, dict)
        ]

    if isinstance(index, list):
        return [
            (str(i), record)
            for i, record in enumerate(index)
            if isinstance(record, dict)
        ]

    raise ValueError("Unrecognized results/index.json structure.")


def load_experiment_data():
    """
    Load available experiment data.

    Returns a dictionary containing:
        metrics:   All available metric CSV rows.
        templates: All available template CSV rows.
        timings:   Contents of results/timings.csv, if available.
        runs:      Experiment metadata from results/index.json.
    """
    index_path = RESULTS_DIR / "index.json"

    if not index_path.exists():
        raise FileNotFoundError(f"Missing experiment index: {index_path}")

    index = load_json(index_path)
    records = get_records(index)

    metric_frames = []
    template_frames = []
    run_records = []

    for experiment_id, record in records:
        output_directory = record.get("output_directory")

        if not output_directory:
            continue

        output_directory = resolve_path(output_directory)

        if not output_directory.exists():
            continue

        parser = record.get("parser")
        dataset = record.get("dataset")
        dataset_type = record.get("dataset_type", "full")
        run_id = record.get("run_id")

        # Fall back to information encoded in the experiment ID.
        parts = experiment_id.split("::")
        if len(parts) >= 3:
            dataset_type = dataset_type or parts[0]
            parser = parser or parts[1]
            dataset = dataset or parts[2]

        if not parser or not dataset:
            print(f"Skipping record with incomplete metadata: {experiment_id}")
            continue

        run_metadata = {
            **record,
            "experiment_id": experiment_id,
            "parser": parser,
            "dataset": dataset,
            "dataset_type": dataset_type,
            "run_id": run_id,
        }
        run_records.append(run_metadata)

        # Load every metric CSV available for this experiment.
        for csv_path in output_directory.rglob("*__metrics.csv"):
            try:
                frame = pd.read_csv(csv_path)

                frame["parser"] = parser
                frame["dataset"] = dataset
                frame["dataset_type"] = dataset_type
                frame["run_id"] = run_id
                frame["experiment_id"] = experiment_id
                frame["metric_group"] = csv_path.name.split("__")[-2]
                frame["source_file"] = str(csv_path.relative_to(PROJECT_ROOT))

                metric_frames.append(frame)

            except Exception as error:
                print(f"Could not read metrics file {csv_path}: {error}")

        # Load the template CSV, if present.
        for csv_path in output_directory.rglob("*__templates.csv"):
            try:
                frame = pd.read_csv(csv_path)

                frame["parser"] = parser
                frame["dataset"] = dataset
                frame["dataset_type"] = dataset_type
                frame["run_id"] = run_id
                frame["experiment_id"] = experiment_id
                frame["source_file"] = str(csv_path.relative_to(PROJECT_ROOT))

                template_frames.append(frame)

            except Exception as error:
                print(f"Could not read template file {csv_path}: {error}")

    metrics = (
        pd.concat(metric_frames, ignore_index=True)
        if metric_frames
        else pd.DataFrame()
    )

    templates = (
        pd.concat(template_frames, ignore_index=True)
        if template_frames
        else pd.DataFrame()
    )

    timings_path = RESULTS_DIR / "timings.csv"

    if timings_path.exists():
        timings = pd.read_csv(timings_path)
    else:
        timings = pd.DataFrame()

    # Merge timing information when matching columns are available.
    if not metrics.empty and not timings.empty:
        merge_columns = [
            column
            for column in ["dataset_type", "dataset", "parser", "run_id"]
            if column in metrics.columns and column in timings.columns
        ]

        if {"dataset_type", "dataset", "parser"}.issubset(merge_columns):
            metrics = metrics.merge(
                timings,
                on=merge_columns,
                how="left",
                suffixes=("", "_timing"),
            )

    return {
        "metrics": metrics,
        "templates": templates,
        "timings": timings,
        "runs": pd.DataFrame(run_records),
    }


def discover_analyses():
    """Find all functions whose names begin with analyze_."""
    found = []

    for name, function in inspect.getmembers(analyses, inspect.isfunction):
        if (
            name.startswith("analyze_")
            and function.__module__ == analyses.__name__
        ):
            found.append(function)

    return found


def get_analysis_description(function):
    """Get the first line of an analysis function's docstring."""
    description = inspect.getdoc(function) or "No description provided."
    return description.splitlines()[0].strip()


def run_analysis(function, data):
    """Run one analysis, preserving any graphs it successfully creates."""
    folder_name = function.__name__.removeprefix("analyze_")
    output_directory = GRAPHS_DIR / folder_name
    output_directory.mkdir(parents=True, exist_ok=True)

    description = get_analysis_description(function)

    readme_path = output_directory / "README.md"
    readme_path.write_text(
        f"# {folder_name.replace('_', ' ').title()}\n\n"
        f"{description}\n",
        encoding="utf-8",
    )

    print(f"\nRunning analysis: {function.__name__}")

    try:
        function(data, output_directory)
        print("Finished.")
        return True

    except Exception:
        print("Analysis failed. Successfully saved graphs have been preserved.")
        traceback.print_exc()
        return False


def main():
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading experiment data...")
    data = load_experiment_data()

    print(f"Loaded {len(data['metrics'])} metric rows.")
    print(f"Loaded {len(data['templates'])} template rows.")
    print(f"Loaded {len(data['runs'])} experiment records.")

    available_analyses = discover_analyses()

    if not available_analyses:
        print("\nNo analysis functions found.")
        print("Add functions beginning with 'analyze_' to analysis/analyses.py.")
        return

    print(f"\nFound {len(available_analyses)} analysis function(s).")

    successes = 0
    failures = 0

    for function in available_analyses:
        if run_analysis(function, data):
            successes += 1
        else:
            failures += 1

    print("\n===== Analysis Summary =====")
    print(f"Successful: {successes}")
    print(f"Failed:     {failures}")


if __name__ == "__main__":
    main()
