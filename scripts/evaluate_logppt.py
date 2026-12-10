
import argparse
import os
import shutil
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, os.path.expanduser("~/projects/loghub-2.0/benchmark"))

from old_benchmark.Drain_benchmark import benchmark_settings
from scripts.logppt_evaluation.utils.evaluator_main import (
    evaluator,
    prepare_results,
)

HOME = Path.home()
PROJECT = HOME / "projects/loghub-2.0"

INPUT_DIR = PROJECT / "full_dataset"
OUTPUT_DIR = PROJECT / "result/result_LogPPT_full"
SUMMARY_ROOT = OUTPUT_DIR / "summaries"
RESULT_ROOT = PROJECT / "result"

CONFIGURATIONS = (
    [(mode, 0) for mode in range(4)]
    + [(0, mode) for mode in (5, -5, 10, -10, 20, -20)]
)


def summary_filename(complex_mode, frequent_mode):
    return (
        f"summary_[otc=False,complex={complex_mode},"
        f"frequent={frequent_mode}].csv"
    )


def migrate_proxifier_summaries():
    """Preserve the existing Proxifier summaries in the new directory."""
    source = OUTPUT_DIR
    destination = SUMMARY_ROOT / "Proxifier"
    destination.mkdir(parents=True, exist_ok=True)

    copied = 0
    for complex_mode, frequent_mode in CONFIGURATIONS:
        name = summary_filename(complex_mode, frequent_mode)
        src = source / name
        dst = destination / name

        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
            copied += 1

    print(f"Preserved {copied} existing Proxifier summaries.")


def evaluate_dataset(dataset, force=False):
    if dataset not in benchmark_settings:
        raise SystemExit(f"Unknown dataset: {dataset}")

    summary_dir = SUMMARY_ROOT / dataset
    summary_dir.mkdir(parents=True, exist_ok=True)

    existing = [
        summary_dir / summary_filename(c, f)
        for c, f in CONFIGURATIONS
    ]
    existing = [p for p in existing if p.exists()]

    if existing and not force:
        raise SystemExit(
            f"{dataset} already has {len(existing)} summaries in "
            f"{summary_dir}.\n"
            "Refusing to overwrite them. Use --force to reevaluate."
        )

    setting = benchmark_settings[dataset]
    log_file = setting["log_file"].replace("_2k", "_full")

    for complex_mode, frequent_mode in CONFIGURATIONS:
        print("\n" + "=" * 60)
        print(
            f"{dataset}: complex={complex_mode}, "
            f"frequent={frequent_mode}"
        )
        print("=" * 60)

        result_file = prepare_results(
            str(summary_dir),
            False,
            complex_mode,
            frequent_mode,
        )

        evaluator(
            dataset=dataset,
            input_dir=str(INPUT_DIR),
            output_dir=str(OUTPUT_DIR),
            log_file=log_file,
            LogParser=None,
            param_dict={},
            otc=False,
            complex=complex_mode,
            frequent=frequent_mode,
            result_file=result_file,
            summary_dir=str(summary_dir),
        )

    print(f"\nFinished evaluating {dataset}.")
    print(f"Summaries saved in: {summary_dir}")


def aggregate_results():
    SUMMARY_ROOT.mkdir(parents=True, exist_ok=True)

    for complex_mode, frequent_mode in CONFIGURATIONS:
        name = summary_filename(complex_mode, frequent_mode)
        frames = []

        for dataset in benchmark_settings:
            path = SUMMARY_ROOT / dataset / name
            if not path.exists():
                continue

            df = pd.read_csv(path)
            if not df.empty:
                frames.append(df)

        if not frames:
            print(f"No summaries found for {name}")
            continue

        combined = pd.concat(frames, ignore_index=True)
        combined = combined.drop_duplicates("Dataset", keep="last")

        # -1 means the parser runtime was unavailable during evaluation.
        # Do not include that placeholder in the average.
        if "parse_time" in combined.columns:
            combined.loc[combined["parse_time"] < 0, "parse_time"] = float("nan")

        numeric = combined.select_dtypes(include="number")
        averages = numeric.mean().round(3)

        average_row = {"Dataset": "Average"}
        average_row.update(averages.to_dict())

        combined = pd.concat(
            [combined, pd.DataFrame([average_row])],
            ignore_index=True,
        )

        if complex_mode != 0:
            destination = RESULT_ROOT / "complex"
        elif frequent_mode != 0:
            destination = RESULT_ROOT / "frequent"
        else:
            destination = RESULT_ROOT

        destination.mkdir(parents=True, exist_ok=True)

        tech = (
            f"LogPPT_full_complex={complex_mode}_"
            f"frequent={frequent_mode}.csv"
        )
        output_path = destination / tech
        combined.to_csv(output_path, index=False)

        print(
            f"{name}: {len(frames)} datasets -> {output_path}"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate and aggregate LogPPT full-dataset results."
    )
    parser.add_argument(
        "dataset",
        nargs="?",
        choices=sorted(benchmark_settings.keys()),
        help="Dataset to evaluate.",
    )
    parser.add_argument(
        "--aggregate",
        action="store_true",
        help="Rebuild aggregate CSVs from saved dataset summaries.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing summaries for the selected dataset.",
    )

    args = parser.parse_args()

    if args.aggregate:
        if args.dataset:
            parser.error("Do not specify a dataset with --aggregate.")
        aggregate_results()
        return

    if not args.dataset:
        parser.error("Specify a dataset or use --aggregate.")

    evaluate_dataset(args.dataset, force=args.force)


if __name__ == "__main__":
    main()
