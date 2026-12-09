from pathlib import Path
import pandas as pd

import matplotlib.pyplot as plt


def save_figure(fig, output_directory, filename, dpi=300):
    """
    Save a graph unless it already exists.

    The graph is first saved to a temporary file. It is only moved
    to its final location after saving succeeds.

    Returns True if the graph was saved, False if it already existed.
    """
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    output_path = output_directory / filename

    if output_path.exists():
        plt.close(fig)
        print(f"  Skipping existing graph: {filename}")
        return False

    # Preserve the intended image format when saving to a temporary file.
    image_format = output_path.suffix.lstrip(".").lower()

    if not image_format:
        raise ValueError(f"Graph filename needs an extension: {filename}")

    temporary_path = output_directory / f".{output_path.stem}.tmp"

    try:
        fig.savefig(
            temporary_path,
            format=image_format,
            dpi=dpi,
            bbox_inches="tight",
        )

        temporary_path.replace(output_path)
        print(f"  Saved graph: {filename}")
        return True

    except Exception:
        if temporary_path.exists():
            temporary_path.unlink()
        raise

    finally:
        plt.close(fig)


# Add analysis functions below this line.
#
# Every analysis function must:
#   1. Begin with "analyze_".
#   2. Accept data and output_directory as arguments.
#   3. Have a one-line docstring describing its graphs.
#   4. Use save_figure() to save graphs.
#
# Example:
#
# def analyze_example(data, output_directory):
#     """Example graph showing the relationship between two metrics."""
#
#     metrics = data["metrics"]
#
#     if metrics.empty:
#         print("  No metric data available.")
#         return
#
#     fig, ax = plt.subplots()
#     ax.plot([1, 2, 3], [1, 4, 9])
#     ax.set_title("Example")
#
#     save_figure(fig, output_directory, "example.png")

def analyze_average_parser_accuracy(data, output_directory):
    """Compare average GA, FGA, PA, and FTA scores across 2k and full datasets for each parser."""

    metrics = data["metrics"]

    if metrics.empty:
        print("  No metric data available.")
        return

    metric_columns = ["GA", "FGA", "PA", "FTA"]
    required_columns = [
        "parser",
        "dataset_type",
        "metric_group",
        *metric_columns,
    ]

    missing_columns = [
        column for column in required_columns
        if column not in metrics.columns
    ]

    if missing_columns:
        print(f"  Missing required columns: {missing_columns}")
        return

    # Only use the overall evaluation, not frequency-based subsets.
    overall = metrics[
        metrics["metric_group"].astype(str).str.lower() == "all_templates"
    ].copy()

    if overall.empty:
        print("  No all_templates metric data available.")
        return

    # Convert metric values to numeric.
    for column in metric_columns:
        overall[column] = pd.to_numeric(
            overall[column], errors="coerce"
        )

    # Keep only the two dataset types being compared.
    overall = overall[
        overall["dataset_type"].isin(["2k", "full"])
    ]

    if overall.empty:
        print("  No 2k or full dataset results available.")
        return

    # Average each metric across datasets for each parser and dataset type.
    averages = (
        overall.groupby(["parser", "dataset_type"])[metric_columns]
        .mean()
    )

    parsers = sorted(overall["parser"].unique())

    # Each metric gets adjacent 2k and full bars.
    series = [
        ("2k", "GA", "2k GA"),
        ("full", "GA", "2.0 GA"),
        ("2k", "FGA", "2k FGA"),
        ("full", "FGA", "2.0 FGA"),
        ("2k", "PA", "2k PA"),
        ("full", "PA", "2.0 PA"),
        ("2k", "FTA", "2k FTA"),
        ("full", "FTA", "2.0 FTA"),
    ]

    fig, ax = plt.subplots(figsize=(max(12, len(parsers) * 1.2), 7))

    positions = list(range(len(parsers)))
    bar_width = 0.1
    total_width = bar_width * len(series)

    for i, (dataset_type, metric, label) in enumerate(series):
        values = []

        for parser in parsers:
            key = (parser, dataset_type)

            if key in averages.index:
                values.append(averages.loc[key, metric])
            else:
                values.append(float("nan"))

        offsets = [
            position - total_width / 2 + (i + 0.5) * bar_width
            for position in positions
        ]

        ax.bar(
            offsets,
            values,
            bar_width,
            label=label,
        )

    ax.set_title("Average Parser Accuracy: 2k vs. Full Datasets")
    ax.set_xlabel("Parser")
    ax.set_ylabel("Average Score")
    ax.set_xticks(positions)
    ax.set_xticklabels(parsers, rotation=45, ha="right")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18))

    fig.tight_layout()

    save_figure(
        fig,
        output_directory,
        "average_parser_accuracy.png",
    )
