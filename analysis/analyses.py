
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# Dataset and parser definitions used by the experiment.
DATASETS = [
    "Proxifier",
    "Linux",
    "Apache",
    "Zookeeper",
    "Mac",
    "HealthApp",
    "Hadoop",
    "HPC",
    "OpenStack",
    "OpenSSH",
    "BGL",
    "Spark",
    "Thunderbird",
    "HDFS",
]

FAST_PARSERS = [
    "AEL",
    "LogCluster",
    "LFA",
    "IPLoM",
    "Drain",
    "LogLSHD",
]

ACCURACY_METRICS = ["GA", "FGA", "PA", "FTA"]
ALL_SCORE_METRICS = ["GA", "PA", "FGA", "PTA", "RTA", "FTA"]

METRIC_COLORS = {
    "GA": "#83AEDD",
    "FGA": "#E8CB68",
    "PA": "#91C7A5",
    "FTA": "#D99AC5",
}


def save_figure(fig, output_directory, filename, dpi=300):
    """Save a graph unless it already exists."""
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    output_path = output_directory / filename

    if output_path.exists():
        plt.close(fig)
        print(f"  Skipping existing graph: {filename}")
        return False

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


def get_overall_metrics(data, dataset_type):
    """Return numeric overall-template metric rows for one dataset type."""
    metrics = data["metrics"]

    if metrics.empty:
        return pd.DataFrame()

    required = {
        "parser",
        "dataset",
        "dataset_type",
        "metric_group",
        *ACCURACY_METRICS,
    }

    missing = required - set(metrics.columns)

    if missing:
        print(f"  Missing metric columns: {sorted(missing)}")
        return pd.DataFrame()

    overall = metrics[
        (metrics["dataset_type"] == dataset_type)
        & (
            metrics["metric_group"].astype(str).str.lower()
            == "all_templates"
        )
    ].copy()

    for column in ACCURACY_METRICS:
        overall[column] = pd.to_numeric(
            overall[column], errors="coerce"
        )

    return overall


def get_common_datasets(metrics, parsers):
    """Find datasets with results for every selected parser."""
    available = {}

    for parser in parsers:
        available[parser] = set(
            metrics.loc[
                metrics["parser"] == parser,
                "dataset",
            ].dropna()
        )

    common = set(DATASETS)

    for parser in parsers:
        common &= available[parser]

    return [dataset for dataset in DATASETS if dataset in common]


def plot_parser_accuracy(
    metrics,
    parsers,
    datasets,
    output_directory,
    filename,
    title,
):
    """Plot average accuracy metrics for a balanced parser comparison."""
    if not datasets:
        print("  No common datasets available for this comparison.")
        return

    selected = metrics[
        metrics["parser"].isin(parsers)
        & metrics["dataset"].isin(datasets)
    ].copy()

    averages = (
        selected.groupby("parser")[ACCURACY_METRICS]
        .mean()
        .reindex(parsers)
    )

    # Each parser receives four adjacent bars, one per metric.
    bar_width = 0.18
    parser_spacing = 1.0
    metric_offsets = [
        (i - (len(ACCURACY_METRICS) - 1) / 2) * bar_width
        for i in range(len(ACCURACY_METRICS))
    ]

    fig, ax = plt.subplots(
        figsize=(max(12, len(parsers) * 1.1), 7)
    )

    positions = [
        i * parser_spacing for i in range(len(parsers))
    ]

    for metric, offset in zip(ACCURACY_METRICS, metric_offsets):
        ax.bar(
            [position + offset for position in positions],
            averages[metric].values,
            width=bar_width,
            color=METRIC_COLORS[metric],
            label=metric,
        )

    ax.set_title(
        f"{title}\n"
        f"{len(datasets)} common datasets: "
        f"{', '.join(datasets)}"
    )
    ax.set_ylabel("Average Score")
    ax.set_ylim(0, 1.05)

    ax.set_xticks(positions)
    ax.set_xticklabels(parsers, rotation=35, ha="right")

    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(title="Metric")

    fig.tight_layout()

    save_figure(fig, output_directory, filename)


def analyze_accuracy_2k(data, output_directory):
    """Compare all parsers using GA, FGA, PA, and FTA on the complete 2k dataset set."""
    metrics = get_overall_metrics(data, "2k")

    if metrics.empty:
        print("  No 2k metric data available.")
        return

    parsers = sorted(metrics["parser"].dropna().unique())
    datasets = get_common_datasets(metrics, parsers)

    print(f"  Parsers: {len(parsers)}")
    print(f"  Common datasets: {len(datasets)}")

    plot_parser_accuracy(
        metrics,
        parsers,
        datasets,
        output_directory,
        "accuracy_2k.png",
        "Parser Accuracy on 2k Datasets",
    )


def analyze_accuracy_full(data, output_directory):
    """Compare the six fast parsers using GA, FGA, PA, and FTA on their common full datasets."""
    metrics = get_overall_metrics(data, "full")

    if metrics.empty:
        print("  No full-dataset metric data available.")
        return

    available_parsers = set(metrics["parser"].dropna().unique())
    parsers = [
        parser for parser in FAST_PARSERS
        if parser in available_parsers
    ]

    if len(parsers) != len(FAST_PARSERS):
        missing = sorted(set(FAST_PARSERS) - available_parsers)
        print(f"  Missing fast parsers: {missing}")

    datasets = get_common_datasets(metrics, parsers)

    print(f"  Parsers: {len(parsers)}")
    print(f"  Common datasets: {len(datasets)}")

    plot_parser_accuracy(
        metrics,
        parsers,
        datasets,
        output_directory,
        "accuracy_full.png",
        "Parser Accuracy on Full Datasets",
    )


def analyze_full_coverage(data, output_directory):
    """Show the number of full datasets completed by each parser."""
    runs = data["runs"]

    if runs.empty:
        print("  No experiment records available.")
        return

    required = {"parser", "dataset", "dataset_type"}
    missing = required - set(runs.columns)

    if missing:
        print(f"  Missing run columns: {sorted(missing)}")
        return

    full_runs = runs[runs["dataset_type"] == "full"].copy()

    if full_runs.empty:
        print("  No completed full-dataset experiments available.")
        return

    # Count unique completed datasets for each parser.
    coverage = (
        full_runs.groupby("parser")["dataset"]
        .nunique()
        .sort_values()
    )

    fig, ax = plt.subplots(
        figsize=(11, max(6, len(coverage) * 0.45))
    )

    bars = ax.barh(
        coverage.index,
        coverage.values,
        color="#83AEDD",
    )

    for bar, count in zip(bars, coverage.values):
        ax.text(
            count + 0.15,
            bar.get_y() + bar.get_height() / 2,
            f"{count}/{len(DATASETS)}",
            va="center",
            fontsize=9,
        )

    ax.set_title("Full-Dataset Experiment Coverage")
    ax.set_xlabel("Completed Datasets")
    ax.set_xlim(0, len(DATASETS) + 1)
    ax.set_xticks(range(0, len(DATASETS) + 1))
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)

    fig.tight_layout()

    save_figure(
        fig,
        output_directory,
        "full_dataset_coverage.png",
    )



def analyze_runtime_vs_score(data, output_directory):
    """Compare average full-dataset runtime against accuracy for the six fast parsers on their common datasets."""

    metrics = get_overall_metrics(data, "full")

    if metrics.empty:
        print("  No full-dataset metric data available.")
        return

    required_columns = {
        "parser",
        "dataset",
        "parser_runtime_seconds",
        *ALL_SCORE_METRICS,
    }

    missing = required_columns - set(metrics.columns)

    if missing:
        print(f"  Missing columns: {sorted(missing)}")
        return

    available_parsers = set(metrics["parser"].dropna().unique())
    parsers = [
        parser for parser in FAST_PARSERS
        if parser in available_parsers
    ]

    datasets = get_common_datasets(metrics, parsers)

    if not datasets:
        print("  No common full datasets available.")
        return

    selected = metrics[
        metrics["parser"].isin(parsers)
        & metrics["dataset"].isin(datasets)
    ].copy()

    numeric_columns = [
        "parser_runtime_seconds",
        *ALL_SCORE_METRICS,
    ]

    for column in numeric_columns:
        selected[column] = pd.to_numeric(
            selected[column], errors="coerce"
        )

    selected = selected[
        selected["parser_runtime_seconds"].notna()
        & (selected["parser_runtime_seconds"] > 0)
    ]

    if selected.empty:
        print("  No valid runtime records available.")
        return

    print(f"  Parsers: {len(parsers)}")
    print(f"  Common datasets: {len(datasets)}")
    print(
        "  Records with valid runtimes: "
        f"{selected['experiment_id'].nunique()}"
    )

    for metric in ALL_SCORE_METRICS:
        plot_data = selected.dropna(
            subset=[metric]
        )

        averages = (
            plot_data.groupby("parser")
            .agg(
                average_runtime=("parser_runtime_seconds", "mean"),
                average_score=(metric, "mean"),
            )
            .reset_index()
        )

        if averages.empty:
            continue

        fig, ax = plt.subplots(figsize=(10, 7))

        ax.scatter(
            averages["average_runtime"],
            averages["average_score"],
            color="#83AEDD",
            s=85,
            alpha=0.85,
            edgecolors="black",
            linewidths=0.6,
        )

        for _, row in averages.iterrows():
            ax.annotate(
                row["parser"],
                (
                    row["average_runtime"],
                    row["average_score"],
                ),
                xytext=(6, 6),
                textcoords="offset points",
                fontsize=9,
            )

        ax.set_title(
            f"Full-Dataset Runtime vs. {metric}\n"
            f"Six Fast Parsers, {len(datasets)} Common Datasets"
        )
        ax.set_xlabel("Average Parser Runtime (seconds)")
        ax.set_ylabel(f"Average {metric} Score")
        ax.set_ylim(-0.05, 1.05)

        ax.grid(alpha=0.3)
        ax.set_axisbelow(True)

        fig.tight_layout()

        save_figure(
            fig,
            output_directory,
            f"runtime_vs_{metric.lower()}.png",
        )
