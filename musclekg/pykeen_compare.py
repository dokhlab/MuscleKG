from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence

import matplotlib.font_manager as fm
from cycler import cycler
import matplotlib.pyplot as plt
import numpy as np

try:
    from musclekg.colors import SERIES, PRIMARY, ACCENT, node_color
except ImportError:                                   # imported as a top-level module with musclekg/ on sys.path
    from colors import SERIES, PRIMARY, ACCENT, node_color
import pandas as pd
from IPython.display import display

__all__ = [
    "configure_plot_style",
    "discover_runs",
    "load_results_batch",
    "build_metrics_table",
    "rank_all_models",
    "plot_training_loss",
    "plot_link_prediction",
    "plot_entity_distribution",
    "compare_runs",
    "compare_runs_in_memory",
]

REALISTIC_METRIC_KEYS = {
    "MRR": "inverse_harmonic_mean_rank",
    "Hits@1": "hits_at_1",
    "Hits@3": "hits_at_3",
    "Hits@5": "hits_at_5",
    "Hits@10": "hits_at_10",
}


# ─────────────────────────────── Plot styling ───────────────────────────────


def configure_plot_style(font_dir: Path = Path.home() / ".fonts") -> None:
    for f in sorted(font_dir.glob("Roboto*.ttf")):
        fm.fontManager.addfont(str(f))
    plt.rcParams.update(
        {
            "figure.dpi": 100,
            "savefig.dpi": 600,
            "font.family": ["Roboto", "DejaVu Sans"],   # DejaVu Sans if Roboto is not installed
            "font.size": 12,
            "axes.labelsize": 14,
            "axes.titlesize": 14,
            "axes.linewidth": 0.8,
            "legend.fontsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "grid.color": "#cccccc",
            "grid.linewidth": 0.6,
            "axes.prop_cycle": cycler(color=SERIES),   # shared palette (musclekg/colors.py)
        }
    )


# ─────────────────────────────── Data loading ───────────────────────────────


def discover_runs(out_dir: Path) -> list[str]:
    return sorted(
        p.name
        for p in out_dir.iterdir()
        if p.is_dir() and not p.name.startswith(".") and (p / "results.json").exists()
    )


def load_results_batch(out_dir: Path, runs: Sequence[str]) -> dict[str, Optional[dict]]:
    results: dict[str, Optional[dict]] = {}
    for run in runs:
        path = out_dir / run / "results.json"
        try:
            with open(path, encoding="utf-8") as f:
                results[run] = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            print(f"  skipping {run!r}: {e}")
            results[run] = None
    return results


def build_metrics_table(results: dict[str, Optional[dict]]) -> pd.DataFrame:
    rows = []
    for run, d in results.items():
        if d is None:
            continue
        realistic = d["metrics"]["both"]["realistic"]
        row = {"Run": run}
        row.update({label: realistic[key] for label, key in REALISTIC_METRIC_KEYS.items()})
        rows.append(row)
    return pd.DataFrame(rows)


def rank_all_models(
    out_dir: Path, *, top_n: int = 10, save_csv: bool = False
) -> tuple[pd.DataFrame, list[str]]:
    all_runs = discover_runs(out_dir)
    print(f"Found {len(all_runs)} model runs in {out_dir}")
    results = load_results_batch(out_dir, all_runs)
    full_df = build_metrics_table(results).sort_values("MRR", ascending=False).reset_index(drop=True)
    if save_csv:
        csv_path = out_dir / "compareMetrics.csv"
        full_df.to_csv(csv_path, index=False)
        print(f"Saved {csv_path}")
    top_runs = full_df["Run"].head(top_n).tolist()
    return full_df, top_runs


# ─────────────────────────────────── Plots ───────────────────────────────────


def plot_training_loss(ax, results: dict[str, Optional[dict]], runs: Sequence[str], colors) -> None:
    for run, color in zip(runs, colors):
        d = results.get(run)
        if d is None or "losses" not in d:
            continue
        ax.plot(d["losses"], color=color, lw=1.5, label=run)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss", loc="center")
    ax.grid(axis="both", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right", frameon=False)


def plot_link_prediction(
    ax, mrr_df: pd.DataFrame, *, mrr_color: str = ACCENT, hits_color: str = PRIMARY
) -> None:
    x = np.arange(len(mrr_df))
    w = 0.36
    ax.bar(x - w / 2, mrr_df["MRR"], w, label="MRR", color=mrr_color, edgecolor="black", lw=0.1)
    ax.bar(x + w / 2, mrr_df["Hits@10"], w, label="Hits@10", color=hits_color, edgecolor="black", lw=0.1)

    max_val = mrr_df[["MRR", "Hits@10"]].to_numpy().max()
    pad = max_val * 0.02
    for xi, (mrr_val, hits_val) in enumerate(zip(mrr_df["MRR"], mrr_df["Hits@10"])):
        ax.text(xi - w / 2, mrr_val + pad, f"{mrr_val:.2f}", ha="center", va="bottom", fontsize=9)
        ax.text(xi + w / 2, hits_val + pad, f"{hits_val:.2f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(mrr_df["Run"], rotation=15, ha="right")
    ax.set_ylabel("Score")
    ax.set_ylim(0, max_val * 1.18)
    ax.set_title("Link Prediction", loc="center")
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right", frameon=False)


def plot_entity_distribution(out_dir: Path, runs: Sequence[str]) -> Optional[pd.DataFrame]:
    type_series = []
    for run in runs:
        csv_path = out_dir / run / "subsetNodeCount.csv"
        if csv_path.exists():
            type_series.append(pd.read_csv(csv_path).set_index("node_type")["count"].rename(run))
    if not type_series:
        return None

    stacked = pd.concat(type_series, axis=1).fillna(0).astype(int)
    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    stacked.T.plot(kind="bar", stacked=True, ax=ax, color=[node_color(t) for t in stacked.index])
    ax.set_ylabel("Entity Count")
    ax.set_title("Entity Type Distribution per Run", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(title="Node Type", bbox_to_anchor=(1.02, 1), frameon=False)
    plt.xticks(rotation=30, ha="right")
    plt.show()
    return stacked


# ─────────────────────────────── Orchestration ───────────────────────────────


def compare_runs(
    out_dir: Path,
    runs: Sequence[str],
    *,
    save: bool = False,
    graph: str = "modelComp",
    show_entity_dist: bool = True,
) -> pd.DataFrame:
    results = load_results_batch(out_dir, runs)
    mrr_df = build_metrics_table(results)
    runs = list(mrr_df["Run"])  # drop any runs that failed to load, keep given order

    colors = [SERIES[i % len(SERIES)] for i in range(len(runs))]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    plot_training_loss(ax1, results, runs, colors)
    plot_link_prediction(ax2, mrr_df)

    if save:
        base = out_dir / f"{graph}LossBars"
        fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
        fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
        fig.savefig(base.with_suffix(".png"), dpi=600, bbox_inches="tight")
        print(f"Saved {base}.{{pdf,svg,png}}")

    plt.show()
    display(mrr_df.round(4))

    if show_entity_dist:
        plot_entity_distribution(out_dir, runs)

    return mrr_df


def compare_runs_in_memory(
    tables: dict[str, pd.DataFrame],
    results: dict,
    runs: Optional[Sequence[str]] = None,
    *,
    save: bool = False,
    out_dir: Optional[Path] = None,
    graph: str = "modelComp",
    sort_by_mrr: bool = True,
) -> pd.DataFrame:
    if runs is None:
        runs = list(tables.keys())

    rows = []
    for run in runs:
        if run not in tables:
            print(f"  skipping {run!r}: no metrics table")
            continue
        metric_dict = dict(zip(tables[run]["Metric"], tables[run]["Value"]))
        rows.append({"Run": run, **{label: metric_dict.get(label) for label in REALISTIC_METRIC_KEYS}})
    mrr_df = pd.DataFrame(rows)
    if sort_by_mrr and not mrr_df.empty:
        mrr_df = mrr_df.sort_values("MRR", ascending=False).reset_index(drop=True)
    runs = list(mrr_df["Run"])  # drop anything skipped, apply sort order

    # plot_training_loss() only ever looks at a "losses" key per run -- a thin dict
    # shim lets it work unchanged whether the source was a results.json or an
    # in-memory PipelineResult object.
    loss_shim = {run: {"losses": getattr(results.get(run), "losses", None)} for run in runs}

    colors = [SERIES[i % len(SERIES)] for i in range(len(runs))]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    plot_training_loss(ax1, loss_shim, runs, colors)
    plot_link_prediction(ax2, mrr_df)

    if save:
        if out_dir is None:
            raise ValueError("save=True requires out_dir")
        base = out_dir / f"{graph}LossBars"
        fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
        fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
        fig.savefig(base.with_suffix(".png"), dpi=600, bbox_inches="tight")
        print(f"Saved {base}.{{pdf,svg,png}}")

    plt.show()
    display(mrr_df.round(4))

    return mrr_df