"""Draw the two panels of Figure 2 in the manuscript's original layout."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA, FIGURES = ROOT / "data", ROOT / "output"
SEEDS = (42, 215, 3407)
MODELS = {
    "Vinas-BERT": ("Vinas-BERT", "#5D4A91"),
    "Mistral-DNA-138M": ("Mistral-DNA 138M", "#A9B4C2"),
    "Mistral-DNA-422M": ("Mistral-DNA 422M", "#7293CC"),
    "ViraLM": ("ViraLM", "#91C879"),
    "DNABERT-2-117M": ("DNABERT-2", "#E4B334"),
    "VirusT5": ("VirusT5", "#93A7C7"),
}
TASKS = {
    "source_group": ("CDS source", 30000),
    "genome_type": ("DNA vs RNA", 9985),
    "host_group": ("Host group", 1998),
    "hiv_type": ("HIV-1 vs HIV-2", 602),
    "sars_cov2_lineage": ("SARS-CoV-2\nlineage", 1738),
    "hiv_env_source": ("HIV env\nbrain vs plasma", 2285),
}
INK = "#26324A"
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "VinasFigure2",
    "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False,
})


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def read_results():
    seeds = defaultdict(dict)
    for row in read_rows(DATA / "figure2_splits.csv"):
        key = row["task"], row["model"]
        seed = int(row["seed"])
        if seed in seeds[key]:
            raise ValueError(f"Duplicate seed for {key}: {seed}")
        seeds[key][seed] = float(row["accuracy"])
        n_scored, n_correct = int(row["n_scored"]), int(row["n_correct"])
        if abs(n_correct / n_scored - seeds[key][seed]) > 1e-12:
            raise ValueError(f"Accuracy and counts disagree: {key}, {seed}")
        if n_scored != TASKS[key[0]][1]:
            raise ValueError(f"Unexpected number of scored records: {key}")
    expected = {(task, model) for task in TASKS for model in MODELS}
    summary = read_rows(DATA / "figure2_summary.csv")
    if len(summary) != len(expected) or {(r["task"], r["model"]) for r in summary} != expected:
        raise ValueError("Expected six tasks and six unique encoder summaries per task")
    if set(seeds) != expected:
        raise ValueError("Unexpected seed-level task/model records")
    stats = {}
    for row in summary:
        key = row["task"], row["model"]
        if set(seeds[key]) != set(SEEDS):
            raise ValueError(f"Missing or unexpected seeds for {key}")
        values = list(seeds[key].values())
        m, s = mean(values), stdev(values)
        for computed, field in [(m, "accuracy_mean"), (s, "accuracy_sample_sd")]:
            if abs(computed - float(row[field])) > 0.50001e-6:
                raise ValueError(f"Seed-level {field} and paper summary disagree: {key}")
        stats[key] = m, s
    return stats


def draw_figure(stats):
    fig = plt.figure(figsize=(7.2, 4.8), facecolor="white")
    task_labels = [entry[0] for entry in TASKS.values()]
    model_labels = [entry[0] for entry in MODELS.values()]
    colors = [entry[1] for entry in MODELS.values()]
    values = np.array([[stats[task, model][0] for task in TASKS] for model in MODELS])
    errors = np.array([[stats[task, model][1] for task in TASKS] for model in MODELS])

    fig.text(.015, .94, "a", fontsize=9, fontweight="bold", va="center")
    fig.text(.045, .94, "Sequence annotation", fontsize=8, va="center")
    bars = fig.add_axes([.085, .48, .87, .36])
    centers = np.arange(len(TASKS))
    width = .125
    for index, color in enumerate(colors):
        x = centers + (index - 2.5) * width
        bars.bar(x, values[index], width=width, color=color, edgecolor=INK, linewidth=.25, zorder=2)
        bars.errorbar(x, values[index], yerr=errors[index], fmt="none", ecolor=INK,
                      elinewidth=.45, capsize=1, zorder=3)
    bars.set_ylim(0, 1)
    bars.set_yticks([0, .25, .5, .75, 1])
    bars.set_ylabel("Accuracy", fontsize=7)
    bars.set_xticks(centers, task_labels, fontsize=6.6)
    bars.tick_params(axis="y", labelsize=6.4, length=2)
    bars.tick_params(axis="x", length=0, pad=3)
    # Matplotlib fills its three legend columns from top to bottom.
    legend_order = [0, 3, 1, 4, 2, 5]
    fig.legend([Patch(facecolor=colors[i], edgecolor="none") for i in legend_order],
               [model_labels[i] for i in legend_order], ncol=3, loc="center",
               bbox_to_anchor=(.53, .885), frameon=False, fontsize=6.2,
               handlelength=.8, columnspacing=1.2, handletextpad=.35)

    fig.text(.015, .355, "b", fontsize=9, fontweight="bold", va="center")
    fig.text(.045, .355, "Accuracy across models and tasks", fontsize=8, va="center")
    heat = fig.add_axes([.18, .095, .70, .22])
    cmap = LinearSegmentedColormap.from_list(
        "vinas_accuracy", ["#EAF1F7", "#AAC8DE", "#7293CC", "#5D4A91"]
    )
    norm = Normalize(.3, 1.0)
    grid = heat.pcolormesh(np.arange(7) - .5, np.arange(7) - .5, values,
                           cmap=cmap, norm=norm, edgecolors="none")
    heat.set(xlim=(-.5, 5.5), ylim=(5.5, -.5))
    for row, row_values in enumerate(values):
        for col, value in enumerate(row_values):
            heat.text(col, row, f"{value:.4f}", ha="center", va="center", fontsize=6.0,
                      color="white" if norm(value) >= .70 else INK)
    heat.set_yticks(range(6), model_labels, fontsize=6.4)
    heat.set_xticks(range(6), task_labels, fontsize=6.0)
    heat.tick_params(length=0, pad=3)
    for spine in heat.spines.values():
        spine.set_visible(False)
    for boundary in np.arange(.5, 5.5, 1):
        heat.axvline(boundary, color="white", lw=.6)
        heat.axhline(boundary, color="white", lw=.6)
    color_axis = fig.add_axes([.895, .095, .009, .22])
    scale = fig.colorbar(grid, cax=color_axis, ticks=[.3, .5, .7, .9, 1.0])
    scale.solids.set_rasterized(False)
    scale.solids.set_edgecolor("face")
    scale.ax.tick_params(labelsize=5.8, length=1.5, pad=1)
    scale.set_label("Accuracy", fontsize=6.4, labelpad=2)
    return fig


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    figure = draw_figure(read_results())
    for extension in ("pdf", "svg", "png", "tiff"):
        options = {"dpi": 600, "facecolor": "white"}
        if extension == "tiff":
            options["pil_kwargs"] = {"compression": "tiff_lzw"}
        figure.savefig(FIGURES / f"Figure2.{extension}", **options)
    plt.close(figure)
