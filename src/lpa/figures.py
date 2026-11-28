"""The three figures the report is built around."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

plt.rcParams.update({"figure.dpi": 160, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 9})

ORDER = ["en", "bn", "zh", "ar", "bn-en"]
COLORS = {"en": "#4c72b0", "bn": "#dd8452", "zh": "#55a868", "ar": "#c44e52", "bn-en": "#8172b3"}


def parity_bars(summary: pd.DataFrame, out: Path) -> Path:
    table = summary.set_index("language").loc[[l for l in ORDER if l in set(summary["language"])]]
    x = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for i, (metric, lo, hi, colour) in enumerate((
            ("tool_accuracy", "tool_lo", "tool_hi", "#4c72b0"),
            ("arg_accuracy", "arg_lo", "arg_hi", "#dd8452"))):
        offset = (i - 0.5) * 0.36
        ax.bar(x + offset, table[metric], 0.36, color=colour,
               label=metric.replace("_", " "))
        ax.errorbar(x + offset, table[metric],
                    yerr=[table[metric] - table[lo], table[hi] - table[metric]],
                    fmt="none", ecolor="black", lw=0.9, capsize=2)
    ax.set_xticks(x, table.index)
    ax.set_ylim(0, 1)
    ax.set_ylabel("accuracy (95% Wilson interval)")
    ax.set_title("Tool and argument accuracy by language")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def error_heatmap(samples: pd.DataFrame, out: Path) -> Path:
    categories = [c for c in ("wrong_tool", "hallucinated_value", "dropped_argument", "unit_or_format",
                              "entity_error", "over_clarification", "unsafe_default", "no_call")
                  if c in set(samples["error"])]
    counts = samples.groupby(["language", "error"]).size().unstack(fill_value=0)
    totals = samples.groupby("language").size()
    # share of *all samples in that language* that ended in this category
    pivot = counts.div(totals, axis=0).reindex(
        index=[l for l in ORDER if l in set(samples["language"])], columns=categories).fillna(0)
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    image = ax.imshow(pivot.to_numpy(), cmap="Reds", aspect="auto", vmin=0,
                      vmax=max(1e-6, pivot.to_numpy().max()))
    ax.set_xticks(range(len(pivot.columns)), [c.replace("_", " ") for c in pivot.columns],
                  rotation=35, ha="right", fontsize=7)
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            value = pivot.iat[i, j]
            if value > 0:
                ax.text(j, i, f"{value:.0%}", ha="center", va="center", fontsize=7,
                        color="white" if value > pivot.to_numpy().max() / 2 else "black")
    ax.set_title("Failure composition by language")
    fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def tokens_vs_correct(frame: pd.DataFrame, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    for lang in [l for l in ORDER if l in set(frame["language"])]:
        block = frame[frame["language"] == lang]
        x = block["prompt_tokens"].to_numpy(float)
        y = block["correct"].to_numpy(float)
        if len(set(x)) < 3:
            continue
        ax.scatter(x, y, s=9, alpha=0.45, color=COLORS[lang], label=lang)
        fit = stats.linregress(x, y)
        grid = np.linspace(x.min(), x.max(), 50)
        ax.plot(grid, fit.intercept + fit.slope * grid, color=COLORS[lang], lw=1.2)
    ax.set_xlabel("prompt tokens per request")
    ax.set_ylabel("per-scenario accuracy")
    ax.set_title("Accuracy against prompt length")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def alignment_vs_gap(summary: pd.DataFrame, geometry: dict, out: Path) -> Path:
    gaps = summary.set_index("language")["tool_accuracy"]
    best = gaps.max()
    align = geometry["mean_alignment"]
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    xs, ys, labels = [], [], []
    for lang in gaps.index:
        if lang not in align or lang == "en":
            continue
        xs.append(align[lang])
        ys.append(best - gaps[lang])
        labels.append(lang)
    ax.scatter(xs, ys, s=42, color="#4c72b0")
    for x, y, label in zip(xs, ys, labels):
        ax.annotate(label, (x, y), textcoords="offset points", xytext=(5, 4), fontsize=8)
    if len(xs) >= 2:
        r, p = stats.pearsonr(xs, ys)
        coefficients = np.polyfit(xs, ys, 1)
        grid = np.linspace(min(xs), max(xs), 50)
        ax.plot(grid, np.polyval(coefficients, grid), "--", color="grey", lw=1,
                label=f"r = {r:.2f}, p = {p:.2f}")
        ax.legend(frameon=False, fontsize=8)
    ax.set_xlabel("mean cosine similarity of intent to English")
    ax.set_ylabel("accuracy drop versus best language")
    ax.set_title("Does representation distance predict the gap?")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def build_all(results: Path, figures: Path) -> list[Path]:
    summary = pd.DataFrame(json.loads((results / "summary.json").read_text(encoding="utf-8"))["summary"])
    samples = pd.read_csv(results / "samples.csv")
    from .run import aggregate

    frame = aggregate(samples)
    made = [parity_bars(summary, figures / "fig1_parity.png"),
            error_heatmap(samples, figures / "fig2_errors.png"),
            tokens_vs_correct(frame, figures / "fig3_tokens.png")]
    geometry_path = results / "geometry.json"
    if geometry_path.exists():
        made.append(alignment_vs_gap(summary,
                                     json.loads(geometry_path.read_text(encoding="utf-8")),
                                     figures / "fig4_alignment.png"))
    return made


if __name__ == "__main__":
    for path in build_all(Path("results"), Path("figures")):
        print("wrote", path)
