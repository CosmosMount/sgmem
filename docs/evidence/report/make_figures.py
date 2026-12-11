"""Render the four report PDFs from the adjacent verified figure data."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import NullLocator, PercentFormatter, ScalarFormatter


REPORT = Path(__file__).resolve().parent
WIDTH = 5.5
SLATE = "#64748B"
TEAL = "#0F766E"
AMBER = "#D97706"
NAVY = "#1E293B"
GRAY = "#CDD5DE"
GRID = "#E2E8F0"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.labelcolor": NAVY,
    "axes.edgecolor": SLATE,
    "axes.linewidth": 0.55,
    "axes.axisbelow": True,
    "text.color": NAVY,
    "xtick.color": NAVY,
    "ytick.color": NAVY,
    "pdf.fonttype": 42,
})


def axes_at(fig, left, bottom, width, height):
    page_height = fig.get_figheight()
    return fig.add_axes([left / WIDTH, bottom / page_height, width / WIDTH, height / page_height])


def page_text(fig, x, y, label, **kwargs):
    fig.text(x / WIDTH, y / fig.get_figheight(), label, va="center", **kwargs)


def panel_heading(fig, x, text):
    page_text(fig, x, fig.get_figheight() - 0.10, text, fontsize=9, weight="bold")


def bar_axes(ax, labels, ticks):
    ax.set_ylim(len(labels) - 0.48, -0.52)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xticks(ticks)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.tick_params(axis="x", width=0.55, length=2, pad=3)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.55)


def save(fig, name):
    fig.savefig(REPORT / "fig" / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def failure_taxonomy(data):
    fig = plt.figure(figsize=(WIDTH, 2.2))
    panel_heading(fig, 0.06, "Primary failure labels")
    panel_heading(fig, 3.03, "Failure stages")
    labels, counts = zip(*data["primary_failures"])
    total = data["failure_sample_n"]
    structural = sum(counts[:6])
    page_text(fig, 0.21, 1.90, f"Structural: {structural}/{total} ({structural / total:.1%})", color=TEAL)

    left = axes_at(fig, 1.71, 0.27, 1.11, 1.52)
    bar_axes(left, [""] * len(labels), [0, 5, 10])
    left.set_xlim(0, 12.5)
    left.barh(range(len(labels)), counts, height=0.63, color=[TEAL] * 6 + [SLATE, AMBER, GRAY])
    for i, (label, count) in enumerate(zip(labels, counts)):
        left.text(-1.34, i, label, transform=left.get_yaxis_transform(),
                  va="center", color=TEAL if i < 6 else NAVY)
        left.annotate(str(count), (count, i), xytext=(3, 0), textcoords="offset points", va="center")
    # The bracket encompasses only F1–F6, including the zero-count label.
    left.plot([-1.39, -1.44, -1.44, -1.39], [-0.41, -0.41, 5.42, 5.42],
              transform=left.get_yaxis_transform(), clip_on=False, color=TEAL, linewidth=0.9)

    right = axes_at(fig, 3.75, 0.27, 1.66, 1.52)
    stages, stage_counts = zip(*data["failure_stages"])
    bar_axes(right, stages, [0, 5, 10, 15])
    right.set_xlim(0, 22.5)
    right.barh(range(len(stages)), stage_counts, height=0.52, color=[TEAL, AMBER, SLATE, GRAY])
    for i, count in enumerate(stage_counts):
        right.annotate(f"{count} ({count / total:.1%})", (count, i), xytext=(3, 0),
                       textcoords="offset points", va="center")
    save(fig, "failure_taxonomy")


def groupmem_architecture():
    fig = plt.figure(figsize=(WIDTH, 2.2))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(0, 2.2))
    ax.set_axis_off()
    for x, right, title in [
        (0.04, 1.14, "Input"), (1.36, 3.43, "Interchangeable paths"), (3.74, 5.46, "Shared contract"),
    ]:
        ax.text(x, 2.10, title, fontsize=9, weight="bold", va="center")
        ax.plot([x, right], [2.00, 2.00], color=GRID, linewidth=0.9)

    def box(x, y, width, height, *, fill="#F8FAFC", edge=GRAY):
        ax.add_patch(FancyBboxPatch(
            (x, y), width, height, boxstyle="round,pad=0.01,rounding_size=0.055",
            facecolor=fill, edgecolor=edge, linewidth=0.7,
        ))

    def center(x, y, label, **kwargs):
        ax.text(x, y, label, ha="center", va="center", **kwargs)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch(
            (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7,
            linewidth=0.85, shrinkA=0, shrinkB=0, color=SLATE,
        ))

    box(0.04, 1.15, 1.07, 0.74)
    center(0.575, 1.75, "Domain corpus", weight="bold")
    center(0.575, 1.47, "30k normalized\nmessages with\npublic metadata")
    box(0.04, 0.29, 1.07, 0.70)
    center(0.575, 0.85, "Public query", weight="bold")
    center(0.575, 0.58, "question\nasking_user_id\n(optional)")

    box(1.36, 1.13, 2.07, 0.76)
    center(2.395, 1.77, "Online paths", weight="bold")
    center(2.395, 1.60, "BM25 · E5-Dense · Bounded Reply")
    center(2.395, 1.40, "Hybrid + Scoped Meta Branch", weight="bold", color=TEAL)
    center(2.395, 1.24, "Pool-Expanding RRF ($k=60$)", color=TEAL)

    box(1.36, 0.06, 2.07, 1.00)
    center(2.395, 0.96, "Offline memory paths", weight="bold")
    center(1.89, 0.745, "Dense X\n(Propositions)", linespacing=1.04)
    center(2.90, 0.745, "RAPTOR\n(Summary Tree)", linespacing=1.04)
    center(1.89, 0.495, "LightMem\n(Sleep LTM)", linespacing=1.04)
    center(2.90, 0.495, "HippoRAG 2\n(PPR Graph)", linespacing=1.04)
    arrow(2.395, 0.407, 2.395, 0.329)
    center(2.395, 0.19, "Source Projection (Top-50)\n+ Fixed-Pool Meta Rerank",
           weight="bold", color=TEAL, linespacing=1.04)

    # Both inputs feed either retrieval path, and both paths feed the same QA contract.
    ax.plot([1.12, 1.22, 1.22, 1.12], [1.52, 1.52, 0.64, 0.64], color=SLATE, linewidth=0.85)
    arrow(1.22, 1.52, 1.35, 1.52)
    arrow(1.22, 0.64, 1.35, 0.64)
    ax.plot([3.44, 3.58, 3.58], [0.19, 0.19, 1.66], color=SLATE, linewidth=0.85)
    ax.plot([3.44, 3.58], [1.66, 1.66], color=SLATE, linewidth=0.85)
    arrow(3.58, 1.66, 3.73, 1.66)

    box(3.74, 1.27, 1.72, 0.62, fill="#F0F8F7", edge=TEAL)
    center(4.60, 1.74, "Top-10 unique\nsource messages", weight="bold")
    center(4.60, 1.43, "[user / channel /\ntimestamp / …]", linespacing=1.04)
    arrow(4.38, 1.26, 4.38, 1.13)
    box(3.74, 0.67, 1.28, 0.45)
    center(4.38, 0.895, "Qwen3-8B Answer\n512 tokens")
    arrow(4.38, 0.66, 4.38, 0.56)
    box(3.74, 0.10, 1.28, 0.45)
    center(4.38, 0.325, "Qwen3-8B Judge\n256 tokens")
    center(5.28, 0.42, "Gold\nanswer")
    arrow(5.41, 0.23, 5.03, 0.23)
    save(fig, "groupmem_architecture")


def test_results_and_churn(data):
    fig = plt.figure(figsize=(WIDTH, 2.6))
    panel_heading(fig, 0.06, f"Held-out test accuracy ($n={data['test_n']}$)")
    panel_heading(fig, 2.92, "Hybrid-meta vs. Hybrid")

    left = axes_at(fig, 1.15, 0.40, 1.63, 1.89)
    labels, correct, metadata = zip(*data["test_accuracy"])
    values = [100 * count / data["test_n"] for count in correct]
    bar_axes(left, labels, [0, 10, 20, 30, 40])
    left.set_xlim(0, 40)
    left.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    left.barh(range(len(labels)), values, height=0.72,
              color=[TEAL if is_meta else SLATE for is_meta in metadata])
    for i, (value, count) in enumerate(zip(values, correct)):
        left.annotate(f"{value:.2f}% ({count})", (value, i), xytext=(-4, 0),
                      textcoords="offset points", ha="right", va="center", color="white")

    right = axes_at(fig, 3.67, 0.40, 1.43, 1.89)
    categories, gains, losses = zip(*data["test_churn"])
    bar_axes(right, categories, [-10, 0, 10])
    right.set_xlim(-12.8, 14.2)
    rows = range(len(categories))
    right.barh(rows, gains, height=0.61, color=TEAL)
    right.barh(rows, [-loss for loss in losses], height=0.61, color=AMBER)
    right.axvline(0, color=SLATE, linewidth=0.65)
    page_text(fig, 5.31, 2.36, "Net Δ", ha="center", weight="bold")
    for i, (gain, loss) in enumerate(zip(gains, losses)):
        right.annotate(f"+{gain}", (gain, i), xytext=(2, 0),
                       textcoords="offset points", va="center", color=TEAL)
        right.annotate(f"−{loss}", (-loss, i), xytext=(-2, 0),
                       textcoords="offset points", ha="right", va="center", color=NAVY)
        net = f"{gain - loss:+d}".replace("-", "−")
        right.text(1.15, i, net, transform=right.get_yaxis_transform(),
                   ha="center", va="center", weight="bold")
    page_text(fig, 3.87, 0.08, "Losses", ha="center", weight="bold", color=NAVY)
    page_text(fig, 4.93, 0.08, "Gains", ha="center", weight="bold", color=TEAL)
    page_text(fig, 4.41, 0.08, "Questions", ha="center")
    fig.add_artist(plt.Line2D([3.55 / WIDTH, 3.62 / WIDTH], [0.08 / 2.6] * 2,
                              transform=fig.transFigure, color=AMBER, linewidth=3))
    save(fig, "test_results_and_churn")


def quality_vs_cost(data):
    fig = plt.figure(figsize=(WIDTH, 2.3))
    panel_heading(fig, 0.06, "Quality and recorded compute")
    panel_heading(fig, 2.98, f"{data['total_gpu_hours']:.2f} GPU-h by phase")

    left = axes_at(fig, 0.49, 0.54, 2.25, 1.45)
    left.set_xscale("log")
    left.set_xlim(1.25, 47)
    left.set_ylim(26, 37.6)
    left.set_xticks([2, 5, 10, 30])
    left.xaxis.set_major_formatter(ScalarFormatter())
    left.xaxis.set_minor_locator(NullLocator())
    left.set_yticks([26, 28, 30, 32, 34, 36])
    left.set_ylabel("Held-out test accuracy (%)", labelpad=1)
    left.set_xlabel("Recorded GPU-h (log scale)", labelpad=1)
    left.tick_params(length=2, width=0.55, pad=2)
    left.spines[["top", "right"]].set_visible(False)
    left.grid(axis="y", color=GRID, linewidth=0.55)
    left.axvspan(1.25, 3.65, color="#EEF7F6", zorder=0)
    left.axvspan(6, 47, color="#FAF3E9", zorder=0)
    left.text(0.025, 0.96, "Online paths", transform=left.transAxes, va="top")
    left.text(0.98, 0.96, "Offline LLM builders", transform=left.transAxes, ha="right", va="top")
    correct = {label: (count, meta) for label, count, meta in data["test_accuracy"]}
    offsets = {
        "BM25": (-11, 7, "left", "bottom"),
        "E5 Dense": (7, -1, "left", "center"),
        "Hybrid-meta": (27, 2, "left", "bottom"),
        "Dense X+meta": (-2, -7, "center", "top"),
        "HippoRAG 2+meta": (11, 2, "right", "bottom"),
    }
    for label, hours, scope in data["quality_cost_points"]:
        count, meta = correct[label]
        accuracy = 100 * count / data["test_n"]
        left.scatter(hours, accuracy, s=25, c=TEAL if meta else SLATE,
                     marker="s" if scope == "full family" else "o",
                     edgecolors="white", linewidths=0.65, zorder=3)
        x, y, ha, va = offsets[label]
        leader = {"arrowstyle": "-", "color": SLATE, "linewidth": 0.6} if label == "Hybrid-meta" else None
        left.annotate(f"{label} · {hours:.2f}\n{scope}", (hours, accuracy), xytext=(x, y),
                      textcoords="offset points", ha=ha, va=va, linespacing=1.06, arrowprops=leader)
    dev_labels = " · ".join(f"{label} {accuracy:.2%}" for label, accuracy in data["dev_only_meta_accuracy"])
    page_text(fig, 0.06, 0.205, "Dev-only accuracy (+meta)", weight="bold")
    page_text(fig, 0.06, 0.07, dev_labels)

    right = axes_at(fig, 3.83, 0.54, 1.57, 1.45)
    phases, hours = zip(*data["phase_hours"])
    phases = list(phases)
    phases[0] = phases[0].replace("build / ", "build /\n")
    phases[1] = phases[1].replace(" & ", " &\n")
    bar_axes(right, phases, [0, 25, 50, 75])
    right.set_xlim(0, 76)
    right.set_xlabel("GPU-hours", labelpad=1)
    right.tick_params(axis="x", pad=2)
    right.barh(range(len(phases)), hours, height=0.58, color=[AMBER, SLATE, TEAL, NAVY, GRAY])
    right.axvline(50, color=NAVY, linestyle=(0, (3, 2)), linewidth=0.9)
    for i, value in enumerate(hours):
        x_offset = -3 if i == 0 else 3
        right.annotate(f"{value:.2f}", (value, i), xytext=(x_offset, 0),
                       textcoords="offset points", ha="right" if i == 0 else "left", va="center")
    page_text(fig, 3.03, 0.205, "Dashed line marks 50 GPU-h.")
    page_text(fig, 3.03, 0.07, "Compute scopes differ across points.")
    save(fig, "quality_vs_cost")


def main():
    data = json.loads((REPORT / "figure_data.json").read_text(encoding="utf-8"))
    (REPORT / "fig").mkdir(exist_ok=True)
    failure_taxonomy(data)
    groupmem_architecture()
    test_results_and_churn(data)
    quality_vs_cost(data)


if __name__ == "__main__":
    main()
