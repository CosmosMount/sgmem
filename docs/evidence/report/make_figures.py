"""Render four vector figures from the adjacent report evidence snapshot."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.ticker import NullLocator, PercentFormatter, ScalarFormatter


REPORT = Path(__file__).resolve().parent
WIDTH = 5.5
BLUE = "#0B6FA4"
MINT = "#1B9E77"
ORANGE = "#D96B27"
RED = "#B91C1C"
SLATE = "#64748B"
LIGHT = "#CBD5E1"
DARK_SLATE = "#334155"
BASE = "#94A3B8"
NAVY = "#1E293B"
SECONDARY = "#475569"
GRID = "#E2E8F0"
BLUE_BG = "#F4F8FB"
ORANGE_BG = "#FDF6F0"
GRAY_BG = "#F8FAFC"
MINT_BG = "#F0FAF7"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.4,
    "axes.labelcolor": NAVY,
    "axes.edgecolor": SECONDARY,
    "axes.linewidth": 0.75,
    "axes.axisbelow": True,
    "text.color": NAVY,
    "xtick.color": SECONDARY,
    "ytick.color": NAVY,
    "pdf.fonttype": 42,
})


def axes_at(fig, left, bottom, width, height):
    page_height = fig.get_figheight()
    return fig.add_axes([left / WIDTH, bottom / page_height, width / WIDTH, height / page_height])


def canvas(fig):
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(0, fig.get_figheight()))
    ax.set_axis_off()
    return ax


def card(ax, x, y, width, height, *, fill="white", edge=LIGHT, radius=0.055):
    ax.add_patch(FancyBboxPatch(
        (x, y), width, height, boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=fill, edgecolor=edge, linewidth=0.75,
    ))


def text(ax, x, y, label, **style):
    ax.text(x, y, label, va="center", **style)


def heading(ax, x, y, label):
    text(ax, x, y, label, fontsize=8.5, weight="bold")


def arrow(ax, start, end, *, color=SLATE, dashed=False):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=6, linewidth=0.75,
        shrinkA=0, shrinkB=0, color=color, linestyle="--" if dashed else "-",
    ))


def bar_axes(ax, labels, ticks, limits):
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xticks(ticks)
    ax.set_xlim(*limits)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.tick_params(axis="x", width=0.75, length=2, pad=2)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.5, zorder=0)


def save(fig, name):
    fig.savefig(REPORT / "fig" / f"{name}.pdf", dpi=300, metadata={"CreationDate": None})
    plt.close(fig)


def failure_audit(data):
    fig = plt.figure(figsize=(WIDTH, 1.90))
    frame = canvas(fig)
    total = data["failure_sample_n"]
    heading(frame, 0.04, 1.81, f"(a) Primary Failure Taxonomy (n={total})")
    heading(frame, 3.21, 1.81, "(b) Failure Stages & Reply Ceiling")

    labels, counts = zip(*data["primary_failures"])
    structural = sum(counts[:6])
    text(frame, 0.16, 1.61, f"Structural F1–F6: {structural}/{total} ({structural / total:.1%})",
         color=BLUE, weight="bold")
    left = axes_at(fig, 1.52, 0.205, 1.61, 1.30)
    bar_axes(left, [""] * len(labels), [0, 5, 10], (0, 17))
    left.barh(range(len(labels)), counts, height=0.65, color=[BLUE] * 6 + [SLATE, ORANGE, LIGHT])
    for row, (label, count) in enumerate(zip(labels, counts)):
        left.text((0.16 - 1.52) / 1.61, row, label, transform=left.get_yaxis_transform(),
                  va="center", color=BLUE if row < 6 else NAVY)
        left.annotate(f"{count} ({count / total:.1%})", (count, row), xytext=(3, 0),
                      textcoords="offset points", va="center")
    # Bracket the first six rows, independent of their bar lengths.
    left.plot([-0.884, -0.906, -0.906, -0.884], [-0.42, -0.42, 5.42, 5.42],
              transform=left.get_yaxis_transform(), clip_on=False, color=BLUE, linewidth=0.65)

    colors = [BLUE, ORANGE, SLATE, LIGHT]
    stage_left, stage_width = 3.21, 2.24
    position = stage_left
    for i, ((label, count), color) in enumerate(zip(data["failure_stages"], colors)):
        column, row = divmod(i, 2)
        x = stage_left + 1.16 * column
        y = 1.57 - 0.15 * row
        frame.add_patch(Rectangle((x, y - 0.028), 0.057, 0.057, facecolor=color, edgecolor="none"))
        short_label = "Eval" if label == "Evaluation" else label
        text(frame, x + 0.087, y, f"{short_label} {count} ({count / total:.1%})", fontsize=7.2)
        segment = stage_width * count / total
        frame.add_patch(Rectangle((position, 1.16), segment, 0.142,
                                  facecolor=color, edgecolor="white", linewidth=0.6))
        position += segment

    audited_n, audited_top10, audited_two_hop = data["reply_ceiling"]["audited"]
    bm25_n, bm25_top10, bounded_top10 = data["reply_ceiling"]["bm25"]
    qa_delta = data["reply_ceiling"]["qa_correct_delta"]
    card(frame, 3.21, 0.67, 2.24, 0.37, fill=BLUE_BG)
    text(frame, 3.31, 0.927, f"{audited_n} audited targets", weight="bold")
    text(frame, 3.31, 0.782, f"Top-10 {audited_top10}  →  2-hop {audited_two_hop}", color=BLUE)
    card(frame, 3.21, 0.205, 2.24, 0.37, fill=GRAY_BG)
    text(frame, 3.31, 0.462, f"{bm25_n} BM25 targets", weight="bold")
    text(frame, 3.31, 0.317, f"Top-10 {bm25_top10}  →  Bounded {bounded_top10}  →  QA Δ {qa_delta:+d}",
         color=SECONDARY)
    save(fig, "fig1_failure_audit")


def architecture():
    fig = plt.figure(figsize=(WIDTH, 2.10))
    ax = canvas(fig)

    def badge(x, y, width, label, color, height=0.163):
        card(ax, x, y, width, height, fill=color, edge=color, radius=0.043)
        text(ax, x + width / 2, y + height / 2, label, ha="center",
             fontsize=7.2, weight="bold", color="white", linespacing=1.02)

    def centered(x, y, label, **style):
        text(ax, x, y, label, ha="center", **style)

    heading(ax, 0.05, 1.98, "Input")
    badge(0.05, 1.676, 1.065, "30k\nMSGS/DOMAIN", DARK_SLATE, height=0.23)
    card(ax, 0.05, 1.10, 1.065, 0.52)
    centered(0.582, 1.482, "Domain Corpus", weight="bold")
    centered(0.582, 1.257, "Normalized\n9 fields", color=SECONDARY, linespacing=1.06)
    card(ax, 0.05, 0.28, 1.065, 0.66)
    centered(0.582, 0.804, "Public Query", weight="bold")
    centered(0.582, 0.51, "question\nasking_user_id\n(optional)", color=SECONDARY, linespacing=1.08)

    heading(ax, 1.25, 1.98, "Interchangeable Paths")
    card(ax, 1.25, 1.17, 2.65, 0.685, fill=BLUE_BG, edge=BLUE)
    text(ax, 1.33, 1.724, "Online Paths", weight="bold", color=BLUE)
    badge(2.63, 1.651, 1.19, "POOL-EXPANDING", BLUE)
    for x, width, label in [
        (1.33, 0.53, "BM25"), (1.92, 0.72, "E5-Dense"), (2.70, 1.12, "Bounded Reply"),
    ]:
        card(ax, x, 1.427, width, 0.165, radius=0.033)
        centered(x + width / 2, 1.51, label, fontsize=7.2)
    card(ax, 1.31, 1.224, 2.53, 0.143, edge=BLUE, radius=0.026)
    centered(2.575, 1.295, "Hybrid-meta · 3-List RRF, k=60, union ≤150",
             fontsize=7.2, weight="bold", color=BLUE)

    card(ax, 1.25, 0.05, 2.65, 1.045, fill=ORANGE_BG, edge=ORANGE)
    text(ax, 1.33, 0.978, "Offline Memory Families", weight="bold")
    badge(2.97, 0.856, 0.85, "FIXED-POOL\nRERANK", ORANGE, height=0.219)
    memory = [
        (1.33, 0.603, "Dense X", "Propositions", "stripes"),
        (2.60, 0.603, "RAPTOR", "Summary Tree", "tree"),
        (1.33, 0.329, "LightMem", "Sleep LTM", "moon"),
        (2.60, 0.329, "HippoRAG 2", "PPR Graph", "graph"),
    ]
    for x, y, name, description, icon in memory:
        card(ax, x, y, 1.22, 0.232, edge=ORANGE, radius=0.038)
        memory_icon(ax, x + 0.125, y + 0.116, icon)
        text(ax, x + 0.23, y + 0.170, name, fontsize=7.2, weight="bold")
        text(ax, x + 0.23, y + 0.062, description, fontsize=7.2, color=SECONDARY)
    card(ax, 1.31, 0.096, 2.53, 0.159, edge=ORANGE, radius=0.031)
    centered(2.575, 0.175, "Source Projection (Top-50) → Fixed-Pool Meta RRF", fontsize=7.2)
    for x in (1.94, 3.21):
        ax.plot([x, x], [0.329, 0.255], color=ORANGE, linewidth=0.7)

    badge(4.06, 1.884, 1.39, "SHARED CONTRACT", MINT)
    card(ax, 4.06, 1.205, 1.39, 0.60, fill=MINT_BG, edge=MINT)
    centered(4.755, 1.644, "Top-10 Unique\nSource Messages", weight="bold", linespacing=1.05)
    centered(4.755, 1.365, "[user / channel /\nphase / ts]", fontsize=7.2, linespacing=1.03)
    card(ax, 4.06, 0.687, 1.39, 0.37, fill=MINT_BG, edge=MINT)
    centered(4.755, 0.872, "Qwen3-8B Answer\n512 tok", weight="bold", linespacing=1.05)
    arrow(ax, (4.755, 1.205), (4.755, 1.057), color=MINT)
    card(ax, 4.06, 0.154, 0.86, 0.37, fill=MINT_BG, edge=MINT)
    centered(4.49, 0.397, "Qwen3-8B", fontsize=7.2, weight="bold")
    centered(4.49, 0.282, "Judge · 256 tok", fontsize=7.2)
    arrow(ax, (4.49, 0.687), (4.49, 0.524), color=MINT)
    centered(5.204, 0.466, "Gold\nAnswer", fontsize=7.2, weight="bold", color=RED, linespacing=1.01)
    centered(5.204, 0.279, "judge only", fontsize=7.2, color=SECONDARY)
    arrow(ax, (5.440, 0.177), (4.924, 0.177), color=RED, dashed=True)

    # Orthogonal buses keep the paired inputs and either path's output aligned.
    ax.plot([1.115, 1.177, 1.177, 1.115], [1.36, 1.36, 0.61, 0.61], color=SLATE, linewidth=0.75)
    arrow(ax, (1.177, 1.36), (1.248, 1.36))
    arrow(ax, (1.177, 0.61), (1.248, 0.61))
    ax.plot([3.9, 3.98, 3.98, 3.9], [1.51, 1.51, 0.175, 0.175], color=SLATE, linewidth=0.75)
    arrow(ax, (3.98, 1.51), (4.058, 1.51))
    save(fig, "fig2_architecture")


def memory_icon(ax, x, y, kind):
    if kind == "stripes":
        for i, h in enumerate((0.07, 0.13, 0.095)):
            ax.add_patch(Rectangle((x - 0.069 + i * 0.051, y - 0.065), 0.029, h,
                                   facecolor=ORANGE, edgecolor="none"))
    elif kind == "moon":
        ax.add_patch(Circle((x, y), 0.065, facecolor=ORANGE, edgecolor="none"))
        ax.add_patch(Circle((x + 0.028, y + 0.025), 0.061, facecolor="white", edgecolor="none"))
    else:
        points = [(x - 0.057, y - 0.045), (x + 0.059, y - 0.045), (x, y + 0.053)]
        edges = [(0, 2), (1, 2)] if kind == "tree" else [(0, 1), (1, 2), (2, 0)]
        for a, b in edges:
            ax.plot([points[a][0], points[b][0]], [points[a][1], points[b][1]],
                    color=ORANGE, linewidth=0.85)
        for point in points:
            ax.add_patch(Circle(point, 0.019, facecolor=ORANGE, edgecolor="none"))


def test_results(data):
    fig = plt.figure(figsize=(WIDTH, 2.15))
    frame = canvas(fig)
    n = data["test_n"]
    heading(frame, 0.04, 2.054, f"(a) Held-Out Test Accuracy (n={n})")
    heading(frame, 2.95, 2.054, "(b) Hybrid-meta vs. Hybrid Flips")

    left = axes_at(fig, 1.04, 0.35, 1.77, 1.52)
    labels, correct, metadata = zip(*data["test_accuracy"])
    values = [100 * count / n for count in correct]
    colors = [BLUE if meta else BASE for meta in metadata]
    colors[labels.index("BM25")] = DARK_SLATE
    bar_axes(left, labels, [0, 10, 20, 30, 40], (0, 42))
    left.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    left.barh(range(len(labels)), values, height=0.72, color=colors)
    left.axvline(values[labels.index("BM25")], color=BASE, linewidth=0.65,
                 linestyle=(0, (2.6, 2.2)), zorder=3)
    for row, (value, count, color) in enumerate(zip(values, correct, colors)):
        left.annotate(f"{value:.2f}% ({count})", (value, row), xytext=(-3, 0),
                      textcoords="offset points", ha="right", va="center",
                      color=NAVY if color == BASE else "white")

    right = axes_at(fig, 3.59, 0.35, 1.55, 1.52)
    categories, gains, losses = zip(*data["test_churn"])
    bar_axes(right, categories, [-10, 0, 10], (-12.6, 13.5))
    rows = range(len(categories))
    right.barh(rows, gains, height=0.60, color=MINT)
    right.barh(rows, [-loss for loss in losses], height=0.60, color=RED)
    right.axvline(0, color=NAVY, linewidth=0.65)
    text(frame, 5.29, 1.921, "Net Δ", ha="center", weight="bold")
    for row, (gain, loss) in enumerate(zip(gains, losses)):
        right.annotate(f"+{gain}", (gain, row), xytext=(2, 0), textcoords="offset points",
                       va="center", color=SECONDARY)
        right.annotate(f"−{loss}", (-loss, row), xytext=(-2, 0), textcoords="offset points",
                       ha="right", va="center", color=SECONDARY)
        net = f"{gain - loss:+d}".replace("-", "−")
        right.text((5.29 - 3.59) / 1.55, row, net, transform=right.get_yaxis_transform(),
                   ha="center", va="center", weight="bold", color=BLUE if gain >= loss else RED)
    loss_total, gain_total = sum(losses), sum(gains)
    text(frame, 2.93, 0.090, f"Losses (−{loss_total})", color=RED, fontsize=7.2)
    text(frame, 3.65, 0.090, "|", color=BASE, fontsize=7.2)
    text(frame, 3.75, 0.090, f"Gains (+{gain_total})", color=MINT, fontsize=7.2)
    text(frame, 4.40, 0.090, "|", color=BASE, fontsize=7.2)
    text(frame, 4.5, 0.090, f"Net {gain_total - loss_total:+d} (p={data['test_churn_p']:.3f})", fontsize=7.2)
    save(fig, "fig3_test_results")


def efficiency(data):
    fig = plt.figure(figsize=(WIDTH, 2.10))
    frame = canvas(fig)
    heading(frame, 0.04, 2.00, "(a) Quality vs. Recorded Compute")
    heading(frame, 2.91, 2.00, f"(b) {data['total_gpu_hours']:.2f} GPU-h by Execution Phase")

    left = axes_at(fig, 0.43, 0.39, 2.35, 1.47)
    left.set_xscale("log")
    left.set_xlim(1.2, 60)
    left.set_ylim(25, 36)
    left.set_xticks([2, 5, 10, 30, 60])
    left.xaxis.set_major_formatter(ScalarFormatter())
    left.xaxis.set_minor_locator(NullLocator())
    left.set_yticks([25, 28, 31, 34, 36])
    left.set_xlabel("Recorded GPU-hours", labelpad=1)
    left.set_ylabel("Held-out Test Accuracy (%)", labelpad=1)
    left.tick_params(length=2, width=0.75, pad=2)
    left.spines[["top", "right"]].set_visible(False)
    left.axvspan(1.2, 3.4, color=BLUE_BG, zorder=0)
    left.axvspan(6, 60, color=ORANGE_BG, zorder=0)
    left.grid(color=GRID, linewidth=0.5, zorder=0)
    left.text(0.022, 0.985, "Online paths", transform=left.transAxes,
              va="top", fontsize=7.2, color=SECONDARY)
    left.text(0.97, 0.985, "Offline LLM builders", transform=left.transAxes,
              ha="right", va="top", fontsize=7.2, color=SECONDARY)
    correct = {label: (count, meta) for label, count, meta in data["test_accuracy"]}
    labels = {
        "BM25": (1.25, 31.80, "left"),
        "E5 Dense": (2.6, 27.38, "left"),
        "Hybrid-meta": (3.8, 34.20, "left"),
        "Dense X+meta": (6.3, 29.66, "left"),
        "HippoRAG 2+meta": (55, 32.62, "right"),
    }
    for label, hours, scope in data["quality_cost_points"]:
        count, meta = correct[label]
        score = 100 * count / data["test_n"]
        left.scatter(hours, score, s=29, c=BLUE if meta else SLATE,
                     marker="s" if scope == "full family" else "o",
                     edgecolors="white", linewidths=0.75, zorder=4)
        x, y, ha = labels[label]
        left.annotate(f"{label}\n{hours:.2f}h · {scope}", (hours, score), xytext=(x, y),
                      textcoords="data", ha=ha, va="center", linespacing=1.07,
                      arrowprops={"arrowstyle": "-", "color": BASE, "linewidth": 0.65,
                                  "shrinkA": 2, "shrinkB": 2}, zorder=3)

    right = axes_at(fig, 3.72, 0.39, 1.69, 1.28)
    phases, hours = zip(*data["phase_hours"])
    phase_labels = [phases[0].replace("build / ", "build /\n"),
                    phases[1].replace(" & ", " &\n"), *phases[2:]]
    bar_axes(right, phase_labels, [0, 25, 50, 75], (0, 85))
    right.set_xlabel("GPU-hours", labelpad=1)
    right.barh(range(len(phases)), hours, height=0.58, color=[ORANGE, SLATE, BLUE, DARK_SLATE, LIGHT])
    right.axvline(50, color=RED, linestyle=(0, (3, 2)), linewidth=0.85)
    right.text(50, -0.84, "50 GPU-h guideline", color=RED, ha="center", va="center", fontsize=7.2)
    for row, hours in enumerate(hours):
        right.annotate(f"{hours:.2f}", (hours, row), xytext=(3, 0),
                       textcoords="offset points", va="center")
    save(fig, "fig4_efficiency")


def main():
    data = json.loads((REPORT / "figure_data.json").read_text(encoding="utf-8"))
    (REPORT / "fig").mkdir(exist_ok=True)
    failure_audit(data)
    architecture()
    test_results(data)
    efficiency(data)


if __name__ == "__main__":
    main()
