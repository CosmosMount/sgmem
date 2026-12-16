"""Regenerate the vector graphics with PyMuPDF. All sizes are in PDF points.

The plotted values are the evaluation counts and estimated A800 allocations. For the archived
per-question evidence and workload counts see docs/evidence/report/README.md.
"""

import csv
from pathlib import Path

import pymupdf as pdf

HERE = Path(__file__).resolve().parent
INK, BODY, SLATE = "#0F172A", "#475569", "#64748B"
RULE, PALE, SOFT, HL = "#CBD5E1", "#F8FAFC", "#E3EAF2", "#EAF4FC"
WHITE, BLUE, ORANGE, RED = "#FFFFFF", "#0072B2", "#D55E00", "#B91C1C"
REGULAR, BOLD = pdf.Font("helv"), pdf.Font("hebo")


def rgb(color):
    return tuple(channel / 255 for channel in bytes.fromhex(color[1:]))


class Panel:
    """Page coordinates start at the top left. Embed the same two Nimbus Sans faces."""

    def __init__(self, height, width=396):
        self.doc = pdf.open()
        self.page = self.doc.new_page(width=width, height=height)
        self.page.insert_font(fontname="Regular", fontbuffer=REGULAR.buffer)
        self.page.insert_font(fontname="Bold", fontbuffer=BOLD.buffer)

    def label(self, x, y, text, size=7, color=INK, bold=True, align="left"):
        value = str(text)
        width = (BOLD if bold else REGULAR).text_length(value, fontsize=size)
        x -= {"center": width / 2, "left": 0, "right": width}[align]
        self.page.insert_text(
            (x, y + 0.34 * size),
            value,
            fontsize=size,
            color=rgb(color),
            fontname="Bold" if bold else "Regular",
        )

    def mid(self, x, y, text, size=7, color=INK, bold=True):
        self.label(x, y, text, size, color, bold, "center")

    def right(self, x, y, text, size=7, color=INK, bold=True):
        self.label(x, y, text, size, color, bold, "right")

    def heading(self, x, y, letter, title):
        self.label(x, y, letter, 8.15, BLUE)
        self.label(x + 13, y, title, 8.15)

    def box(self, x, y, w, h, face=WHITE, edge=RULE, radius=3, width=0.55):
        self.page.draw_rect(
            (x, y, x + w, y + h),
            color=rgb(edge) if width else None,
            fill=rgb(face),
            width=width,
            radius=min(0.5, radius / min(w, h)),
        )

    def fill(self, x, y, w, h, color=RULE, radius=1):
        self.box(x, y, w, h, color, color, radius, 0)

    def line(self, x1, y1, x2, y2, color=RULE, width=0.55):
        self.page.draw_line((x1, y1), (x2, y2), color=rgb(color), width=width)

    def arrow(self, x, y, dx, dy, color=SLATE):
        a, b = x + dx, y + dy
        self.line(x, y, a, b, color, 0.85)
        u, v = dx / (abs(dx) + abs(dy)), dy / (abs(dx) + abs(dy))
        head = [
            (a, b),
            (a - 3.7 * u + 2 * v, b - 3.7 * v - 2 * u),
            (a - 3.7 * u - 2 * v, b - 3.7 * v + 2 * u),
        ]
        self.page.draw_polyline(head, color=None, fill=rgb(color), closePath=True)

    def dot(self, x, y, radius, color):
        self.page.draw_circle((x, y), radius, fill=rgb(color), color=None)

    def save(self, name):
        self.doc.save(HERE / (name + ".pdf"), deflate=True, garbage=4, no_new_id=True)
        self.doc.close()


def architecture():
    # Technology: multi_hop_24 and term_ambiguity_30 in structured-test-cases.json.
    p = Panel(133)
    p.heading(1, 5.5, "(a)", "Evidence in the top 10")
    p.heading(168, 5.5, "(b)", "Two ways to use metadata")
    p.box(0.6, 14, 159, 118, PALE, "#D9E2EE", 5)
    examples = [
        ("Schema mismatch", "Msg_27529", "exception lane with a named owner", [(None, False), (5, True)]),
        ("Boundary conditions", "Msg_1010", "QA owns the 5–10 edge cases", [(10, True), (None, False)]),
    ]
    for r, (topic, mid, quote, results) in enumerate(examples):
        tint = RED if r else BLUE
        y = 15 + 58 * r
        p.label(7, y + 8, topic, 7.65)
        p.right(153, y + 8, mid, 6.9, tint)
        p.label(7, y + 19, "“" + quote + "”", 6.95, BODY, False)
        for a, (name, (rank, good)) in enumerate(zip(["Hybrid", "Hybrid-meta"], results)):
            yc = y + 32 + 12 * a
            p.label(7, yc, name, 6.7, BODY, False)
            for slot in range(10):
                x = 51 + 7.15 * slot
                if rank == slot + 1:
                    p.fill(x - 0.1, yc - 4.2, 6.55, 8.4, BLUE, 1.25)
                    p.mid(x + 3.15, yc, str(rank), 5.1 if rank == 10 else 6, WHITE)
                else:
                    p.fill(x, yc - 3.6, 6.1, 7.2, "#D6E0EA", 1)
            p.right(153, yc, "Correct" if good else "Incorrect", 6.55, BLUE if good else RED)
    p.line(7, 72.8, 153, 72.8)
    for j, (y, co, header, note, rows) in enumerate(
        [
            (14, BLUE, "Hybrid-meta", "Up to 50 per list", ["BM25", "E5 dense", "Scope or person"]),
            (64, ORANGE, "Memory + metadata", "Up to 50 sources", ["Base ranking", "Matching subset"]),
        ]
    ):
        p.box(168, y, 227.4, 45.5, WHITE, co, 4.5, 0.75)
        p.label(174, y + 7.6, header, 7.45, co)
        p.right(389, y + 7.6, note, 6.45, BODY, False)
        yy = y + 28.2
        p.line(174, y + 13.8, 389, y + 13.8, SOFT, 0.45)
        for q, item in enumerate(rows):
            yc = yy + (q - (len(rows) - 1) * 0.5) * (9.1 if not j else 13)
            highlight = q == len(rows) - 1
            col = co if highlight else BODY
            p.label(175, yc, item, 6.6, col, highlight)
            for k in range(6):
                if not j or not highlight or k in [0, 2, 5]:
                    p.fill(
                        233 + 4.9 * k,
                        yc - 2.75,
                        3.7,
                        5.5,
                        (
                            col
                            if highlight
                            else ["#8499B0", "#93A6BE", "#A5B5C9", "#B5C4D7", "#C0CEDB", "#D2DCE5"][k]
                        ),
                        0.6,
                    )
            p.line(263, yc, 269, yc, col, 0.6)
            p.line(269, yc, 269, yy, col, 0.6)
        p.arrow(269, yy, 9, 0, co)
        p.dot(290, yy, 10.2, co)
        p.mid(290, yy, "RRF", 6.6, WHITE)
        p.arrow(301, yy, 10, 0, co)
        p.mid(351, yy - 4.7, "Pool can grow" if not j else "Fixed pool", 7.3, co)
        p.mid(351, yy + 5.3, "Up to 150 slots" if not j else "Rerank only", 6.55, BODY, False)
    for x, w, t in [
        (168, 55, "10 originals"),
        (235, 57, "Qwen3-8B QA"),
        (304, 34, "Judge"),
        (350, 45, "Reference"),
    ]:
        p.box(
            x, 116, w, 16, HL if t != "Reference" else PALE, BLUE if t != "Reference" else SLATE, 2.8, 0.65
        )
        p.mid(x + w / 2, 124, t, 6.9, BODY if t == "Reference" else INK)
    p.arrow(223.5, 124, 10.5, 0)
    p.arrow(292.5, 124, 10.5, 0)
    p.arrow(349.5, 124, -10.5, 0)
    p.save("retrieval-architecture")


def paired_changes():
    # Paired test logs, structured-test-comparison.json and docs/results.md.
    p = Panel(130)
    p.heading(1, 5.5, "(a)", "Adding metadata to Hybrid")
    p.heading(169, 5.5, "(b)", "Gains and losses by question type")
    p.box(0.6, 14, 158.4, 115.3, PALE, "#D9E2EE", 5)
    for i, (n, descr, side) in enumerate(
        [
            (536, "Test questions", ""),
            (267, "Top 10 changed", "269 identical"),
            (227, "Answer changed", "40 identical"),
            (57, "Verdict flipped", "170 unchanged"),
        ]
    ):
        y = 25 + 20 * i
        if i:
            p.arrow(24, y - 12, 0, 4.8, SLATE)
        p.fill(7, y - 6.7, 34, 13.4, BLUE if i == 3 else "#E4EFF9", 3)
        p.mid(24, y, n, 8.9, WHITE if i == 3 else BLUE)
        p.label(46, y, descr, 6.95, INK, True)
        if i:
            p.right(152, y, side, 6.18, BODY, False)
        else:
            p.right(152, y, "Paired test", 6.2, SLATE, False)
    p.line(7, 96.6, 152, 96.6)
    p.fill(7, 102, 145 * 35 / 57, 13.5, BLUE, 1.6)
    p.fill(7 + 145 * 35 / 57 + 0.6, 102, 145 * 22 / 57 - 0.6, 13.5, RED, 1.6)
    p.mid(7 + 145 * 35 / 114, 108.8, "35 gains", 7.7, WHITE)
    p.mid(152 - 145 * 22 / 114, 108.8, "22 losses", 7.5, WHITE)
    p.mid(79.5, 122, "Net +13 correct    +2.43 pp    p = 0.111", 7.15, INK)
    zero = 308
    unit = 5.4
    p.mid(zero - 29, 19, "Losses", 6.7, RED)
    p.mid(zero + 29, 19, "Gains", 6.7, BLUE)
    p.right(393.5, 19, "Net", 6.7, INK)
    p.label(171, 19, "Type", 6.7)
    p.line(170, 25.6, 395, 25.6)
    for tick in (-10, -5, 0, 5, 10):
        xx = zero + tick * unit
        p.line(xx, 28, xx, 116, BODY if not tick else "#DEE6F0", 0.7 if not tick else 0.45)
        p.mid(xx, 123, str(tick), 6.5, BODY, False)
    rows = [
        ("Term ambiguity", 10, 4),
        ("Abstention", 4, 1),
        ("Multi-hop", 10, 8),
        ("Temporal", 3, 1),
        ("Knowledge update", 3, 2),
        ("User-implicit", 5, 6),
    ]
    for i, (name, g, l) in enumerate(rows):
        yy = 34.5 + i * 15.05
        p.label(171, yy, name, 7.05, INK, i == 0)
        for v, col, a, off in [(-l, RED, "right", -2.4), (g, BLUE, "left", 2.4)]:
            edge = zero + v * unit
            p.fill(min(edge, zero), yy - 3.7, abs(v) * unit, 7.4, col, 1.2)
            p.label(edge + off, yy, str(v), 6.95, col, True, a)
        p.right(393, yy, f"{g-l:+}", 7.4, BLUE if g >= l else RED)
    p.line(zero, 28, zero, 116, BODY, 0.72)
    p.line(377, 28, 377, 116, RULE, 0.5)
    p.label(171, 123, "Question count", 6.4, SLATE, False)
    p.save("test-results")


def memory_comparisons():
    # Correct counts on the same 179 dev questions, memory-final-20261128.json.
    # The 0.90 graph reuses the 0.80 passage control. No native graph arm ran.
    p = Panel(128)
    p.heading(1, 5, "(a)", "How does indexing affect accuracy?")
    p.heading(218, 5, "(b)", "What should the reader see?")
    p.line(209, 1, 209, 126, RULE)
    p.label(1, 18, "Ten original messages per question", 7, BODY, False)
    p.label(218, 18, "Same 3,500-token ceiling", 7, BODY, False)
    for x, label, col in [
        (2, "Control", SLATE),
        (68, "Base", ORANGE),
        (122, "+ Metadata", BLUE),
        (219, "Native units", ORANGE),
        (301, "Originals", BLUE),
    ]:
        if label == "Control":
            p.fill(x + 0.6, 29, 4.8, 4.8, col, 0.35)
        else:
            p.dot(x + 3, 31.5, 2.8, col)
        p.label(x + 10, 31.5, label, 7.05, col)
    p.right(394, 31.5, "Net", 7, INK)
    p.line(1, 39, 201, 39)
    p.line(218, 39, 395, 39)
    for n in (30, 40, 50, 60):
        x = 71 + 4.15 * (n - 30)
        p.line(x, 42, x, 112, SOFT)
        p.mid(x, 120, n, 6.5, BODY, False)
    for row, (name, ctrl, base, meta) in enumerate(
        [
            ("Dense X", 54, 52, 55),
            ("RAPTOR", 56, 48, 54),
            ("LightMem", 46, 35, 43),
            ("Graph 0.80", 58, 49, 58),
            ("Graph 0.90", 58, 57, 59),
        ]
    ):
        y = 49 + 14 * row
        p.label(1, y, name, 7.3)
        a, b, ref = [71 + 4.15 * (v - 30) for v in (base, meta, ctrl)]
        p.line(a, y, b, y, "#A2B2C3", 1.3)
        p.fill(ref - 1.85, y - 6.65, 3.7, 3.7, SLATE, 0.35)
        p.dot(a, y, 2.75, ORANGE)
        p.dot(b, y, 2.75, BLUE)
        p.right(a - 4.8, y, base, 6.9, ORANGE)
        p.label(b + 4.8, y, meta, 6.9, BLUE)
    for tick in (25, 35, 45, 55):
        x = 265 + 3.1 * (tick - 25)
        p.line(x, 42, x, 112, SOFT)
        p.mid(x, 120, tick, 6.5, BODY, False)
    for row, (name, native, raw) in enumerate(
        [
            ("Dense X", 36, 54),
            ("RAPTOR", 43, 44),
            ("LightMem", 27, 43),
        ]
    ):
        y = 53 + 24 * row
        p.label(218, y, name, 7.25)
        a, b = 265 + 3.1 * (native - 25), 265 + 3.1 * (raw - 25)
        # Vertical separation keeps the nearly tied RAPTOR markers distinct.
        p.line(a, y + 3, b, y - 3, "#A2B2C3", 1.1)
        p.dot(a, y + 3, 2.7, ORANGE)
        p.dot(b, y - 3, 2.7, BLUE)
        p.right(a - 4, y + 3, native, 6.9, ORANGE)
        p.label(b + 4, y - 3, raw, 6.9, BLUE)
        p.right(394, y, f"{raw-native:+}", 8, BLUE)
    p.label(1, 120, "Correct", 6.7, BODY, False)
    p.label(218, 120, "Correct", 6.7, BODY, False)
    p.save("memory-comparisons")


def memory_routes():
    # The diagrams describe source projection in the local adapters, not the
    # alternative native-unit inputs used in the reading experiment.
    p = Panel(153)
    for x, t in [(3, "Index"), (89, "Representation"), (201, "Query operation"), (314, "Source mapping")]:
        p.label(x, 6, t, 7.6, INK)
    p.line(1, 14, 395, 14, INK, 0.75)
    rows = [
        ("Dense X", "One message", "Propositions", "E5 similarity", "Max per parent"),
        ("RAPTOR", "Message slices", "Summary tree", "All levels", "Max node score"),
        ("LightMem", "Group and time", "Revised facts", "Search group stores", "Trace fact IDs"),
        ("HippoRAG 2", "Passages", "Entity graph", "Filter triples", "PageRank"),
    ]
    for row, (name, unit, representation, query, aggregation) in enumerate(rows):
        y = 29 + 30 * row
        p.label(3, y - 4.4, name, 7.95, BLUE)
        p.label(3, y + 5.3, unit, 6.95, BODY, False)
        p.arrow(65, y, 12, 0)
        p.box(80, y - 11.6, 103, 23.2, PALE, RULE, 3)
        p.label(116, y, representation, 7.1)
        p.arrow(186, y, 11, 0)
        p.mid(244, y, query, 7.35, INK, False)
        p.arrow(292, y, 12, 0)
        p.mid(351, y, aggregation, 7.3, BLUE)
        if row < 3:
            p.line(2, y + 15, 394, y + 15, SOFT, 0.55)
        if row == 0:
            for k, w in enumerate((17, 22, 13)):
                p.fill(87, y - 7.6 + 6 * k, w, 3.2, ORANGE if k == 1 else SLATE)
        elif row == 1:
            for x in (92, 105):
                p.line(98.5, y - 7, x, y, SLATE)
                p.dot(x, y, 1.75, BLUE)
                for delta in (-3.4, 3.4):
                    p.line(x, y, x + delta, y + 7, SLATE)
                    p.dot(x + delta, y + 7, 1.5, SLATE)
            p.dot(98.5, y - 7, 2.4, ORANGE)
        elif row == 2:
            for k in range(3):
                p.fill(86, y - 7 + 5.5 * k, 8, 3.1, SLATE)
            p.arrow(96, y, 7, 0, ORANGE)
            p.fill(105, y - 5.5, 5, 11, BLUE, 1.7)
        else:
            pts = [(87, y + 3), (93, y - 7), (99, y + 5), (106, y - 5), (110, y + 6)]
            for a, b in ((0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (2, 4)):
                p.line(*pts[a], *pts[b], SLATE, 0.7)
            for k, (x, h) in enumerate(pts):
                p.dot(x, h, 2.35, ORANGE if k == 2 else BLUE)
    p.fill(1, 135, 394, 17, HL, 3)
    p.mid(66, 143.5, "Up to 50 sources", 7.35, BLUE)
    p.arrow(107, 143.5, 14, 0, BLUE)
    p.mid(198, 143.5, "Optional metadata reranking", 7.35, BLUE)
    p.arrow(274, 143.5, 14, 0, BLUE)
    p.mid(343, 143.5, "10 originals for QA", 7.35, BLUE)
    p.save("memory-routes")


def development_cost():
    """Plot the ten development runs using the same A800 estimates as Table 4."""
    with (HERE.parent / "a800-estimates.csv").open(encoding="utf-8") as file:
        hours = {
            row["task"]: float(row["estimated_a800_gpu_hours"])
            for row in csv.DictReader(file)
            if row["family"] == "retrieval-dev"
        }
    with (HERE.parent / "evaluation-workload.csv").open(encoding="utf-8") as file:
        correct = {
            row["method"]: int(row["correct"]) for row in csv.DictReader(file) if row["split"] == "dev"
        }
    p = Panel(115)
    left, right, top, bottom = 23, 387, 14, 91

    def x(v):
        return left + (v - 0.20) / 0.30 * (right - left)

    def y(n):
        return bottom - (n - 54) / 12 * (bottom - top)

    for n in (54, 57, 60, 63, 66):
        p.line(left, y(n), right, y(n), SOFT)
        p.right(left - 4, y(n), n, 6.8, BODY, False)
    for t in range(20, 51, 5):
        xx = x(t / 100)
        p.line(xx, top, xx, bottom, SOFT)
        p.mid(xx, 98, f"{t/100:.2f}", 6.75, BODY, False)
    p.line(left, top, left, bottom, BODY)
    p.line(left, bottom, right, bottom, BODY)
    # Offsets are in points. The three variants near 0.24 GPU-h share the same score.
    labels = [
        ("bm25-reply", "Reply", -5, 1),
        ("bm25-reply-order", "Ordered reply", 6, -4),
        ("bm25-time", "Time", -5, 4),
        ("bm25-scope", "Scope", 0, 8.5),
        ("bm25-person", "Person", 5, -4),
        ("bm25-fields", "Fields", 5, 2),
        ("hybrid", "Hybrid", 6, 0),
        ("hybrid-meta", "Hybrid-meta", 7, 0),
        ("bm25-scope-reply", "Scope + reply", -6, 4),
        ("bm25-focus", "Focus", -6, -4),
    ]
    for task, name, dx, dy in labels:
        cost, n = hours[task], correct[task]
        color = {"Hybrid-meta": BLUE, "Hybrid": ORANGE}.get(name, SLATE)
        p.dot(x(cost), y(n), 3.6, WHITE)
        p.dot(x(cost), y(n), 3.25 if name == "Hybrid-meta" else 2.6, color)
        p.label(
            x(cost) + dx,
            y(n) + dy,
            name,
            7.35,
            color if name.startswith("Hybrid") else INK,
            name.startswith("Hybrid"),
            "center" if not dx else "left" if dx > 0 else "right",
        )
    p.mid(203, 109, "Estimated A800 GPU-hours per 179-question run", 7.2, BODY)
    p.label(23, 4, "Correct answers out of 179", 7, BODY)
    p.save("dev-cost")


def error_stages():
    # Records, not unique questions. One stage assignment per reviewed failure.
    p = Panel(112, 190)
    p.label(2, 7, "Where did the error occur?", 8.4)
    rows = [
        ("Retrieval alone", 14, BLUE),
        ("Answering alone", 12, ORANGE),
        ("Both stages", 8, SLATE),
        ("Disputed judgment", 4, RED),
    ]
    x = 2
    for i, (name, n, col) in enumerate(rows):
        w = 185 * n / 38
        p.fill(x, 18, w - 1, 15, col, 1.6)
        p.mid(x + w / 2, 25.5, n, 7.6, WHITE)
        x += w
        y = 47 + 14 * i
        p.fill(3, y - 2.6, 5.2, 5.2, col)
        p.label(13, y, name, 7.35, BODY, False)
        p.right(185, y, f"{n/38:.1%}", 7.35, INK)
    p.line(2, 97, 186, 97)
    p.label(2, 105, "24 questions", 7.05, BODY)
    p.right(186, 105, "38 reviewed failures", 7.05, BODY)
    p.save("error-stages")


if __name__ == "__main__":
    architecture()
    paired_changes()
    memory_comparisons()
    memory_routes()
    development_cost()
    error_stages()
