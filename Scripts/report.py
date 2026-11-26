"""
Builds a formatted PDF report from classification results.

Usage (regenerate the PDF from an existing results.json, no retraining needed):
    python -m Scripts.report results.json results.pdf
"""
import io
import json
import os
import sys
from collections import OrderedDict
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    CondPageBreak, Image, KeepTogether, PageBreak, Paragraph,
    SimpleDocTemplate, Spacer, Table, TableStyle,
)

# ---------------------------------------------------------------- theme ---
NAVY = colors.HexColor("#1F3A5F")
ACCENT = colors.HexColor("#2E6DA4")
LIGHT_ROW = colors.HexColor("#F2F5F9")
GRID = colors.HexColor("#C9D3DF")
MUTED = colors.HexColor("#5B6B7C")
WARN_BG = colors.HexColor("#FFF4E0")
WARN_FG = colors.HexColor("#8A5300")

TASK_ORDER = ["Multi-Class", "Resampled Multi-Class", "Hierarchical 1: Benign vs Malicious",
              "Hierarchical 2: Attack Type", "Hierarchical: End-to-End",
              "Binary Classification"]  # last entry: results.json files from older runs

METHODOLOGY = [
    ("Multi-Class", "Train on the original (imbalanced) training split and predict every class directly."),
    ("Resampled Multi-Class", "Same as Multi-Class, but the <i>training</i> split is randomly "
     "undersampled to balance the classes. The test split keeps the real class distribution."),
    ("Hierarchical 1", "Benign vs Malicious binary classifier, trained on an undersampled training split."),
    ("Hierarchical 2", "Attack-type classifier trained only on malicious training rows; scored on "
     "the truly malicious test rows. Only run when a dataset has two or more attack types."),
    ("End-to-End", "Test rows flagged Malicious by stage 1 are passed to stage 2; the final labels "
     "are scored against the original labels."),
]
MODEL_NAMES = {"MLP": "MLP (Neural Net)", "RF": "Random Forest"}

_styles = getSampleStyleSheet()
STYLES = {
    "title": ParagraphStyle("T", parent=_styles["Title"], textColor=NAVY, fontSize=24, leading=30),
    "subtitle": ParagraphStyle("ST", parent=_styles["Normal"], textColor=MUTED,
                               fontSize=11, alignment=TA_CENTER, leading=15),
    "h1": ParagraphStyle("H1", parent=_styles["Heading1"], textColor=NAVY, fontSize=16,
                         spaceBefore=6, spaceAfter=8),
    "h2": ParagraphStyle("H2", parent=_styles["Heading2"], textColor=ACCENT, fontSize=12.5,
                         spaceBefore=10, spaceAfter=6),
    "body": ParagraphStyle("B", parent=_styles["Normal"], fontSize=9.5, leading=13),
    "small": ParagraphStyle("S", parent=_styles["Normal"], fontSize=8, leading=10, textColor=MUTED),
    "cell": ParagraphStyle("C", parent=_styles["Normal"], fontSize=8, leading=10),
    "warn": ParagraphStyle("W", parent=_styles["Normal"], fontSize=8.5, leading=11,
                           textColor=WARN_FG, backColor=WARN_BG, borderPadding=5,
                           spaceBefore=4, spaceAfter=8),
}


# -------------------------------------------------------------- helpers ---
def short_name(path):
    """'MachineLearningCVE\\Friday-...-DDos.pcap_ISCX.csv' -> 'Friday-...-DDos'"""
    name = os.path.basename(str(path).replace("\\", "/"))
    for suffix in (".csv", ".pcap_ISCX"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return name


def wrap_name(name, width=22):
    """Insert line breaks at hyphens so long names don't split mid-word."""
    lines, current = [], ""
    for part in name.split("-"):
        piece = part if not current else "-" + part
        if current and len(current) + len(piece) > width:
            lines.append(current + "-")
            current = part
        else:
            current += piece
    lines.append(current)
    return "<br/>".join(lines)


def pct(value):
    return f"{value * 100:.2f}%"


def score_color(value):
    """Background tint for a metric cell: green >= 99%, amber >= 95%, red below."""
    if value >= 0.99:
        return colors.HexColor("#E3F4E8")
    if value >= 0.95:
        return colors.HexColor("#FFF4D6")
    return colors.HexColor("#FBE3E1")


def base_table_style(header_rows=1):
    return [
        ("BACKGROUND", (0, 0), (-1, header_rows - 1), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, header_rows - 1), colors.white),
        ("FONTNAME", (0, 0), (-1, header_rows - 1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.4, GRID),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]


def group_results(results):
    """file -> task -> model -> result, in a stable, readable order."""
    grouped = OrderedDict()
    for r in results:  # keep run order: day files (sorted), then the combined dataset
        grouped.setdefault(r["file"], {}).setdefault(r["task"], {})[r["model"]] = r
    return grouped


def ordered_tasks(tasks):
    return sorted(tasks, key=lambda t: TASK_ORDER.index(t) if t in TASK_ORDER else 99)


# --------------------------------------------------------------- charts ---
def confusion_matrix_image(result, width=3.1 * inch):
    """Render a confusion matrix heatmap (row-normalised colour, raw counts as text)."""
    cm = np.array(result["confusion_matrix"])
    labels = result.get("labels") or [str(i) for i in range(len(cm))]
    n = len(cm)

    row_sums = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

    size = max(2.6, min(0.55 * n + 1.6, 6.5))
    fig, ax = plt.subplots(figsize=(size, size), dpi=200)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)

    font = 9 if n <= 4 else 7 if n <= 8 else 5.5
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=font,
                    color="white" if norm[i, j] > 0.55 else "#1F2933")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=45 if n > 2 else 0, ha="right" if n > 2 else "center",
                       fontsize=font)
    ax.set_yticklabels(labels, fontsize=font)
    ax.set_xlabel("Predicted", fontsize=9, color="#5B6B7C")
    ax.set_ylabel("Actual", fontsize=9, color="#5B6B7C")
    ax.set_title(MODEL_NAMES.get(result["model"], result["model"]), fontsize=10,
                 color="#1F3A5F", fontweight="bold")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return Image(buf, width=width, height=width, kind="proportional")


# --------------------------------------------------------------- tables ---
def summary_table(grouped):
    header = ["Dataset", "Task", "Model", "Accuracy", "Precision", "Recall", "F1-Score"]
    rows, style = [header], base_table_style()

    for file_name, tasks in grouped.items():
        file_start = len(rows)
        for task in ordered_tasks(tasks):
            task_start = len(rows)
            for model in sorted(tasks[task]):
                r = tasks[task][model]
                values = [r["accuracy"], r["precision"], r["recall"], r["f1_score"]]
                row_idx = len(rows)
                rows.append([Paragraph(wrap_name(short_name(file_name)), STYLES["cell"]),
                             Paragraph(task, STYLES["cell"]), model]
                            + [pct(v) for v in values])
                for col, v in enumerate(values, start=3):
                    style.append(("BACKGROUND", (col, row_idx), (col, row_idx), score_color(v)))
            style.append(("SPAN", (1, task_start), (1, len(rows) - 1)))
        style.append(("SPAN", (0, file_start), (0, len(rows) - 1)))
        style.append(("LINEBELOW", (0, len(rows) - 1), (-1, len(rows) - 1), 1.2, NAVY))

    table = Table(rows, colWidths=[1.6 * inch, 1.75 * inch, 0.45 * inch] + [0.7 * inch] * 4,
                  repeatRows=1)
    table.setStyle(TableStyle(style))
    return table


def metrics_comparison_table(models):
    """Metric rows x model columns, best value per row in bold."""
    names = sorted(models)
    header = ["Metric"] + [MODEL_NAMES.get(m, m) for m in names]
    rows, style = [header], base_table_style()
    for i, (label, key) in enumerate([("Accuracy", "accuracy"), ("Precision (weighted)", "precision"),
                                      ("Recall (weighted)", "recall"), ("F1-Score (weighted)", "f1_score")],
                                     start=1):
        values = [models[m][key] for m in names]
        rows.append([label] + [pct(v) for v in values])
        best = max(values)
        for col, v in enumerate(values, start=1):
            style.append(("BACKGROUND", (col, i), (col, i), score_color(v)))
            if v == best and len(values) > 1:
                style.append(("FONTNAME", (col, i), (col, i), "Helvetica-Bold"))
    table = Table(rows, colWidths=[1.8 * inch] + [1.6 * inch] * len(names))
    table.setStyle(TableStyle(style))
    return table


def per_class_table(models):
    """Per-class precision / recall / F1 for every model, from sklearn's report dict."""
    names = sorted(models)
    reports = {m: models[m].get("classification_report") or {} for m in names}
    skip = {"accuracy", "macro avg", "weighted avg"}
    classes = [c for c in next(iter(reports.values()), {}) if c not in skip]
    if not classes:
        return None

    header1 = ["Class", "Support"]
    header2 = ["", ""]
    for m in names:
        header1 += [m, "", ""]
        header2 += ["Prec.", "Recall", "F1"]
    rows = [header1, header2]
    style = base_table_style(header_rows=2) + [("SPAN", (0, 0), (0, 1)), ("SPAN", (1, 0), (1, 1))]
    for k in range(len(names)):
        style.append(("SPAN", (2 + 3 * k, 0), (4 + 3 * k, 0)))

    for cls in classes:
        row_idx = len(rows)
        support = int(reports[names[0]].get(cls, {}).get("support", 0))
        row = [Paragraph(str(cls), STYLES["cell"]), f"{support:,}"]
        for k, m in enumerate(names):
            entry = reports[m].get(cls, {})
            for j, key in enumerate(("precision", "recall", "f1-score")):
                v = entry.get(key, 0.0)
                row.append(f"{v:.3f}")
                col = 2 + 3 * k + j
                style.append(("BACKGROUND", (col, row_idx), (col, row_idx), score_color(v)))
        rows.append(row)

    col_widths = [1.7 * inch, 0.7 * inch] + [0.62 * inch] * (3 * len(names))
    table = Table(rows, colWidths=col_widths, repeatRows=2)
    table.setStyle(TableStyle(style))
    return table


# --------------------------------------------------------------- layout ---
def _decorate_page(canvas, doc):
    canvas.saveState()
    w, h = letter
    canvas.setStrokeColor(NAVY)
    canvas.setLineWidth(2)
    canvas.line(doc.leftMargin, h - 0.55 * inch, w - doc.rightMargin, h - 0.55 * inch)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(doc.leftMargin, h - 0.48 * inch, "Network Traffic Classification - Results Report")
    canvas.drawRightString(w - doc.rightMargin, 0.5 * inch, f"Page {doc.page}")
    canvas.drawString(doc.leftMargin, 0.5 * inch, doc.generated_on)
    canvas.restoreState()


def methodology_table():
    rows = [[Paragraph(f"<b>{name}</b>", STYLES["cell"]), Paragraph(text, STYLES["cell"])]
            for name, text in METHODOLOGY]
    table = Table(rows, colWidths=[1.4 * inch, 5.9 * inch])
    table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINEBELOW", (0, 0), (-1, -2), 0.4, GRID),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return table


def build_story(results, notes=None):
    grouped = group_results(results)
    models = sorted({r["model"] for r in results})
    story = []

    # Title block
    story += [
        Spacer(1, 0.3 * inch),
        Paragraph("Network Traffic Classification", STYLES["title"]),
        Paragraph("Multi-Class and Hierarchical Classification Results - CIC-IDS2017 "
                  "(MachineLearningCVE)", STYLES["subtitle"]),
        Spacer(1, 0.25 * inch),
    ]

    overview = Table(
        [["Datasets", "Experiments", "Models", "Mean F1"],
         [str(len(grouped)), str(len(results)), ", ".join(models),
          pct(sum(r["f1_score"] for r in results) / len(results))]],
        colWidths=[1.7 * inch] * 4)
    overview.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica"), ("FONTSIZE", (0, 0), (-1, 0), 8),
        ("TEXTCOLOR", (0, 0), (-1, 0), MUTED),
        ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"), ("FONTSIZE", (0, 1), (-1, 1), 15),
        ("TEXTCOLOR", (0, 1), (-1, 1), NAVY),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("BOX", (0, 0), (-1, -1), 0.6, GRID), ("BACKGROUND", (0, 0), (-1, -1), LIGHT_ROW),
        ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 1), (-1, 1), 10),
    ]))
    story += [overview, Spacer(1, 0.2 * inch)]

    story += [Paragraph("Method", STYLES["h2"]),
              Paragraph("Each dataset is split 80/20 (stratified). The MLP uses standardised "
                        "features (scaler fitted on the training split only); Random Forest uses "
                        "raw features.", STYLES["body"]),
              Spacer(1, 4), methodology_table()]
    for note in notes or []:
        story.append(Paragraph(f"<b>Note:</b> {note}", STYLES["warn"]))

    story += [
        PageBreak(),
        Paragraph("Results Summary", STYLES["h1"]),
        Paragraph("Precision, recall and F1 are weighted averages across classes. Cell colour: "
                  "<font color='#2E7D46'><b>green</b></font> &ge; 99%, "
                  "<font color='#9A6B00'><b>amber</b></font> &ge; 95%, "
                  "<font color='#B3261E'><b>red</b></font> &lt; 95%.", STYLES["small"]),
        Spacer(1, 6),
        summary_table(grouped),
    ]

    # Detail section per dataset
    for file_name, tasks in grouped.items():
        story.append(PageBreak())
        story.append(Paragraph(short_name(file_name), STYLES["h1"]))
        source = os.path.basename(str(file_name).replace(chr(92), '/'))
        if not source.endswith(".csv"):
            source = "all day files merged into one dataset"
        story.append(Paragraph(f"Source: {source}", STYLES["small"]))

        for task in ordered_tasks(tasks):
            task_models = tasks[task]
            block = [Paragraph(task, STYLES["h2"])]

            n_classes = max(len(r["confusion_matrix"]) for r in task_models.values())
            if n_classes < 2:
                block.append(Paragraph(
                    "<b>Warning:</b> the test set contains only one class, so these scores are "
                    "trivially 100% and do not measure classifier quality.", STYLES["warn"]))

            block += [metrics_comparison_table(task_models), Spacer(1, 8)]

            if n_classes > 6:
                # Large matrices are stacked full-width so the labels stay readable
                images = [[confusion_matrix_image(task_models[m], width=5.6 * inch)]
                          for m in sorted(task_models)]
                img_table = Table(images, colWidths=[7.3 * inch])
            else:
                images = [[confusion_matrix_image(task_models[m]) for m in sorted(task_models)]]
                img_table = Table(images, colWidths=[3.4 * inch] * len(images[0]))
            img_table.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"),
                                           ("VALIGN", (0, 0), (-1, -1), "TOP")]))
            block += [img_table,
                      Paragraph("Cell colour shows the share of each actual class (row); "
                                "numbers are raw counts.", STYLES["small"])]

            story.append(CondPageBreak(4.5 * inch))
            if n_classes > 6:
                story += block  # too tall to keep on one page
            else:
                story.append(KeepTogether(block))

            pc = per_class_table(task_models)
            if pc is not None:
                story += [Spacer(1, 6), Paragraph("Per-class metrics", STYLES["body"]),
                          Spacer(1, 3), pc]
            story.append(Spacer(1, 10))

    return story


def write_pdf_report(results, pdf_path, notes=None):
    if not results:
        raise ValueError("No results to write.")
    doc = SimpleDocTemplate(pdf_path, pagesize=letter,
                            leftMargin=0.6 * inch, rightMargin=0.6 * inch,
                            topMargin=0.8 * inch, bottomMargin=0.8 * inch,
                            title="Network Traffic Classification Results")
    doc.generated_on = f"Generated {datetime.now():%Y-%m-%d %H:%M}"
    doc.build(build_story(results, notes), onFirstPage=_decorate_page, onLaterPages=_decorate_page)
    print(f"Results written to {pdf_path}")


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "results.json"
    dst = sys.argv[2] if len(sys.argv) > 2 else "results.pdf"
    with open(src) as f:
        write_pdf_report(json.load(f), dst)
