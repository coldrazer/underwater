"""Render writeup/paper.md to writeup/writeup.pdf (A4, one column, 3 cm margins, 10.5 pt serif).

The markup is a small Markdown subset: '# ' title, '## ' / '### ' headings, paragraphs, '- ' bullets,
'![caption](file)' figures, '| a | b |' tables (first row is the header, a 'Table N.' caption line
directly above), **bold**, *italic*, `code`. Lines starting with '%' are comments.
"""
from __future__ import annotations

import os
import re
import sys

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

HERE = os.path.dirname(os.path.abspath(__file__))
FD = "/usr/share/fonts/truetype/liberation/"
for name, f in [("Serif", "LiberationSerif-Regular.ttf"), ("Serif-B", "LiberationSerif-Bold.ttf"),
                ("Serif-I", "LiberationSerif-Italic.ttf"), ("Serif-BI", "LiberationSerif-BoldItalic.ttf"),
                ("Mono", "LiberationMono-Regular.ttf")]:
    pdfmetrics.registerFont(TTFont(name, FD + f))
pdfmetrics.registerFontFamily("Serif", normal="Serif", bold="Serif-B", italic="Serif-I", boldItalic="Serif-BI")

BODY = ParagraphStyle("body", fontName="Serif", fontSize=10, leading=12.5, alignment=TA_JUSTIFY, spaceAfter=4)
TITLE = ParagraphStyle("title", parent=BODY, fontName="Serif-B", fontSize=15, leading=18.5, alignment=TA_CENTER,
                       spaceAfter=4)
AUTH = ParagraphStyle("auth", parent=BODY, alignment=TA_CENTER, spaceAfter=8, fontSize=10)
H2 = ParagraphStyle("h2", parent=BODY, fontName="Serif-B", fontSize=11.5, leading=14, spaceBefore=6, spaceAfter=2.5,
                    alignment=0, keepWithNext=1)
H3 = ParagraphStyle("h3", parent=BODY, fontName="Serif-BI", fontSize=10, spaceBefore=3, spaceAfter=2, alignment=0,
                    keepWithNext=1)
CAP = ParagraphStyle("cap", parent=BODY, fontSize=8.8, leading=10.6, spaceAfter=6, alignment=TA_JUSTIFY)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=8.8, leading=10.4, alignment=0, spaceAfter=0)
CELLB = ParagraphStyle("cellb", parent=CELL, fontName="Serif-B")
BUL = ParagraphStyle("bul", parent=BODY, spaceAfter=1.5)
TEXT_W = A4[0] - 6 * cm


def inline(s):
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    s = re.sub(r"`([^`]+)`", r'<font name="Mono" size="8.8">\1</font>', s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", s)
    return s


def table(rows, caption):
    data = [[Paragraph(inline(c), CELLB if i == 0 else CELL) for c in r] for i, r in enumerate(rows)]
    n = len(rows[0])
    t = Table(data, colWidths=[TEXT_W * w for w in widths(rows)], repeatRows=1, hAlign="CENTER")
    t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
                           ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
                           ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("TOPPADDING", (0, 0), (-1, -1), 1.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6),
                           ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]))
    assert all(len(r) == n for r in rows), caption
    return KeepTogether([Paragraph(inline(caption), CAP), t, Spacer(1, 7)])


def widths(rows):
    lens = [max(min(len(r[j]), 60) for r in rows) + 4 for j in range(len(rows[0]))]
    tot = sum(lens)
    return [x / tot for x in lens]


def with_heading(story, block):
    """Pull a heading that would be left at the foot of a page into the block that follows it."""
    lead = []
    while story and isinstance(story[-1], Paragraph) and story[-1].style.name in ("h2", "h3"):
        lead.insert(0, story.pop())
    return KeepTogether(lead + [block]) if lead else block


def build(src, dst):
    lines = open(src, encoding="utf-8").read().splitlines()
    story, para, i = [], [], 0

    def flush():
        if para:
            story.append(Paragraph(inline(" ".join(para)), BODY))
            para.clear()

    while i < len(lines):
        ln = lines[i].rstrip()
        if ln.startswith("%"):
            i += 1
            continue
        if not ln:
            flush()
        elif ln.startswith("# "):
            flush(); story.append(Paragraph(inline(ln[2:]), TITLE))
        elif ln.startswith("@ "):
            flush(); story.append(Paragraph(inline(ln[2:]), AUTH))
        elif ln.startswith("## "):
            flush(); story.append(Paragraph(inline(ln[3:]), H2))
        elif ln.startswith("### "):
            flush(); story.append(Paragraph(inline(ln[4:]), H3))
        elif ln.startswith("!["):
            flush()
            m = re.match(r"!\[(.*)\]\((\S+)\)", ln)
            from reportlab.lib.utils import ImageReader
            path = os.path.join(HERE, m.group(2))
            w, h = ImageReader(path).getSize()
            img = Image(path, width=TEXT_W, height=TEXT_W * h / w)
            story.append(with_heading(story, KeepTogether([img, Spacer(1, 2), Paragraph(inline(m.group(1)), CAP)])))
        elif ln.startswith("- "):
            flush()
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                txt = lines[i][2:]
                while i + 1 < len(lines) and lines[i + 1].startswith("  "):
                    i += 1
                    txt += " " + lines[i].strip()
                items.append(ListItem(Paragraph(inline(txt), BUL), leftIndent=12))
                i += 1
            story.append(ListFlowable(items, bulletType="bullet", start="•", leftIndent=12, bulletFontSize=8))
            continue
        elif ln.startswith("Table ") and i + 1 < len(lines) and lines[i + 1].startswith("|"):
            flush()
            cap, rows = ln, []
            i += 1
            while i < len(lines) and lines[i].startswith("|"):
                r = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not set("".join(r)) <= set("-: "):
                    rows.append(r)
                i += 1
            story.append(with_heading(story, table(rows, cap)))
            continue
        else:
            para.append(ln.strip())
        i += 1
    flush()

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Serif", 8.5)
        canvas.drawCentredString(A4[0] / 2, 1.6 * cm, str(doc.page))
        canvas.restoreState()

    doc = SimpleDocTemplate(dst, pagesize=A4, leftMargin=3 * cm, rightMargin=3 * cm, topMargin=2.5 * cm,
                            bottomMargin=2.5 * cm, title="Finding added vessel energy in 15-minute band-level windows",
                            author="Christopher Guerrero (Zindi: coldrazer)")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return doc.page


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "paper.md")
    dst = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "writeup.pdf")
    print("pages", build(src, dst), dst)
