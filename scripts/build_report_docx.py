"""Build the Word version of the final report from reports/REPORT_ko.md.

Usage: python scripts/build_report_docx.py [input.md] [output.docx]
Requires python-docx (pip install python-docx). The markdown file stays the source of truth;
rerun this script after editing it or after new figures appear.
"""

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "reports/REPORT_ko.md"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "reports/REPORT_ko.docx"
KO_FONT, LATIN_FONT, MONO = "Malgun Gothic", "Calibri", "Consolas"
FIGURES = {
    1: "reports/figures/fig1_fixed_threshold.png",
    2: "reports/figures/fig2_data_split.png",
    3: "reports/figures/fig3_scoring_flow.png",
    4: "reports/figures/fig4_heatmap_6x3.png",
    5: "results/stat_compare/figures/amplitude_reduction.png",
    6: "results/stat_compare/figures/gain_vs_periodicity.png",
    7: "reports/figures/fig7_demo_series.png",
}
GRAY = RGBColor(0x66, 0x66, 0x66)


def set_fonts(run, size=None, mono=False):
    run.font.name = MONO if mono else LATIN_FONT
    rpr = run._element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.append(fonts)
    fonts.set(qn("w:eastAsia"), KO_FONT)
    if size:
        run.font.size = Pt(size)


def style_document(doc):
    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    for side in ("left_margin", "right_margin"):
        setattr(section, side, Cm(2.2))
    section.top_margin = section.bottom_margin = Cm(2.2)
    specs = {"Normal": (10.5, False), "Title": (18, True), "Heading 1": (14, True),
             "Heading 2": (12, True), "Heading 3": (11, True)}
    for name, (size, bold) in specs.items():
        st = doc.styles[name]
        st.font.name, st.font.size, st.font.bold = LATIN_FONT, Pt(size), bold
        st.font.color.rgb = RGBColor(0, 0, 0)
        rpr = st.element.get_or_add_rPr()
        fonts = rpr.find(qn("w:rFonts"))
        if fonts is None:
            fonts = OxmlElement("w:rFonts")
            rpr.append(fonts)
        fonts.set(qn("w:eastAsia"), KO_FONT)
        for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme"):
            fonts.attrib.pop(qn(attr), None)
        pf = st.paragraph_format
        pf.space_after = Pt(6 if name == "Normal" else 4)
        if name != "Normal":
            pf.space_before, pf.keep_with_next = Pt(12), True
        else:
            pf.line_spacing = 1.25


INLINE = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`|\[\^[^\]]+\]|\[[^\]]+\]\([^)]+\))")


def add_inline(par, text, size=None, color=None, italic=False):
    text = text.replace("\\\\", "\\")
    for piece in INLINE.split(text):
        if not piece:
            continue
        bold = mono = sup = False
        if piece.startswith("**") and piece.endswith("**"):
            piece, bold = piece[2:-2], True
        elif piece.startswith("`") and piece.endswith("`"):
            piece, mono = piece[1:-1], True
        elif piece.startswith("[^"):
            piece, sup = "*", True
        elif piece.startswith("[") and "](" in piece:
            piece = piece[1:piece.index("](")]
        run = par.add_run(piece)
        run.bold, run.italic = bold, italic
        run.font.superscript = sup
        set_fonts(run, size, mono)
        if color is not None:
            run.font.color.rgb = color


def figure(doc, text):
    """Placeholders look like `[그림 N: caption]`; embed the image when it exists."""
    match = re.match(r"\[그림 (\d+): (.*)\]", text)
    number, caption = int(match.group(1)), match.group(2)
    caption = re.sub(r",?\s*(results|reports)/\S+\.png", "", caption).strip(" ,")
    path = ROOT / FIGURES.get(number, "")
    if number in FIGURES and path.is_file():
        par = doc.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.add_run().add_picture(str(path), width=Cm(15.5))
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_inline(cap, f"그림 {number}. {caption}", size=9)
    else:
        par = doc.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_inline(par, f"[그림 {number} 자리: {caption}]", size=9, color=GRAY, italic=True)


def shade(cell, fill):
    tcpr = cell._element.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcpr.append(shd)


def table(doc, rows):
    cells = [[c.strip() for c in row.strip().strip("|").split("|")] for row in rows]
    header, body = cells[0], [r for r in cells[2:]]
    width = len(header)
    tab = doc.add_table(rows=1 + len(body), cols=width)
    tab.style = "Table Grid"
    tab.alignment = WD_TABLE_ALIGNMENT.CENTER
    numeric = re.compile(r"^[−+\-]?[\d.,]+%?$")
    for r, row in enumerate([header, *body]):
        for c in range(width):
            text = row[c] if c < len(row) else ""
            cell = tab.cell(r, c)
            par = cell.paragraphs[0]
            par.paragraph_format.space_after = Pt(0)
            par.paragraph_format.line_spacing = 1.0
            if r and numeric.match(text.replace("**", "")):
                par.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            add_inline(par, f"**{text}**" if r == 0 and text else text, size=8.5)
            if r == 0:
                shade(cell, "E8ECF2")
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def build():
    doc = Document()
    style_document(doc)
    lines = SRC.read_text().splitlines()
    i, in_code, code = 0, False, []
    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            if in_code:
                par = doc.add_paragraph()
                for k, text in enumerate(code):
                    run = par.add_run(text)
                    set_fonts(run, 8.5, mono=True)
                    if k < len(code) - 1:
                        run.add_break()
                code = []
            in_code = not in_code
            i += 1
            continue
        if in_code:
            code.append(line)
            i += 1
            continue
        stripped = line.strip()
        if not stripped:
            i += 1
            continue
        if stripped.startswith("|"):
            block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                block.append(lines[i])
                i += 1
            table(doc, block)
            continue
        if line.startswith("# "):
            par = doc.add_paragraph(style="Title")
            add_inline(par, line[2:], size=18)
        elif line.startswith("### "):
            add_inline(doc.add_paragraph(style="Heading 3"), line[4:])
        elif line.startswith("## "):
            add_inline(doc.add_paragraph(style="Heading 2" if re.match(r"## [A-Z]\.", line) else "Heading 1"), line[3:])
        elif line.startswith("> "):
            add_inline(doc.add_paragraph(), line[2:], size=9, color=GRAY, italic=True)
        elif re.match(r"^\[\^[^\]]+\]:", stripped):
            add_inline(doc.add_paragraph(), "* " + stripped.split(":", 1)[1].strip(), size=8.5, color=GRAY)
        elif re.fullmatch(r"`\[그림 \d+: .*\]`", stripped):
            figure(doc, stripped.strip("`"))
        elif re.match(r"^\s*[-*] ", line):
            add_inline(doc.add_paragraph(style="List Bullet"), re.sub(r"^\s*[-*] ", "", line))
        elif re.match(r"^\s*\d+\. ", line):
            add_inline(doc.add_paragraph(style="List Number"), re.sub(r"^\s*\d+\. ", "", line))
        else:
            # Inline figure placeholders at the end of a paragraph become their own block.
            match = re.search(r"\s*`(\[그림 \d+: [^`]*\])`\s*$", line)
            body = line[:match.start()] if match else line
            if body.strip():
                add_inline(doc.add_paragraph(), body.strip())
            if match:
                figure(doc, match.group(1))
        i += 1
    doc.save(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    build()
