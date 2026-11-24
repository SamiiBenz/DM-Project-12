"""Builds report/Project12_Report.docx (editable Word version). It reuses the content of build_report.py (run: python report/build_report_docx.py)"""
import os, re, html
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(ROOT, "report", "build_report.py"), encoding="utf-8").read()
src = src[:src.index("doc = SimpleDocTemplate")]          # content only, no PDF build
g = {"__file__": os.path.join(ROOT, "report", "build_report.py")}
exec(compile(src, "build_report", "exec"), g)
S = g["S"]
from reportlab.platypus import Paragraph, Spacer, Image, Table, PageBreak
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

d = Document()
sec = d.sections[0]; sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2); sec.top_margin = Cm(1.8); sec.bottom_margin = Cm(2)
st = d.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(11); st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
for name, size, col in (("Heading 1", 16, "14233A"), ("Heading 2", 13, "1F6FEB")):
    h = d.styles[name]; h.font.name = "Calibri"; h.font.size = Pt(size); h.font.bold = True; h.font.color.rgb = RGBColor.from_string(col)
    h.element.rPr.rFonts.set(qn("w:ascii"), "Calibri"); h.element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")

TAG = re.compile(r"<(/?)(b|i|u|super|sub|font|br)\b([^>]*)>")
def add_runs(par, markup, size=None, color=None, bold=False, italic=False):
    state = {"b": bold, "i": italic, "u": False, "super": False, "sub": False}; fcol = [color]
    pos = 0
    def emit(t):
        t = html.unescape(t)
        if not t: return
        r = par.add_run(t); r.bold = state["b"]; r.italic = state["i"]; r.underline = state["u"]
        r.font.superscript = state["super"]; r.font.subscript = state["sub"]
        if size: r.font.size = Pt(size)
        if fcol[-1]: r.font.color.rgb = RGBColor.from_string(fcol[-1])
    for m in TAG.finditer(markup):
        emit(markup[pos:m.start()]); pos = m.end(); close, tag, attrs = m.groups()
        if tag == "br": par.add_run().add_break(); continue
        if tag == "font":
            if close: fcol.pop()
            else:
                c = re.search(r"color=['\"]#?([0-9A-Fa-f]{6})", attrs); fcol.append(c.group(1) if c else fcol[-1])
            continue
        state[tag] = not close
    emit(markup[pos:])

def shade(par=None, cell=None, fill="FFF6DD"):
    el = (par._p.get_or_add_pPr() if par is not None else cell._tc.get_or_add_tcPr()); sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), fill); el.append(sh)
def border(par, color="E0B84A"):
    pPr = par._p.get_or_add_pPr(); b = OxmlElement("w:pBdr")
    for side in ("top", "left", "bottom", "right"):
        e = OxmlElement(f"w:{side}"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "6"); e.set(qn("w:space"), "4"); e.set(qn("w:color"), color); b.append(e)
    pPr.append(b)

def plain(par_obj): return par_obj.text

def add_par(p):
    sn = p.style.name; txt = p.text
    if sn == "H1": par = d.add_paragraph(style="Heading 1"); add_runs(par, txt); return
    if sn == "H2": par = d.add_paragraph(style="Heading 2"); add_runs(par, txt); return
    if sn == "BUL" or getattr(p, "bulletText", None):
        par = d.add_paragraph(style="List Bullet"); add_runs(par, txt); par.paragraph_format.space_after = Pt(3); return
    par = d.add_paragraph()
    if sn == "EQ": par.alignment = WD_ALIGN_PARAGRAPH.CENTER; add_runs(par, txt, italic=True)
    elif sn == "CAP": par.alignment = WD_ALIGN_PARAGRAPH.CENTER; add_runs(par, txt, size=9, color="667385")
    elif sn == "NOTE": add_runs(par, txt); shade(par); border(par); par.paragraph_format.space_before = Pt(6); par.paragraph_format.space_after = Pt(10)
    elif sn.startswith("t"):                                     # title-page paragraphs
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER; fs = p.style.fontSize
        add_runs(par, txt, size=fs, bold=(sn == "t1"), color={"t0": "667385", "t4": "667385", "t1": "14233A"}.get(sn))
    else: add_runs(par, txt); par.paragraph_format.space_after = Pt(6)

def add_table(t):
    rows = t._cellvalues; n = len(rows[0]); tab = d.add_table(rows=len(rows), cols=n); tab.style = "Table Grid"; tab.alignment = WD_TABLE_ALIGNMENT.CENTER; tab.autofit = False
    widths = getattr(t, "_colWidths", None)
    if widths:
        for j, w in enumerate(widths): tab.columns[j].width = Pt(w)
    for i, r in enumerate(rows):
        for j, c in enumerate(r):
            cell = tab.cell(i, j); cell.text = ""; par = cell.paragraphs[0]; par.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 and False else WD_ALIGN_PARAGRAPH.CENTER
            if widths and widths[j]: cell.width = Pt(widths[j])
            head = (i == 0)
            add_runs(par, c.text, size=9.5, bold=head, color="FFFFFF" if head else None)
            if head: shade(cell=cell, fill="14233A")
    d.add_paragraph().paragraph_format.space_after = Pt(2)

first = True
for f in S:
    if isinstance(f, Paragraph): add_par(f)
    elif isinstance(f, Image):
        par = d.add_paragraph(); par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.add_run().add_picture(f.filename, width=Pt(f.drawWidth))
    elif isinstance(f, Table): add_table(f)
    elif isinstance(f, PageBreak): d.add_page_break()
    elif isinstance(f, Spacer): d.add_paragraph().paragraph_format.space_after = Pt(max(0, f.height - 12))
# page numbers in footer
fp = sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = fp.add_run("Project 12 - Environmental Surveillance & Air Quality  |  Page "); r.font.size = Pt(8)
r2 = fp.add_run(); r2.font.size = Pt(8)
for tag, txt in (("begin", None), (None, "PAGE"), ("end", None)):
    if tag: e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), tag)
    else: e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt
    r2._r.append(e)
d.core_properties.title = "Project 12 - Environmental Surveillance & Air Quality"; d.core_properties.author = "BENZETTA Sami, BOUCHATAL Zakaria, HASSINE Imane"
out = os.path.join(ROOT, "report", "Project12_Report.docx"); d.save(out); print("docx written")
