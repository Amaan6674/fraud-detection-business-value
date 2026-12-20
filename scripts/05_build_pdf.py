"""Step 5: build the report PDF from report/report.tex (LaTeX, IEEEtran), and the supplementary
tables from Markdown -> .docx (pandoc) -> .pdf (LibreOffice).

Layout only: A4, serif 10.5 pt, booktabs-style tables whose rows do not split
across pages, centred figures, page numbers. The text is never changed here.
"""

import re
import shutil
import subprocess
import sys

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

from fraudcost import config as C

REPORT = C.REPORT_DIR
# usage: 05_build_pdf.py [report.tex | markdown file] [output name]   (defaults: the report)
MD = (REPORT / (sys.argv[1] if len(sys.argv) > 1 else "report.tex")).resolve()
REF = REPORT / "reference.docx"
DOCX = REPORT / ((sys.argv[2] if len(sys.argv) > 2 else "Amaan_Shaikh_Fraud_Detection_Report") + ".docx")
PDF = DOCX.with_suffix(".pdf")
FONT = "Liberation Serif"
MAX_PAGES = 8


def need(tool):
    path = shutil.which(tool)
    if not path:
        sys.exit(f"'{tool}' not found. On macOS run: brew install pandoc && brew install --cask libreoffice")
    return path


def soffice():
    for cand in ("soffice", "/Applications/LibreOffice.app/Contents/MacOS/soffice"):
        if shutil.which(cand) or __import__("os").path.exists(cand):
            return cand
    sys.exit("LibreOffice not found. On macOS run: brew install --cask libreoffice")


def add_page_number(section):
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    for tag, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if tag:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), tag)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        run._r.append(el)
    run.font.size = Pt(9)


def make_reference():
    """pandoc's default reference.docx with A4 page, margins, serif fonts."""
    subprocess.run([need("pandoc"), "-o", str(REF), "--print-default-data-file",
                    "reference.docx"], check=True)
    doc = Document(REF)
    for sec in doc.sections:
        sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
        sec.left_margin = sec.right_margin = Cm(2.2)
        sec.top_margin = sec.bottom_margin = Cm(2.0)
    for st in doc.styles:
        if st.type == 1 and hasattr(st, "font"):           # paragraph styles
            st.font.name = FONT
            rpr = st.element.get_or_add_rPr()
            fonts = rpr.find(qn("w:rFonts"))
            if fonts is None:
                fonts = OxmlElement("w:rFonts")
                rpr.append(fonts)
            for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
                fonts.set(qn(a), FONT)
            fonts.attrib.pop(qn("w:asciiTheme"), None)
            fonts.attrib.pop(qn("w:hAnsiTheme"), None)
            if st.font.color is not None and st.name.startswith(("Heading", "Title", "Subtitle")):
                st.font.color.rgb = None
    sizes = {"Normal": 10.5, "Body Text": 10.5, "First Paragraph": 10.5, "Compact": 10.5,
             "Title": 17, "Subtitle": 11, "Heading 1": 12, "Heading 2": 11, "Heading 3": 10.5,
             "Author": 10.5, "Date": 10.5, "Abstract": 10.5, "Caption": 8.5,
             "Table Caption": 8.5, "Image Caption": 8.5, "Bibliography": 10}
    for name, size in sizes.items():
        st = next((s for s in doc.styles if s.name == name), None)
        if st is None:
            continue
        st.font.size = Pt(size)
        pf = st.paragraph_format
        if name in ("Body Text", "First Paragraph", "Compact", "Normal"):
            pf.space_after = Pt(5)
            pf.line_spacing = 1.08
        if name.startswith("Heading") or name == "Title":
            st.font.bold = True
            pf.space_before, pf.space_after = Pt(9), Pt(3)
        if name in ("Subtitle", "Author", "Date"):
            st.font.bold = False
    doc.save(REF)


def border(el_pr, edges, size=8):
    b = OxmlElement("w:tblBorders" if el_pr.tag == qn("w:tblPr") else "w:tcBorders")
    for e in ("top", "left", "bottom", "right", "insideH", "insideV"):
        x = OxmlElement(f"w:{e}")
        if e in edges:
            x.set(qn("w:val"), "single")
            x.set(qn("w:sz"), str(edges[e]))
            x.set(qn("w:color"), "000000")
        else:
            x.set(qn("w:val"), "nil")
        b.append(x)
    old = el_pr.find(b.tag)
    if old is not None:
        el_pr.remove(old)
    el_pr.append(b)


def polish(docx_path):
    doc = Document(docx_path)
    for sec in doc.sections:
        add_page_number(sec)
    for tbl in doc.tables:
        tbl.alignment = 1
        border(tbl._tbl.tblPr, {"top": 12, "bottom": 12})            # booktabs top/bottom rule
        for r, row in enumerate(tbl.rows):
            trpr = row._tr.get_or_add_trPr()
            trpr.append(OxmlElement("w:cantSplit"))
            for cell in row.cells:
                if r == 0:
                    border(cell._tc.get_or_add_tcPr(), {"bottom": 6})  # mid rule under header
                for p in cell.paragraphs:
                    # the report's tables stay on one page; long supplementary tables may break
                    p.paragraph_format.keep_with_next = r < len(tbl.rows) - 1 and MD.name == "report.md"
                    p.paragraph_format.space_after = Pt(0)
                    for run in p.runs:
                        run.font.size = Pt(8.5)
    for p in doc.paragraphs:
        if p._p.xpath(".//w:drawing"):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next = True
        if p.style.name in ("Image Caption", "Captioned Figure"):
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        if p.style.name == "Table Caption":
            p.paragraph_format.keep_with_next = True
    doc.save(docx_path)


def main_text_pages(pages: int) -> int:
    """Pages before the reference list: the page holding the 'References' heading counts
    only if body text precedes the heading on it. Falls back to all pages."""
    tool = shutil.which("pdftotext")
    if tool is None:
        return pages
    for i in range(1, pages + 1):
        txt = subprocess.run([tool, "-f", str(i), "-l", str(i), "-layout", str(PDF), "-"],
                             capture_output=True, text=True, check=True).stdout
        lines = [ln.strip() for ln in txt.splitlines()]
        if "References" in lines:
            before = [ln for ln in lines[:lines.index("References")] if ln and not ln.isdigit()]
            return i if before else i - 1
    return pages


def build_latex():
    """latexmk (pdflatex + BibTeX); the page limit applies to the main text, i.e. up to the
    label 'endofmaintext' at the end of the conclusion (references and appendices excluded)."""
    need("latexmk")
    job = DOCX.stem
    run = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error",
                          f"-jobname={job}", MD.name], cwd=REPORT, capture_output=True, text=True)
    log = (REPORT / f"{job}.log").read_text(errors="ignore")
    if run.returncode != 0:
        print(run.stdout[-3000:])
        sys.exit("LaTeX build failed")
    aux = (REPORT / f"{job}.aux").read_text()
    m = re.search(r"\\newlabel\{endofmaintext\}\{\{[^}]*\}\{(\d+)\}", aux)
    main_pages = int(m.group(1)) if m else -1
    info = subprocess.run(["pdfinfo", str(PDF)], capture_output=True, text=True).stdout
    pages = int(re.search(r"Pages:\s+(\d+)", info).group(1)) if "Pages:" in info else -1
    over = re.findall(r"^(Overfull \\hbox .*)\n(.*)", log, re.M)
    overfull = len(over)
    for head, ctx in over:
        print("  ", head, "|", ctx[:90])
    undefined = len(re.findall(r"undefined", log))
    print(f"PDF: {PDF}  pages={pages} (main text {main_pages})  overfull hboxes={overfull}  "
          f"undefined refs/citations={undefined}")
    subprocess.run(["latexmk", "-c", f"-jobname={job}", MD.name], cwd=REPORT, capture_output=True)
    ok = 0 < main_pages <= MAX_PAGES and undefined == 0
    print("layout check:", "PASS" if ok else "FAIL", f"(need <= {MAX_PAGES} main-text pages, no undefined references)")
    sys.exit(0 if ok else 1)


def main():
    if MD.suffix == ".tex":
        return build_latex()
    pandoc = need("pandoc")
    make_reference()
    subprocess.run([pandoc, str(MD), "-o", DOCX.name, "--reference-doc", REF.name,
                    "--resource-path", "."], cwd=REPORT, check=True)
    polish(DOCX)
    subprocess.run([soffice(), "--headless", "--convert-to", "pdf", "--outdir", str(REPORT),
                    str(DOCX)], check=True, capture_output=True)
    raw = PDF.read_bytes()
    pages = len(re.findall(rb"/Type\s*/Page[^s]", raw))
    images = len(re.findall(rb"/Subtype\s*/Image", raw))
    main_pages = main_text_pages(pages)
    print(f"PDF: {PDF}  pages={pages} (main text {main_pages})  images={images}")
    if MD.name != "report.md":                 # supplementary tables: no page limit
        return
    n_fig = MD.read_text().count("![")
    # the page limit applies to the main text; references and appendices are excluded
    ok = main_pages <= MAX_PAGES and images >= n_fig
    print("layout check:", "PASS" if ok else "FAIL",
          f"(need <= {MAX_PAGES} main-text pages and {n_fig} figures)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
