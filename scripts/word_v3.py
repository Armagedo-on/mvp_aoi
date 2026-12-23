import subprocess
from pathlib import Path

from docx import Document
from docx.shared import Cm, Pt


def build():
    target = Path("docs/REPORT_DRAFT_RU_V3.docx")
    subprocess.run(
        ["pandoc", "-f", "gfm", target.with_suffix(".md").name, "-o", target.name],
        cwd=target.parent,
        check=True,
    )
    doc = Document(target)
    section = doc.sections[0]
    section.page_width = Cm(21)
    section.page_height = Cm(29.7)
    section.left_margin = section.right_margin = Cm(2)
    doc.styles["Normal"].font.size = Pt(11)
    for tab in doc.tables:
        tab.autofit = False
        n = len(tab.columns)
        widths = [5] + [12 / (n - 1)] * (n - 1)
        for col, w in zip(tab.columns, widths):
            col.width = Cm(w)
        for row in tab.rows:
            for c, w in zip(row.cells, widths):
                c.width = Cm(w)
                for p in c.paragraphs:
                    for r in p.runs:
                        r.font.size = Pt(9)
    for img in doc.inline_shapes:
        factor = min(Cm(16.4) / img.width, Cm(13) / img.height)
        img.height = int(img.height * factor)
        img.width = int(img.width * factor)
    doc.save(target)
    print(len(doc.tables), len(doc.inline_shapes))


if __name__ == "__main__":
    build()
