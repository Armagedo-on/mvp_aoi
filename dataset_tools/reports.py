"""Rebuild the two Word documents after updating report text."""

import subprocess
from pathlib import Path

from docx import Document
from docx.shared import Cm, Pt


def build():
    for name in ("DATA_PREPARATION_REPORT_RU", "PRACTICE_REPORT_RU"):
        target = Path("docs") / (name + ".docx")
        subprocess.run(
            ["pandoc", "-f", "gfm", name + ".md", "-o", target.name],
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
            widths = [4.5] + [12.5 / max(1, n - 1)] * (n - 1)
            for column, width in zip(tab.columns, widths):
                column.width = Cm(width)
            for row in tab.rows:
                for cell, width in zip(row.cells, widths):
                    cell.width = Cm(width)
                    for paragraph in cell.paragraphs:
                        for run in paragraph.runs:
                            run.font.size = Pt(9)
        for im in doc.inline_shapes:
            scale = min(Cm(16.5) / im.width, Cm(14) / im.height)
            im.height = int(im.height * scale)
            im.width = int(im.width * scale)
        doc.save(target)
        print(target, len(doc.inline_shapes), len(doc.tables))


if __name__ == "__main__":
    build()
