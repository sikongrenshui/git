from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports" / "final_report.md"
OUTPUT = ROOT / "deliverables" / "分布式学习安全基础与前沿调研_技术报告.docx"
CONTENT_WIDTH_DXA = 9360
CJK_FONT = "Microsoft YaHei"


def set_run_font(run, *, size: float | None = None, bold: bool | None = None,
                 color: str | None = None, font: str = "Calibri") -> None:
    run.font.name = font
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), CJK_FONT)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color is not None:
        run.font.color.rgb = RGBColor.from_string(color)


def configure_style(style, *, size: float, color: str = "000000", bold: bool = False,
                    before: float = 0, after: float = 0, line: float = 1.0,
                    alignment=WD_ALIGN_PARAGRAPH.LEFT) -> None:
    style.font.name = "Calibri"
    style._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), CJK_FONT)
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor.from_string(color)
    p = style.paragraph_format
    p.space_before = Pt(before)
    p.space_after = Pt(after)
    p.line_spacing = line
    p.alignment = alignment
    p.widow_control = True


def add_custom_numbering(doc: Document, *, bullet: bool) -> int:
    numbering = doc.part.numbering_part.element
    abstract_ids = [int(x.get(qn("w:abstractNumId"))) for x in numbering.findall(qn("w:abstractNum"))]
    abstract_id = max(abstract_ids, default=-1) + 1
    abstract = OxmlElement("w:abstractNum")
    abstract.set(qn("w:abstractNumId"), str(abstract_id))
    multi = OxmlElement("w:multiLevelType")
    multi.set(qn("w:val"), "singleLevel")
    abstract.append(multi)
    level = OxmlElement("w:lvl")
    level.set(qn("w:ilvl"), "0")
    start = OxmlElement("w:start")
    start.set(qn("w:val"), "1")
    level.append(start)
    num_fmt = OxmlElement("w:numFmt")
    num_fmt.set(qn("w:val"), "bullet" if bullet else "decimal")
    level.append(num_fmt)
    lvl_text = OxmlElement("w:lvlText")
    lvl_text.set(qn("w:val"), "•" if bullet else "%1.")
    level.append(lvl_text)
    justification = OxmlElement("w:lvlJc")
    justification.set(qn("w:val"), "left")
    level.append(justification)
    ppr = OxmlElement("w:pPr")
    tabs = OxmlElement("w:tabs")
    tab = OxmlElement("w:tab")
    tab.set(qn("w:val"), "num")
    tab.set(qn("w:pos"), "540")
    tabs.append(tab)
    ppr.append(tabs)
    ind = OxmlElement("w:ind")
    ind.set(qn("w:left"), "540")
    ind.set(qn("w:hanging"), "280")
    ppr.append(ind)
    spacing = OxmlElement("w:spacing")
    spacing.set(qn("w:after"), "80")
    spacing.set(qn("w:line"), "290")
    spacing.set(qn("w:lineRule"), "auto")
    ppr.append(spacing)
    level.append(ppr)
    abstract.append(level)
    numbering.append(abstract)
    num_ids = [int(x.get(qn("w:numId"))) for x in numbering.findall(qn("w:num"))]
    num_id = max(num_ids, default=0) + 1
    num = OxmlElement("w:num")
    num.set(qn("w:numId"), str(num_id))
    ref = OxmlElement("w:abstractNumId")
    ref.set(qn("w:val"), str(abstract_id))
    num.append(ref)
    numbering.append(num)
    return num_id


def apply_numbering(paragraph, num_id: int) -> None:
    ppr = paragraph._p.get_or_add_pPr()
    num_pr = ppr.find(qn("w:numPr"))
    if num_pr is None:
        num_pr = OxmlElement("w:numPr")
        ppr.append(num_pr)
    ilvl = OxmlElement("w:ilvl")
    ilvl.set(qn("w:val"), "0")
    num = OxmlElement("w:numId")
    num.set(qn("w:val"), str(num_id))
    num_pr.extend([ilvl, num])


def configure_document(doc: Document) -> tuple[int, int]:
    section = doc.sections[0]
    configure_section_geometry(section)

    configure_style(doc.styles["Normal"], size=11, after=8, line=1.333,
                    alignment=WD_ALIGN_PARAGRAPH.JUSTIFY)
    configure_style(doc.styles["Heading 1"], size=16, color="2E74B5", bold=True,
                    before=18, after=10, line=1.0)
    configure_style(doc.styles["Heading 2"], size=13, color="2E74B5", bold=True,
                    before=12, after=6, line=1.0)
    configure_style(doc.styles["Heading 3"], size=12, color="1F4D78", bold=True,
                    before=8, after=4, line=1.0)
    configure_style(doc.styles["Caption"], size=9.5, color="5B6573", after=8,
                    line=1.0, alignment=WD_ALIGN_PARAGRAPH.CENTER)
    if "Code Inline" not in [s.name for s in doc.styles]:
        code = doc.styles.add_style("Code Inline", WD_STYLE_TYPE.CHARACTER)
        code.font.name = "Consolas"
        code.font.size = Pt(9.5)
        code._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), CJK_FONT)
    return add_custom_numbering(doc, bullet=True), add_custom_numbering(doc, bullet=False)


def configure_section_geometry(section) -> None:
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)


def add_running_header_footer(section, *, start_page: int = 1) -> None:
    section.header.is_linked_to_previous = False
    section.footer.is_linked_to_previous = False
    header = section.header.paragraphs[0]
    header.text = "分布式学习安全基础与前沿调研｜课程考核技术报告"
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    set_run_font(header.runs[0], size=8.5, color="667085")
    border = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    for key, value in [("val", "single"), ("sz", "4"), ("space", "4"), ("color", "D0D5DD")]:
        bottom.set(qn(f"w:{key}"), value)
    border.append(bottom)
    header._p.get_or_add_pPr().append(border)

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = footer.add_run("第 ")
    set_run_font(run, size=8.5, color="667085")
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    footer._p.append(fld)
    run = footer.add_run(" 页")
    set_run_font(run, size=8.5, color="667085")
    pg_num = OxmlElement("w:pgNumType")
    pg_num.set(qn("w:start"), str(start_page))
    section._sectPr.append(pg_num)


def add_inline(paragraph, text: str) -> None:
    token = re.compile(r"(\*\*.+?\*\*|`.+?`)")
    for part in token.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            run = paragraph.add_run(part[2:-2])
            set_run_font(run, bold=True)
        elif part.startswith("`") and part.endswith("`"):
            run = paragraph.add_run(part[1:-1])
            run.style = "Code Inline"
        else:
            run = paragraph.add_run(part)
            set_run_font(run)


def add_equation(doc: Document, text: str) -> None:
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(5)
    paragraph.paragraph_format.space_after = Pt(7)
    math_para = OxmlElement("m:oMathPara")
    math = OxmlElement("m:oMath")
    run = OxmlElement("m:r")
    props = OxmlElement("m:rPr")
    normal = OxmlElement("m:nor")
    props.append(normal)
    run.append(props)
    text_node = OxmlElement("m:t")
    text_node.text = text.strip()
    run.append(text_node)
    math.append(run)
    math_para.append(math)
    paragraph._p.append(math_para)


def set_cell_margins(cell) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for side, value in [("top", 80), ("bottom", 80), ("start", 120), ("end", 120)]:
        node = tc_mar.find(qn(f"w:{side}"))
        if node is None:
            node = OxmlElement(f"w:{side}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def style_table(table, widths: list[int]) -> None:
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    table.autofit = False
    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), str(CONTENT_WIDTH_DXA))
    tbl_w.set(qn("w:type"), "dxa")
    indent = tbl_pr.find(qn("w:tblInd"))
    if indent is None:
        indent = OxmlElement("w:tblInd")
        tbl_pr.append(indent)
    indent.set(qn("w:w"), "120")
    indent.set(qn("w:type"), "dxa")
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tbl_pr.append(layout)
    borders = parse_xml(
        r'<w:tblBorders %s>'
        r'<w:top w:val="single" w:sz="4" w:color="B8C2CC"/>'
        r'<w:left w:val="single" w:sz="4" w:color="B8C2CC"/>'
        r'<w:bottom w:val="single" w:sz="4" w:color="B8C2CC"/>'
        r'<w:right w:val="single" w:sz="4" w:color="B8C2CC"/>'
        r'<w:insideH w:val="single" w:sz="4" w:color="D8DEE6"/>'
        r'<w:insideV w:val="single" w:sz="4" w:color="D8DEE6"/>'
        r'</w:tblBorders>' % nsdecls("w")
    )
    tbl_pr.append(borders)
    grid = table._tbl.tblGrid
    for child in list(grid):
        grid.remove(child)
    for width in widths:
        col = OxmlElement("w:gridCol")
        col.set(qn("w:w"), str(width))
        grid.append(col)
    for row_index, row in enumerate(table.rows):
        for col_index, cell in enumerate(row.cells):
            cell.width = Inches(widths[col_index] / 1440)
            tc_w = cell._tc.get_or_add_tcPr().find(qn("w:tcW"))
            tc_w.set(qn("w:w"), str(widths[col_index]))
            tc_w.set(qn("w:type"), "dxa")
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            set_cell_margins(cell)
            if row_index == 0:
                shade = OxmlElement("w:shd")
                shade.set(qn("w:fill"), "F4F6F9")
                cell._tc.get_or_add_tcPr().append(shade)
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_after = Pt(3)
                paragraph.paragraph_format.line_spacing = 1.05
                for run in paragraph.runs:
                    set_run_font(run, size=9.2, bold=(row_index == 0))


def add_table(doc: Document, rows: list[list[str]]) -> None:
    ncols = len(rows[0])
    base, remainder = divmod(CONTENT_WIDTH_DXA, ncols)
    widths = [base + (1 if i < remainder else 0) for i in range(ncols)]
    if ncols == 2:
        widths = [3000, 6360]
    table = doc.add_table(rows=len(rows), cols=ncols)
    for r, values in enumerate(rows):
        for c, value in enumerate(values):
            paragraph = table.cell(r, c).paragraphs[0]
            paragraph.clear()
            add_inline(paragraph, value)
    style_table(table, widths)
    doc.add_paragraph().paragraph_format.space_after = Pt(1)


def add_figure(doc: Document, caption: str, relative_path: str) -> None:
    path = ROOT / relative_path
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    run.add_picture(str(path), width=Inches(6.35))
    cap = doc.add_paragraph(style="Caption")
    cap.add_run(caption)


def add_cover(doc: Document) -> None:
    doc.add_paragraph().paragraph_format.space_after = Pt(38)
    label = doc.add_paragraph()
    label.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = label.add_run("浙江大学项目考核｜技术报告")
    set_run_font(run, size=11, bold=True, color="2E74B5")
    label.paragraph_format.space_after = Pt(24)
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("分布式学习安全基础\n与前沿调研")
    set_run_font(run, size=26, bold=True, color="0B2545")
    title.paragraph_format.space_after = Pt(15)
    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run("从收敛证明、算法复现到拜占庭攻击与防御")
    set_run_font(run, size=14, color="475467")
    subtitle.paragraph_format.space_after = Pt(70)
    metadata = [
        ("指导教师", "赵成成"),
        ("提交人", "________________"),
        ("完成日期", "2026 年 8 月"),
        ("复现状态", "7 项测试通过｜5 随机种子｜真实数据复核"),
    ]
    table = doc.add_table(rows=len(metadata), cols=2)
    for r, (label_text, value) in enumerate(metadata):
        table.cell(r, 0).text = label_text
        table.cell(r, 1).text = value
    style_table(table, [2600, 6760])
    for row in table.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(2)
    note = doc.add_paragraph()
    note.alignment = WD_ALIGN_PARAGRAPH.CENTER
    note.paragraph_format.space_before = Pt(65)
    run = note.add_run("源任务文档保持原样；代码、数据、图表与论文原文均可追溯。")
    set_run_font(run, size=9.5, color="667085")


def parse_markdown(doc: Document, text: str, bullet_num: int, decimal_num: int) -> None:
    lines = text.splitlines()
    i = 0
    in_numbered_list = False
    current_decimal_num = decimal_num
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            in_numbered_list = False
            i += 1
            continue
        if line == "$$":
            in_numbered_list = False
            equation: list[str] = []
            i += 1
            while i < len(lines) and lines[i].strip() != "$$":
                equation.append(lines[i].strip())
                i += 1
            add_equation(doc, " ".join(equation))
            i += 1
            continue
        image_match = re.fullmatch(r"!\[(.+?)\]\((.+?)\)", line)
        if image_match:
            in_numbered_list = False
            add_figure(doc, image_match.group(1), image_match.group(2))
            i += 1
            continue
        if line.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:|-]+\|$", lines[i + 1].strip()):
            in_numbered_list = False
            rows = [[cell.strip() for cell in line.strip("|").split("|")]]
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([cell.strip() for cell in lines[i].strip().strip("|").split("|")])
                i += 1
            add_table(doc, rows)
            continue
        heading = re.match(r"^(#{1,3})\s+(.+)$", line)
        if heading:
            in_numbered_list = False
            level = len(heading.group(1))
            paragraph = doc.add_paragraph(style=f"Heading {level}")
            add_inline(paragraph, heading.group(2))
            continue_i = i + 1
            i = continue_i
            continue
        if line.startswith("- "):
            in_numbered_list = False
            paragraph = doc.add_paragraph()
            apply_numbering(paragraph, bullet_num)
            paragraph.paragraph_format.space_after = Pt(4)
            paragraph.paragraph_format.line_spacing = 1.208
            add_inline(paragraph, line[2:])
            i += 1
            continue
        numbered = re.match(r"^\d+\.\s+(.+)$", line)
        if numbered:
            if not in_numbered_list:
                current_decimal_num = add_custom_numbering(doc, bullet=False)
                in_numbered_list = True
            paragraph = doc.add_paragraph()
            apply_numbering(paragraph, current_decimal_num)
            paragraph.paragraph_format.space_after = Pt(4)
            paragraph.paragraph_format.line_spacing = 1.208
            add_inline(paragraph, numbered.group(1))
            i += 1
            continue
        paragraph = doc.add_paragraph()
        in_numbered_list = False
        if re.match(r"^\[\d+\]\s", line):
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
            paragraph.paragraph_format.line_spacing = 1.05
            paragraph.paragraph_format.space_after = Pt(7)
        add_inline(paragraph, line)
        i += 1


def audit(doc: Document) -> None:
    for section in doc.sections:
        assert section.page_width.twips == 12240
        assert section.page_height.twips == 15840
        assert all(value.twips == 1440 for value in [
            section.top_margin, section.bottom_margin, section.left_margin, section.right_margin
        ])
    assert doc.styles["Normal"].font.size.pt == 11
    assert doc.styles["Heading 1"].font.size.pt == 16
    for table in doc.tables:
        tbl_w = table._tbl.tblPr.find(qn("w:tblW"))
        assert tbl_w.get(qn("w:w")) == str(CONTENT_WIDTH_DXA)
        widths = [int(x.get(qn("w:w"))) for x in table._tbl.tblGrid.findall(qn("w:gridCol"))]
        assert sum(widths) == CONTENT_WIDTH_DXA
        for row in table.rows:
            assert sum(int(cell._tc.get_or_add_tcPr().find(qn("w:tcW")).get(qn("w:w"))) for cell in row.cells) == CONTENT_WIDTH_DXA


def main() -> None:
    doc = Document()
    bullet_num, decimal_num = configure_document(doc)
    add_cover(doc)
    body_section = doc.add_section(WD_SECTION.NEW_PAGE)
    configure_section_geometry(body_section)
    add_running_header_footer(body_section, start_page=1)
    parse_markdown(doc, SOURCE.read_text(encoding="utf-8"), bullet_num, decimal_num)
    audit(doc)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT)
    print(f"Saved {OUTPUT}")
    print(f"Paragraphs={len(doc.paragraphs)}, tables={len(doc.tables)}, figures=5")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Report build failed: {exc}", file=sys.stderr)
        raise
