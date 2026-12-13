import json
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.shared import Inches, Pt, RGBColor
from PIL import Image, ImageDraw, ImageFont


WORK = Path(__file__).resolve().parent
ROOT = WORK.parents[1]
RESULTS = ROOT / 'verification' / 'ieee-paper'
OUTPUT = ROOT / 'tmp' / 'ieee_personcount' / 'PersonCount_IEEE_Paper_Draft.docx'
COLUMN_WIDTH = 3.50


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def element(tag, **attributes):
    node = OxmlElement(f'w:{tag}')
    for key, value in attributes.items():
        node.set(qn(f'w:{key}'), str(value))
    return node


def add_style(document, name, size, *, align=WD_ALIGN_PARAGRAPH.LEFT,
              before=0, after=0, keep=False, bold=False, italic=False, indent=0):
    style = document.styles[name] if name in document.styles else document.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
    style.font.name = 'Times New Roman'
    fonts = style.element.get_or_add_rPr().rFonts
    for attribute in ('asciiTheme', 'hAnsiTheme', 'eastAsiaTheme', 'cstheme'):
        fonts.attrib.pop(qn(f'w:{attribute}'), None)
    style.font.color.rgb = RGBColor(0, 0, 0)
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.italic = italic
    text = style.paragraph_format
    text.alignment = align
    text.space_before = Pt(before)
    text.space_after = Pt(after)
    text.line_spacing = 1.0
    text.keep_with_next = keep
    text.widow_control = True
    text.first_line_indent = Inches(indent)
    text.left_indent = Inches(0)
    text.right_indent = Inches(0)
    return style


def set_columns(section, count):
    cols = section._sectPr.find(qn('w:cols'))
    cols.set(qn('w:num'), str(count))
    cols.set(qn('w:space'), '360')


def configure_document():
    d = Document()
    page = d.sections[0]
    page.page_width = Inches(8.5)
    page.page_height = Inches(11)
    page.top_margin = Inches(.75)
    page.bottom_margin = Inches(.84)
    page.left_margin = Inches(.625)
    page.right_margin = Inches(.625)
    center = WD_ALIGN_PARAGRAPH.CENTER
    justified = WD_ALIGN_PARAGRAPH.JUSTIFY
    add_style(d, 'Normal', 10, align=justified, after=3, indent=.13)
    title = add_style(d, 'Title', 23, align=center, after=9, keep=True)
    for rule in title.element.xpath('./w:pPr/w:pBdr'):
        rule.getparent().remove(rule)
    add_style(d, 'Paper Author', 10, align=center, after=10)
    add_style(d, 'Paper Abstract', 9, align=justified, after=6, bold=True)
    add_style(d, 'Paper Terms', 9, align=justified, after=3, bold=True)
    heading = add_style(d, 'Heading 1', 10, align=center, before=8, after=4, keep=True)
    heading.font.small_caps = True
    add_style(d, 'Heading 2', 10, before=5, after=3, keep=True, italic=True)
    add_style(d, 'Table Label', 8, align=center, before=4, after=1, keep=True)
    cap = add_style(d, 'Table Title', 8, align=center, after=4, keep=True)
    cap.font.small_caps = True
    add_style(d, 'Table Text', 8.5)
    add_style(d, 'Figure Drawing', 8, align=center, before=4, keep=True)
    add_style(d, 'Figure Caption', 8, before=3, after=4)
    ref = add_style(d, 'Paper Reference', 8, after=2, indent=-.19)
    ref.paragraph_format.left_indent = Inches(.19)
    ref.paragraph_format.tab_stops.add_tab_stop(Inches(.19))
    prop = d.core_properties
    prop.title = 'PersonCount: Evaluating Two-Scale Person Counting for In-Browser Inference'
    prop.subject = 'IEEE conference-style manuscript draft'
    prop.author = ''
    prop.last_modified_by = ''
    prop.keywords = 'person counting, object detection, YOLO11, ONNX'
    return d


def make_diagram(path):
    image = Image.new('RGB', (1050, 306), 'white')
    draw = ImageDraw.Draw(image)
    fonts = Path('C:/Windows/Fonts')
    regular = ImageFont.truetype(str(fonts / 'times.ttf'), 36)
    bold = ImageFont.truetype(str(fonts / 'timesbd.ttf'), 37)
    ink = '#171717'

    def box(bounds, label, is_bold=False):
        left, top, right, bottom = bounds
        draw.rounded_rectangle(bounds, radius=9, fill='#f7f7f7', outline=ink, width=3)
        draw.multiline_text(((left + right) / 2, (top + bottom) / 2), label,
                            font=bold if is_bold else regular, fill=ink, anchor='mm', align='center', spacing=4)

    def arrow(points):
        draw.line(points, fill=ink, width=4, joint='curve')
        x, y = points[-1]
        draw.polygon(((x, y), (x - 15, y - 9), (x - 15, y + 9)), fill=ink)

    box((5, 103, 184, 200), 'Photo')
    box((250, 34, 505, 130), 'YOLO11s\n640 px')
    box((250, 175, 505, 271), 'YOLO11s\n1024 px')
    box((581, 103, 784, 200), 'Merge\nboxes')
    box((852, 103, 1045, 200), 'Count +\nboxes', True)
    arrow([(184, 151), (215, 151), (215, 82), (249, 82)])
    arrow([(184, 151), (215, 151), (215, 223), (249, 223)])
    arrow([(505, 82), (542, 82), (542, 151), (580, 151)])
    arrow([(505, 223), (542, 223), (542, 151), (580, 151)])
    arrow([(784, 151), (851, 151)])
    image.crop((0, 29, 1050, 276)).save(path, dpi=(300, 300))


def results_tables():
    split = load_json(RESULTS / 'preparation_summary.json')
    labels = {'train': 'Training', 'validation': 'Validation', 'test': 'Held-out test'}
    table_1 = [['Split', 'Images', 'With people']]
    for key, label in labels.items():
        table_1.append([label, f"{split['splits'][key]:,}", f"{split['person_positive_images'][key]:,}"])
    table_1.append(['Total', f"{split['unique_labeled_images']:,}", f"{sum(split['person_positive_images'].values()):,}"])

    table_2 = [['Model', 'Conf.', 'Exact (%)', 'MAE', 'RMSE']]
    for run, label in [('final_test_pretrained_person_validation', 'Pretrained'),
                       ('final_test_cpu_pilot_validation', 'Fine-tuning pilot')]:
        row = load_json(RESULTS / f'{run}.json')
        table_2.append([label, f"{row['count_confidence']:.2f}", f"{row['exact_match_accuracy'] * 100:.2f}",
                        f"{row['mae']:.3f}", f"{row['rmse']:.3f}"])

    modes = load_json(RESULTS / 'fusion_replay.json')['modes']
    table_3 = [['Counting rule', 'Exact (%)', 'MAE', 'Crowd MAE']]
    for key, label in [('single', 'Single scale, 640'), ('archived', 'Two scales, original rule'),
                       ('replay', 'Two scales, current rule')]:
        all_images = modes[key]['all']
        crowded = modes[key]['crowded']
        table_3.append([label, f"{all_images['exact'] * 100:.2f}", f"{all_images['mae']:.3f}", f"{crowded['mae']:.3f}"])
    return {'I': (table_1, [1.65, .85, 1.0]), 'II': (table_2, [1.30, .46, .65, .51, .58]),
            'III': (table_3, [1.66, .63, .48, .73])}


def add_table(document, number, title, rows, widths):
    document.add_paragraph(f'TABLE {number}', 'Table Label')
    document.add_paragraph(title, 'Table Title')
    table = document.add_table(rows=len(rows), cols=len(widths))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    props = table._tbl.tblPr
    props.find(qn('w:tblW')).set(qn('w:w'), str(int(COLUMN_WIDTH * 1440)))
    props.find(qn('w:tblW')).set(qn('w:type'), 'dxa')
    borders = element('tblBorders')
    for edge in ('top', 'bottom'):
        borders.append(element(edge, val='single', sz=6, color='222222'))
    props.append(borders)
    margins = element('tblCellMar')
    for edge, size in [('top', 30), ('bottom', 28), ('left', 62), ('right', 62)]:
        margins.append(element(edge, w=size, type='dxa'))
    props.append(margins)
    for column, width in zip(table.columns, widths, strict=True):
        column.width = Inches(width)
    for row_index, (row, values) in enumerate(zip(table.rows, rows, strict=True)):
        row_props = row._tr.get_or_add_trPr()
        row_props.append(element('cantSplit'))
        if row_index == 0:
            row_props.append(element('tblHeader'))
        for index, (cell, value, width) in enumerate(zip(row.cells, values, widths, strict=True)):
            cell.width = Inches(width)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = cell.paragraphs[0]
            p.style = 'Table Text'
            p.paragraph_format.keep_with_next = row_index < len(rows) - 1
            if index:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            r = p.add_run(value)
            if row_index == 0:
                r.bold = True
                rule = element('tcBorders')
                rule.append(element('bottom', val='single', sz=4, color='333333'))
                cell._tc.get_or_add_tcPr().append(rule)


def hyperlink(paragraph, label, target):
    rel = paragraph.part.relate_to(target, RELATIONSHIP_TYPE.HYPERLINK, is_external=True)
    link = element('hyperlink')
    link.set(qn('r:id'), rel)
    run = element('r')
    chunk = element('t')
    chunk.text = label
    run.append(chunk)
    link.append(run)
    paragraph._p.append(link)


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    diagram = OUTPUT.parent / 'pipeline.png'
    make_diagram(diagram)
    document = configure_document()
    tables = results_tables()
    after_table = False
    for line in (WORK / 'manuscript.txt').read_text(encoding='utf-8').splitlines():
        kind, *content = line.split('|')
        if kind == 'TITLE':
            document.add_paragraph(content[0], 'Title')
        elif kind == 'AUTHOR':
            document.add_paragraph(content[0], 'Paper Author')
            section = document.add_section(WD_SECTION_START.CONTINUOUS)
            set_columns(section, 2)
            divider = document.paragraphs[-1]
            divider.paragraph_format.line_spacing = Pt(1)
            divider.paragraph_format.space_after = Pt(0)
        elif kind in {'ABSTRACT', 'KEYWORDS'}:
            abstract = kind == 'ABSTRACT'
            paragraph = document.add_paragraph(style='Paper Abstract' if abstract else 'Paper Terms')
            paragraph.add_run('Abstract—' if abstract else 'Index Terms—').italic = True
            paragraph.add_run(content[0])
        elif kind in {'H', 'U', 'S', 'P'}:
            styles = {'H': 'Heading 1', 'U': 'Heading 1', 'S': 'Heading 2', 'P': 'Normal'}
            if content[0].startswith('VI. Conclusion'):
                divider = document.add_paragraph()
                divider.paragraph_format.line_spacing = Pt(1)
                divider.paragraph_format.space_after = Pt(0)
                divider.add_run().add_break(WD_BREAK.COLUMN)
            paragraph = document.add_paragraph(content[0], styles[kind])
            if content[0].startswith('V. Discussion'):
                paragraph.paragraph_format.page_break_before = True
            if after_table:
                paragraph.paragraph_format.space_before = Pt(4)
                after_table = False
        elif kind == 'TABLE':
            number, title = content
            add_table(document, number, title, *tables[number])
            after_table = True
        elif kind == 'FIG':
            paragraph = document.add_paragraph(style='Figure Drawing')
            picture = paragraph.add_run().add_picture(str(diagram), width=Inches(3.25))
            picture._inline.docPr.set('descr', 'A photo enters the 640-pixel and 1024-pixel YOLO11s passes. The app merges their boxes and displays a count and boxes.')
            document.add_paragraph(f'Fig. {content[0]}. {content[1]}', 'Figure Caption')
        elif kind == 'R':
            number, citation, *links = content
            paragraph = document.add_paragraph(f'[{number}]\t{citation}', 'Paper Reference')
            if links:
                target = links[0]
                paragraph.add_run(': ')
                hyperlink(paragraph, target.removeprefix('https://'), target)
        else:
            raise ValueError(kind)
    document.save(OUTPUT)


if __name__ == '__main__':
    main()
