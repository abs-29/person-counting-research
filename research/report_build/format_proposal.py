from copy import deepcopy
from pathlib import Path
import re
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'tmp/proposal'
SOURCE = OUT / 'proposal_unformatted.docx'
TARGET = OUT / 'PersonCount_Project_Proposal.docx'
doc = Document(SOURCE)

def font(run, size=None, bold=None):
    run.font.name='Times New Roman'
    run.font.color.rgb=RGBColor(0,0,0)
    if size is not None: run.font.size=Pt(size)
    if bold is not None: run.bold=bold
    rf=run._element.get_or_add_rPr().get_or_add_rFonts()
    for key in ['asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme']:
        rf.attrib.pop(qn('w:'+key),None)
    for key in ['ascii','hAnsi','eastAsia','cs']:
        rf.set(qn('w:'+key),'Times New Roman')

for name in ['Normal','Heading 1','Heading 2','Title','List Bullet','List Number','Footer']:
    st=doc.styles[name]
    st.font.name='Times New Roman'
    st.font.size=Pt(12)
    st.font.color.rgb=RGBColor(0,0,0)
    pf=st.paragraph_format
    pf.line_spacing=1.08
    pf.space_before=Pt(0)
    pf.space_after=Pt(6)
    pf.widow_control=True
    rf=st.element.get_or_add_rPr().get_or_add_rFonts()
    for key in ['asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme']:
        rf.attrib.pop(qn('w:'+key),None)
for level,size in [(1,14),(2,12)]:
    st=doc.styles[f'Heading {level}']
    st.font.size=Pt(size); st.font.bold=True
    st.paragraph_format.space_before=Pt(12 if level==1 else 9)
    st.paragraph_format.space_after=Pt(6)
    st.paragraph_format.keep_with_next=True
    st.paragraph_format.keep_together=True
    st.paragraph_format.line_spacing=1

# Define native lists with explicit tab stops and hanging indents.
numbering=doc.part.numbering_part.element
def new_list(kind):
    abstract_ids=[int(x.get(qn('w:abstractNumId'))) for x in numbering.findall(qn('w:abstractNum'))]
    aid=max(abstract_ids+[0])+1
    a=OxmlElement('w:abstractNum'); a.set(qn('w:abstractNumId'),str(aid))
    ml=OxmlElement('w:multiLevelType'); ml.set(qn('w:val'),'singleLevel'); a.append(ml)
    lvl=OxmlElement('w:lvl'); lvl.set(qn('w:ilvl'),'0')
    for tag,val in [('start','1'),('numFmt',kind),('lvlText','%1.' if kind=='decimal' else '\u2022'),('lvlJc','left')]:
        e=OxmlElement('w:'+tag); e.set(qn('w:val'),val); lvl.append(e)
    pp=OxmlElement('w:pPr')
    tabs=OxmlElement('w:tabs'); tab=OxmlElement('w:tab')
    tab.set(qn('w:val'),'num'); tab.set(qn('w:pos'),'330'); tabs.append(tab); pp.append(tabs)
    ind=OxmlElement('w:ind'); ind.set(qn('w:left'),'330'); ind.set(qn('w:hanging'),'330'); pp.append(ind)
    lvl.append(pp)
    rp=OxmlElement('w:rPr'); rf=OxmlElement('w:rFonts')
    rf.set(qn('w:ascii'),'Times New Roman'); rf.set(qn('w:hAnsi'),'Times New Roman'); rp.append(rf); lvl.append(rp)
    a.append(lvl); numbering.append(a)
    nid=max([int(x.get(qn('w:numId'))) for x in numbering.findall(qn('w:num'))]+[0])+1
    num=OxmlElement('w:num'); num.set(qn('w:numId'),str(nid))
    ai=OxmlElement('w:abstractNumId'); ai.set(qn('w:val'),str(aid)); num.append(ai); numbering.append(num)
    return nid

def set_list(par,nid):
    pp=par._p.get_or_add_pPr()
    for old in pp.findall(qn('w:numPr')): pp.remove(old)
    np=OxmlElement('w:numPr')
    for tag,val in [('ilvl','0'),('numId',str(nid))]:
        e=OxmlElement('w:'+tag); e.set(qn('w:val'),val); np.append(e)
    pp.append(np)
    par.paragraph_format.left_indent=Inches(330/1440)
    par.paragraph_format.first_line_indent=Inches(-330/1440)
    par.paragraph_format.tab_stops.add_tab_stop(Inches(330/1440))

paras=doc.paragraphs
breaks=[p for p in paras if p._p.xpath('.//w:br[@w:type="page"]')]
cover_end=paras.index(breaks[0]) if False else next(i for i,p in enumerate(paras) if p._p is breaks[0]._p)
bullet_id=new_list('bullet')
number_id=None

for idx,para in enumerate(paras):
    pf=para.paragraph_format
    pf.left_indent=Inches(0); pf.right_indent=Inches(0); pf.first_line_indent=Inches(0)
    pf.widow_control=True
    pf.keep_together=False
    if idx<=cover_end: continue
    if para._p.xpath('.//w:br[@w:type="page"]'):
        pf.space_before=Pt(0); pf.space_after=Pt(0); pf.line_spacing=Pt(1)
        for r in para.runs: font(r,1)
        continue
    if para.style.name.startswith('Heading'):
        para.alignment=WD_ALIGN_PARAGRAPH.LEFT
        pf.space_before=None; pf.space_after=None; pf.line_spacing=None
        for r in para.runs: font(r,None,True); r.font.size=None
        continue
    for r in para.runs: font(r,12)
    pf.space_before=Pt(0); pf.space_after=Pt(6); pf.line_spacing=1.08
    para.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
    if para.style.name=='List Bullet':
        set_list(para,bullet_id)
        para.alignment=WD_ALIGN_PARAGRAPH.LEFT
        pf.space_after=Pt(5)
    elif re.match(r'^\d+\. ',para.text):
        n=int(para.text.split('.',1)[0])
        if n==1 or number_id is None: number_id=new_list('decimal')
        first=para.runs[0]
        first.text=re.sub(r'^\d+\. ','',first.text)
        set_list(para,number_id)
        para.alignment=WD_ALIGN_PARAGRAPH.LEFT
        pf.space_after=Pt(6)
    elif para.text=='Project Proposal':
        para.alignment=WD_ALIGN_PARAGRAPH.CENTER
        pf.space_after=Pt(9)
        for r in para.runs: font(r,18,True)
    elif para.text.startswith('Project Name:'):
        para.alignment=WD_ALIGN_PARAGRAPH.LEFT
        pf.space_after=Pt(9)
    elif para.text.startswith('['):
        para.alignment=WD_ALIGN_PARAGRAPH.LEFT
        pf.left_indent=Inches(.22); pf.first_line_indent=Inches(-.22)
        pf.line_spacing=1.05; pf.space_after=Pt(5)
        for r in para.runs: font(r,10.5)
    elif not para.text.strip():
        # A small spacer following a table, not a full empty body line.
        pf.space_after=Pt(2); pf.line_spacing=Pt(2)
        for r in para.runs: font(r,2)

# Align cover fields on fixed tab stops instead of centering unequal labels.
for para in paras[:cover_end]:
    text=para.text
    pf=para.paragraph_format
    pf.line_spacing=1.1
    pf.keep_with_next=True
    pf.keep_together=True
    if ':' in text and not text.startswith(('University:','Course:')):
        label=text.split(':',1)[0]+':'
        para.clear(); para.alignment=WD_ALIGN_PARAGRAPH.LEFT
        pf.left_indent=Inches(.8); pf.right_indent=Inches(.7)
        pf.tab_stops.clear_all()
        pf.tab_stops.add_tab_stop(Inches(2.45),WD_TAB_ALIGNMENT.LEFT)
        font(para.add_run(label),12,False)
        font(para.add_run('\t'+'_'*40),12,False)
        pf.space_after=Pt(12 if not label.startswith('Department') else 23)
    elif text.startswith('University:'):
        para.clear(); font(para.add_run('University: '+'_'*29),14,True)
        pf.space_after=Pt(38)
    elif text.startswith('Course:'):
        para.clear(); font(para.add_run('Course: '+'_'*29),12,False)
        pf.space_after=Pt(25)

for ti,t in enumerate(doc.tables):
    widths=[[1.65,5.05],[2.12,4.58],[1.8,.65,4.25]][ti]
    t.autofit=False; t.alignment=WD_TABLE_ALIGNMENT.CENTER
    pr=t._tbl.tblPr
    for tag in ['tblW','tblInd','tblCellMar','tblBorders','tblLayout']:
        for old in pr.findall(qn('w:'+tag)): pr.remove(old)
    w=OxmlElement('w:tblW'); w.set(qn('w:type'),'dxa'); w.set(qn('w:w'),str(round(6.7*1440))); pr.append(w)
    ind=OxmlElement('w:tblInd'); ind.set(qn('w:type'),'dxa'); ind.set(qn('w:w'),'0'); pr.append(ind)
    layout=OxmlElement('w:tblLayout'); layout.set(qn('w:type'),'fixed'); pr.append(layout)
    mar=OxmlElement('w:tblCellMar')
    for side,val in [('top',95),('bottom',95),('left',115),('right',115)]:
        e=OxmlElement('w:'+side); e.set(qn('w:w'),str(val)); e.set(qn('w:type'),'dxa'); mar.append(e)
    pr.append(mar)
    borders=OxmlElement('w:tblBorders')
    for side in ['top','left','bottom','right','insideH','insideV']:
        e=OxmlElement('w:'+side); e.set(qn('w:val'),'single'); e.set(qn('w:sz'),'5'); e.set(qn('w:color'),'A6A6A6'); borders.append(e)
    pr.append(borders)
    for ci,width in enumerate(widths): t.columns[ci].width=Inches(width)
    for ri,row in enumerate(t.rows):
        rp=row._tr.get_or_add_trPr()
        for old in rp.findall(qn('w:trHeight')): rp.remove(old)
        for ci,c in enumerate(row.cells):
            c.width=Inches(widths[ci])
            c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER if ri==0 or (ti==2 and ci==1) else WD_CELL_VERTICAL_ALIGNMENT.TOP
            cp=c._tc.get_or_add_tcPr()
            for tag in ['tcBorders','shd']:
                for old in cp.findall(qn('w:'+tag)): cp.remove(old)
            if ri==0:
                shade=OxmlElement('w:shd'); shade.set(qn('w:fill'),'E7E6E6'); cp.append(shade)
            for para in c.paragraphs:
                pf=para.paragraph_format
                pf.left_indent=Inches(0); pf.right_indent=Inches(0); pf.first_line_indent=Inches(0)
                pf.space_before=Pt(0); pf.space_after=Pt(0); pf.line_spacing=1.05
                pf.keep_with_next=(ri==0)
                pf.keep_together=True
                para.alignment=WD_ALIGN_PARAGRAPH.CENTER if ti==2 and ci==1 else WD_ALIGN_PARAGRAPH.LEFT
                for r in para.runs: font(r,11,ri==0)

# Give the cover its own section; begin content page numbering at 1.
final=doc.sections[-1]._sectPr
cover=deepcopy(final)
for b in breaks[0]._p.xpath('.//w:br'): b.getparent().remove(b)
breaks[0]._p.get_or_add_pPr().append(cover)
for old in final.findall(qn('w:titlePg')): final.remove(old)
for sec in [cover,final]:
    for old in sec.findall(qn('w:pgNumType')): sec.remove(old)
    pn=OxmlElement('w:pgNumType'); pn.set(qn('w:start'),'1'); sec.append(pn)
for section in doc.sections:
    for para in section.footer.paragraphs:
        para.alignment=WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.space_before=Pt(0); para.paragraph_format.space_after=Pt(0)
        for r in para.runs: font(r,10)

doc.save(TARGET)
print(TARGET)
print('Sections:',len(doc.sections),'Tables:',len(doc.tables))
