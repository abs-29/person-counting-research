from pathlib import Path
import json
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'tmp' / 'proposal'
OUT.mkdir(parents=True, exist_ok=True)
doc = Document()
s = doc.sections[0]
s.page_width, s.page_height = Inches(8.5), Inches(11)
s.top_margin, s.bottom_margin = Inches(.8), Inches(.75)
s.left_margin, s.right_margin = Inches(.9), Inches(.9)
s.header_distance, s.footer_distance = Inches(.3), Inches(.3)
for name in ['Normal', 'Title', 'Heading 1', 'Heading 2', 'List Bullet', 'List Number']:
    st = doc.styles[name]
    st.font.name = 'Times New Roman'
    st.font.color.rgb = RGBColor(0, 0, 0)
    st.font.size = Pt(12)
    st.paragraph_format.line_spacing = 1.08
    st.paragraph_format.space_after = Pt(6)
    for rf in st.element.xpath('./w:rPr/w:rFonts'):
        for key in ['asciiTheme', 'hAnsiTheme', 'eastAsiaTheme', 'cstheme']:
            rf.attrib.pop(qn('w:'+key), None)
doc.styles['Heading 1'].font.size = Pt(15)
doc.styles['Heading 1'].paragraph_format.space_before = Pt(12)
doc.styles['Heading 2'].font.size = Pt(12)
doc.styles['Heading 2'].paragraph_format.space_before = Pt(8)
doc.styles['Title'].font.size = Pt(19)
for border in doc.styles['Title'].element.xpath('./w:pPr/w:pBdr/w:bottom'):
    border.set(qn('w:val'), 'nil')
s.different_first_page_header_footer = True
f = s.footer.paragraphs[0]
f.alignment = WD_ALIGN_PARAGRAPH.CENTER
fld = OxmlElement('w:fldSimple'); fld.set(qn('w:instr'), 'PAGE'); f._p.append(fld)
doc.core_properties.title = 'PersonCount: AI-Based Person Counting System - Project Proposal'
doc.core_properties.subject = 'Project proposal based on the supplied sample structure'
doc.core_properties.author = ''

def p(text='', bold=False, center=False, size=None, after=6):
    x=doc.add_paragraph()
    x.paragraph_format.space_after = Pt(after)
    if center: x.alignment=WD_ALIGN_PARAGRAPH.CENTER
    r=x.add_run(text); r.bold=bold
    if size: r.font.size=Pt(size)
    return x

def h(text, level=1): return doc.add_paragraph(text, f'Heading {level}')
def bullet(label, text):
    x=doc.add_paragraph(style='List Bullet')
    x.add_run(label+': ').bold=True; x.add_run(text)
    return x
def req(n, label, text):
    x=doc.add_paragraph()
    x.add_run(f'{n}. {label}: ').bold=True; x.add_run(text)
    return x
def table(headers, rows, widths):
    t=doc.add_table(rows=1, cols=len(headers)); t.autofit=False
    for i,w in enumerate(widths): t.columns[i].width=Inches(w)
    for i,header in enumerate(headers): t.rows[0].cells[i].text=header
    for row in rows:
        cells=t.add_row().cells
        for i,v in enumerate(row): cells[i].text=str(v)
    for ri,row in enumerate(t.rows):
        for ci,cell in enumerate(row.cells):
            cell.width=Inches(widths[ci])
            tcPr=cell._tc.get_or_add_tcPr()
            borders=OxmlElement('w:tcBorders')
            for side in ['top','left','bottom','right']:
                e=OxmlElement('w:'+side); e.set(qn('w:val'),'single'); e.set(qn('w:sz'),'4'); e.set(qn('w:color'),'B7B7B7'); borders.append(e)
            tcPr.append(borders)
            for para in cell.paragraphs:
                para.paragraph_format.space_after=Pt(5)
                para.paragraph_format.space_before=Pt(5)
                for r in para.runs: r.font.size=Pt(11); r.bold=(ri==0)
            if ri==0:
                sh=OxmlElement('w:shd'); sh.set(qn('w:fill'),'EDEDED'); tcPr.append(sh)
        trpr=row._tr.get_or_add_trPr()
        ns=OxmlElement('w:cantSplit'); trpr.append(ns)
    repeat=OxmlElement('w:tblHeader'); t.rows[0]._tr.get_or_add_trPr().append(repeat)
    p('', after=1)
    return t
def page(): doc.add_page_break()

# Cover follows the sample's centered academic arrangement. Unprovided details
# remain editable fields rather than copying the sample authors or institution.
p('University: __________________________________', center=True, bold=True, size=16, after=42)
p('Project Proposal', center=True, bold=True, size=20, after=14)
p('On', center=True, after=10)
p('Course: __________________________________', center=True, bold=True, after=28)
p('PersonCount', center=True, bold=True, size=20, after=8)
p('AI-Based Person Counting System', center=True, bold=True, size=17, after=34)
p('Submitted to', center=True, bold=True, size=14, after=12)
p('Supervisor Name: ______________________________', center=True, after=12)
p('Designation: __________________________________', center=True, after=12)
p('Department: __________________________________', center=True, after=30)
p('Submitted by', center=True, bold=True, size=14, after=12)
p('Name(s): _____________________________________', center=True, after=14)
p('Student ID(s): _________________________________', center=True, after=14)
p('Batch / Section: _______________________________', center=True, after=14)
p('Department: __________________________________', center=True, after=30)
p('Date of Submission: ___________________________', center=True, bold=True)
page()

p('Project Proposal', center=True, bold=True, size=18, after=8)
p('Project Name: PersonCount - AI-Based Person Counting System', bold=True)
h('1. Introduction: Why We Are Building This')
p('Counting people in photographs can support event documentation, classroom analysis, and crowd-related research. Manual counting takes time, especially when people are far away, partly hidden, or standing close together. A total without visible evidence is also difficult to check.')
p('We propose PersonCount, a web application that detects visible people in an image, draws a bounding box around each detection, and shows the total count. The user will select an image and run the analysis without adjusting model settings for each photograph. The application will also provide downloadable results for review.')
p('The core project will focus on still-image person counting. An optional appearance-based Male/Female classification module will be treated as a separate prediction task. Vision-language model (VLM) comparison will remain a research extension rather than a required feature of the first release.')
h('2. The Problems We Are Solving')
bullet('Time-consuming manual work', 'Counting each person by hand becomes difficult as scene complexity increases.')
bullet('Missed or repeated detections', 'Small, overlapping, or partially visible people can be missed; duplicate boxes can inflate the count.')
bullet('Difficult result verification', 'A number alone does not show which people were detected.')
bullet('Inconsistent settings', 'Changing detection thresholds for every image makes comparisons less reproducible.')
bullet('Limited portability', 'Research models often require Python setup, which can prevent ordinary users from trying them.')
h('3. Our Solution')
bullet('Automatic person counting', 'Use a pretrained person detector and count the final retained boxes.')
bullet('Visual evidence', 'Show numbered bounding boxes so users can inspect missed and duplicate detections.')
bullet('Multi-scale processing', 'Compare a standard scan with a higher-resolution scan to improve small-person detection, then merge duplicate boxes.')
bullet('Consistent and accessible operation', 'Freeze settings after validation and provide a browser interface with PNG, CSV, and JSON exports.')
page()

h('4. Software Requirements Specification (SRS)')
p('This section defines the expected behavior of the proposed application.')
h('A. What the System Must Do (Functional Requirements)', 2)
req(1, 'Select and validate an image', 'Accept JPEG, PNG, and WebP files; preview the image and show a clear message for unsupported, damaged, or oversized files.')
req(2, 'Detect and count people', 'Run the selected detector, retain person detections, remove duplicate boxes, and display the total. A successfully processed image with no detections must return zero.')
req(3, 'Apply a fixed inference policy', 'Use validation-selected confidence and merging settings consistently across images. Users should not need to tune a slider.')
req(4, 'Inspect visual results', 'Draw numbered bounding boxes and provide a larger image view for checking crowded or detailed regions.')
req(5, 'Display processing status', 'Show model-loading, processing, completion, and error states. Prevent conflicting actions while inference is running.')
req(6, 'Export results', 'Download an annotated PNG, a CSV of detections, and a JSON summary with counts, confidence scores, box coordinates, and model settings.')
req(7, 'Reset the analysis', 'Clear previous results when a new image is selected so that counts and exports always match the current image.')
req(8, 'Optional appearance classification', 'Predict Male/Female appearance labels for suitable person crops and show confidence. Poor-quality or uncertain crops should support an Unknown outcome. Total count must remain independent of classification success.')
h('B. How the System Should Behave (Non-Functional Requirements)', 2)
bullet('Usability', 'Provide a readable, responsive interface with a simple select, analyze, inspect, and download flow.')
bullet('Privacy', 'Run image inference locally in the browser; the core workflow should not upload selected photographs to an application server.')
bullet('Performance and compatibility', 'Measure model-loading and inference time on documented devices and browsers. Show progress instead of promising identical speed on every device.')
bullet('Reliability and reproducibility', 'Handle failed model loads and invalid inputs, and record model versions and frozen settings with experimental results.')
bullet('Prediction transparency', 'Explain that counts can be wrong in difficult scenes. Appearance labels are model estimates and do not establish a person\'s gender identity.')
page()

h('5. The Technology We Are Using (Tech Stack)')
p('The project will combine a Python research workflow with a JavaScript web interface. Model training and evaluation will be separated from browser deployment.')
table(['Component', 'Proposed technology and purpose'], [
('Frontend', 'HTML, CSS, JavaScript, and HTML5 Canvas for image selection, previews, and bounding-box visualization.'),
('Person detector', 'Ultralytics YOLO11n/YOLO11s candidates; compare model size, counting error, and runtime before final selection [1].'),
('Research and training', 'Python, PyTorch, Ultralytics, NumPy, and Pillow for dataset preparation, experiments, and model export.'),
('Browser inference', 'ONNX model export and ONNX Runtime Web with WebAssembly for local inference [2].'),
('Optional classifier', 'A separate lightweight image classifier using person crops and independently evaluated appearance labels.'),
('Hosting and exports', 'Vercel static hosting; downloadable PNG, CSV, and JSON files generated in the browser.'),
('Experiment records', 'Version-controlled code, dataset manifests, configuration files, saved predictions, and metric summaries.')
], [1.4,5.3])
h('Dataset and Evaluation Plan', 2)
p('The current local preparation manifest contains 25,949 unique labeled images: 21,184 training, 2,383 validation, and 2,382 test images. The pool includes COCO-linked images and Visual7W images matched to official COCO annotations. COCO provides instance annotations for object-recognition research [3]. These figures describe the current prepared dataset.')
p('We will preserve the recorded split assignments and check duplicate groups and annotation suitability. Validation images will guide model and threshold selection. Test images will not be used to tune settings. Existing public images may overlap a pretrained model\'s data, so evaluation will not be described as proof of performance on completely unseen scenes.')
p('Counting will be evaluated using exact-count accuracy, mean absolute error (MAE), and root mean squared error (RMSE). Detection recall, small-person recall where labels support it, and runtime will help explain errors and tradeoffs. The exported browser model will be checked separately against the Python implementation.')
p('The optional appearance classifier will require a separate labeled dataset and evaluation; person-count labels cannot validate it. No accuracy percentage is guaranteed in advance.')
page()

h('6. How the System Will Process an Image (Workflow)')
p('Each analysis will follow the same sequence from image selection to downloadable results.')
req(1, 'Select the image', 'The user chooses a photograph. The application validates its format and size, decodes it, and displays a preview.')
req(2, 'Prepare model inputs', 'Resize and pad the image while preserving its aspect ratio. Keep the transform so detected boxes can be mapped back to original image coordinates.')
req(3, 'Run person detection', 'Start with a standard-resolution pass. Compare a 640-pixel pass with a 1024-pixel detail pass during development, using only person-class outputs.')
req(4, 'Merge and count', 'Apply the frozen confidence policy, map boxes to the original image, and merge duplicate detections across scans. Count each final retained box once.')
req(5, 'Optional appearance analysis', 'Create suitable head-and-shoulder or person crops for the classifier. Store appearance labels and confidence separately from the detector\'s confidence.')
req(6, 'Display and export', 'Show the total and numbered boxes, then enable result downloads. If classification is included, present Unknown separately so category totals reconcile with detected people.')
h('Input and Output Rules', 2)
table(['Situation', 'Expected system behavior'], [
('Valid image with people', 'Show retained person boxes, total count, processing time, and available exports.'),
('Valid image without detected people', 'Show zero and allow the completed result to be exported.'),
('Invalid or oversized image', 'Show a clear validation message and request a supported image.'),
('Model or inference failure', 'Show an error; do not display a failed run as a successful zero count.'),
('Uncertain appearance prediction', 'Use Unknown and preserve the person in the total count.')
], [2.1,4.6])
h('Scope of the First Release', 2)
p('The first release will analyze individual still images. Video tracking, live CCTV, face recognition, identity matching, and automatic attendance records are outside this release. A research extension may compare detector counts with a direct VLM and a detector-assisted VLM under the same evaluation protocol. CountGD is a relevant separate text-and-exemplar counting baseline [4].')
page()

h('7. How We Will Build It (Development Plan)')
p('The following eight-week schedule is proposed and can be adjusted to the course deadline and available computing resources.')
table(['Phase', 'Weeks', 'Work and expected deliverable'], [
('1. Requirements and design', '1', 'Finalize scope, review the dataset manifest, and design the image-selection and results screens.'),
('2. Baseline and data checks', '2-3', 'Verify split integrity and labels, run pretrained detector baselines, and save per-image predictions.'),
('3. Model comparison', '4', 'Compare detector variants, single-scale and multi-scale policies; select settings using validation data. Attempt further fine-tuning if resources permit.'),
('4. Web integration', '5-6', 'Export the selected model to ONNX and connect local browser inference, overlays, inspection, and downloads.'),
('5. Verification', '7', 'Check browser/Python consistency, difficult images, empty scenes, invalid files, export correctness, and device runtime.'),
('6. Evaluation and delivery', '8', 'Freeze the final configuration, evaluate on the held-out test split, document limitations, and prepare the demonstration and report.')
], [1.55,.8,4.35])
h('Optional Extensions', 2)
p('If time and suitable data are available, we will evaluate the appearance classifier as a separate module. Direct VLM and detector-assisted VLM experiments will require additional compute and will be reported only when actually run. They are not prerequisites for delivering the core counting application.')
h('Expected Outcome', 2)
p('The project will deliver a usable person-counting web application, visual and structured exports, a reproducible evaluation record, and a project report. The report will explain observed counting errors and runtime tradeoffs rather than claim perfect accuracy. Further fine-tuning will be retained only if it improves the validation result.')
h('References', 2)
refs=[
'[1] Ultralytics. "Ultralytics YOLO11." Official model documentation. https://docs.ultralytics.com/models/yolo11/',
'[2] ONNX Runtime. "Web." Official documentation. https://onnxruntime.ai/docs/tutorials/web/',
'[3] T.-Y. Lin et al. "Microsoft COCO: Common Objects in Context." ECCV, 2014. https://arxiv.org/abs/1405.0312',
'[4] N. Amini-Naieni, T. Han, and A. Zisserman. "CountGD: Multi-Modal Open-World Counting." NeurIPS, 2024. https://arxiv.org/abs/2407.04619'
]
for ref in refs:
    x=p(ref, after=4)
    for r in x.runs: r.font.size=Pt(10)

target=OUT/'proposal_unformatted.docx'
doc.save(target)
(ROOT/'tmp'/'proposal'/'draft_text.txt').write_text('\n'.join(x.text for x in doc.paragraphs),encoding='utf-8')
print(target)
