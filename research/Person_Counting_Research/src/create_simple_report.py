"""Create a plain-language report from actual saved experiments.

Run with python-docx installed, after select_deployment.py. No model runs here.
Render the resulting DOCX and inspect all pages before delivering its PDF.
"""
import json
import hashlib
from datetime import datetime
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT/'report'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def main():
    selection_path=PROJECT/'configs/deployment_selection_v3.json'
    if not selection_path.exists():selection_path=PROJECT/'configs/deployment_selection_v2.json'
    selection = read(selection_path)
    targets = read(PROJECT/'results/dataset/split_targets_v2.json')
    old_test = {name:read(PROJECT/'results/experiments'/run/'metrics.json') for name,run in [('Pretrained YOLO11n','final_test_pretrained_person_validation'),('One epoch CPU pilot','final_test_cpu_pilot_validation')]}
    selected = selection['selected']
    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Inches(8.27), Inches(11.69)
    section.top_margin = section.bottom_margin = Inches(0.68)
    section.left_margin = section.right_margin = Inches(0.75)
    normal = doc.styles['Normal']
    normal.font.name = 'Calibri'; normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(7)
    normal.paragraph_format.line_spacing = 1.12
    for name,size in [('Title',25),('Heading 1',17),('Heading 2',12)]:
        style=doc.styles[name]; style.font.name='Calibri';style.font.size=Pt(size);style.font.color.rgb=RGBColor(0,0,0)
        style.paragraph_format.space_before=Pt(10);style.paragraph_format.space_after=Pt(7)
    footer=section.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
    run=footer.add_run('Person Counting Research  |  ');run.font.size=Pt(9)
    field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
    markdown=[]

    def paragraph(text):
        doc.add_paragraph(text);markdown.append(text+'\n')

    def heading(text,level=1):
        p=doc.add_heading(text,level=level);markdown.append('#'*(level+1)+' '+text+'\n');return p

    def page(title):
        p=heading(title);p.paragraph_format.page_break_before=True

    def table(headers,rows,widths):
        tab=doc.add_table(rows=1,cols=len(headers));tab.autofit=False
        for col,width in zip(tab.columns,widths): col.width=Inches(width)
        for cell,header in zip(tab.rows[0].cells,headers): cell.text=str(header)
        repeat=OxmlElement('w:tblHeader');tab.rows[0]._tr.get_or_add_trPr().append(repeat)
        for row in rows:
            for cell,value in zip(tab.add_row().cells,row):cell.text=str(value)
        for ri,row in enumerate(tab.rows):
            avoid=OxmlElement('w:cantSplit');row._tr.get_or_add_trPr().append(avoid)
            for ci,cell in enumerate(row.cells):
                cell.width=Inches(widths[ci]);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
                props=cell._tc.get_or_add_tcPr()
                shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'E8EDF2' if ri==0 else ('F5F7F9' if ri%2==0 else 'FFFFFF'));props.append(shade)
                borders=OxmlElement('w:tcBorders')
                for side in ['top','left','bottom','right']:
                    edge=OxmlElement('w:'+side);edge.set(qn('w:val'),'single');edge.set(qn('w:sz'),'4');edge.set(qn('w:color'),'D9D9D9');borders.append(edge)
                props.append(borders)
                margins=OxmlElement('w:tcMar')
                for side in ['top','left','bottom','right']:
                    node=OxmlElement('w:'+side);node.set(qn('w:w'),'95');node.set(qn('w:type'),'dxa');margins.append(node)
                props.append(margins)
                for p in cell.paragraphs:
                    p.paragraph_format.space_after=Pt(3);p.paragraph_format.space_before=Pt(3)
                    if ci>0:p.alignment=WD_ALIGN_PARAGRAPH.CENTER
                    for run in p.runs:run.font.size=Pt(10);run.bold=ri==0
        markdown.append('| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+'\n'.join('| '+' | '.join(map(str,r))+' |' for r in rows)+'\n')
        doc.add_paragraph().paragraph_format.space_after=Pt(0)

    doc.add_paragraph('Person counting from images',style='Title')
    markdown.append('# Person counting from images\n')
    paragraph('A simple research report for a CSE student project\nUpdated 23 November 2026')
    heading('What this project does')
    paragraph('This project counts people in a photo. It draws a box around each detected person and adds the boxes to get the total. The aim is to make the count easy to use and easy to check. A box is evidence of what the model counted; it is not proof that the model is always correct.')
    paragraph(f"We tested a pretrained YOLO11n model, trained a small YOLO11n pilot for one epoch on 21,184 images, and then evaluated a pretrained YOLO11s model. The updated app uses {selected['name']} because it had the lowest validation MAE. Its fixed confidence threshold is {selected['confidence']:.2f}. A user does not change this value for each photo.")
    paragraph('The training pilot did not beat the original pretrained baseline. We report this result honestly. The new model comparison uses validation data. It is not a new independent test result. The project is not yet a completed comparison of direct VLM and hybrid systems.')
    heading('Our research question')
    paragraph('Can a detector count visible people with a single fixed setting and show which people it counted? We also ask whether a short fine-tuning run improves the pretrained model, and whether a larger pretrained detector helps on the same validation images.')
    heading('What male and female counts would mean')
    paragraph('The available COCO labels identify person boxes, not self-reported gender. We do not infer gender identity from a face, body, clothes or hairstyle. Male and Female fields stay blank when records are absent. If consented self-reported JSON is supplied, the app totals those labels separately. The records are tied to the image hash. The app cannot independently verify that the supplied labels are true; this is not image-based gender prediction.')
    heading('Related work in simple words')
    paragraph('The supplied review contains 25 references, and its comparison table covers 19 studies. TallyQA studies questions that need counting and reasoning [1]. LLaVA connects image understanding to a language model [2]. CountGD uses text or example objects to help locate what should be counted [3]. Our current YOLO detector is a practical box-based baseline, not a VLM [4]. These studies motivate a later comparison on the same images. Their published scores cannot be compared directly with ours because their tasks and datasets differ.')

    page('1  The images and labels')
    paragraph('A label is the answer attached to a training image. For our detector, it is a rectangle around a person. A photo with no annotated people has an empty person-label file. Ground truth in this study means the official benchmark annotation, not an automated prediction and not a perfect description of every real scene [5].')
    paragraph('The connected folder contains 47,300 Visual7W images. Many are resized versions of other photos. We matched official image IDs through Visual Genome metadata and checked dimensions and aspect ratios. COCO 2014 and 2017 labels agreed for the selected images. Local hashes helped detect duplicate files and aliases. We did not obtain an official remote checksum for every original photo, so ID matching is not a claim of byte-for-byte remote image verification.')
    paragraph('After exclusions and duplicate removal, 25,949 unique images had usable person labels. We excluded crowd regions with unknown exact instance counts, invalid boxes and possible cropped matches. We did not treat model predictions as labels.')
    table(['Set','Current images','Requested images'],[['Training','21,184','21,184'],['Validation','2,383','4,000'],['Test','2,382','4,000'],['Total','25,949','29,184']],[2.7,2,2])
    paragraph('Training images teach the model. Validation images help choose a model and settings. Test images measure the final frozen system. They should not be used for model selection. Related photos and duplicates stay in one set. Original COCO train2017 images stay in our training set; validation and test come from the eligible val2017 subset.')
    paragraph('The requested split needs 3,235 more unique verified images: 1,617 for validation and 1,618 for test. We have not created these labels. Moving 3,235 training images into these sets would expose evaluation to a model that has already seen them. The original completed experiment and its split remain unchanged.')
    heading('How to reach the requested split',2)
    paragraph('Use new eligible local images that are not duplicates of the current project images. Two reviewers should check all visible person boxes, count agreement and difficult cases. Keep a record of the source, image ID and reviews. Leave ambiguous crowd images out of exact-count scoring. Check duplicates against every current split before assigning 1,617 new validation images and 1,618 new test images. The full new test must remain unused while the next model is selected.')
    paragraph('Existing predictions cannot create verified ground truth. Non-COCO Visual7W images need appropriate official exhaustive annotations or human review; a filename alone cannot supply their person count.')

    page('2  Models and fixed settings')
    paragraph('Pretrained means the model learned from a dataset before our project. Fine-tuning means updating those learned weights using our labeled images. Evaluation only runs a model and measures its answers; it does not train that model. ONNX is a portable saved model format used by the browser app.')
    table(['Model','What actually ran'],[['YOLO11n pretrained','Validation and historical final test; no local fine-tuning.'],['YOLO11n CPU pilot','One completed epoch on all 21,184 training images; validation and historical final test.'],['YOLO11s pretrained','Full validation on 2,383 images at 640 and 1024 pixels; no local fine-tuning or new final test.'],['Direct LLaVA and hybrid','Runnable research code exists; experiments NOT RUN.']],[2.1,4.6])
    heading('Training setup',2)
    paragraph('The computer has an AMD Ryzen 5 4500U, about 16.5 GB RAM and no CUDA GPU. The completed CPU pilot used image size 320, batch size 16, one epoch, AdamW optimizer, learning rate 0.001, seed 42 and the first 10 layers frozen. An epoch is one pass through training images. A batch is a small group processed together. The learning rate controls the size of weight updates. Freezing layers keeps their weights unchanged.')
    paragraph('The pilot took about 51 minutes. It is a short execution experiment, not a fully tuned model. A weak result does not prove that longer fine-tuning cannot help. It also does not justify claiming an improvement. The new YOLO11s experiment is inference and validation, not a new training run.')
    heading('Why a threshold is needed',2)
    paragraph('A detector proposes many possible boxes. Each box has a score. The confidence threshold removes weak candidates. A low threshold can accept background mistakes and produce a very large count. A high threshold can remove real people. This score is not a guaranteed probability of being correct.')
    paragraph('NMS means non-maximum suppression. If several boxes describe the same person, NMS keeps the strongest one when the boxes overlap enough. The IoU value measures how much two boxes overlap. Our fixed NMS IoU is 0.70. Separate people can still overlap, so duplicate removal is a trade-off.')
    paragraph(f"For each single-scale candidate we checked confidence values 0.15, 0.25, 0.35 and 0.50 on the same validation images. We also compared fixed two-pass merge policies. Selection uses the lowest count MAE, then exact-match accuracy. A merged policy must lower MAE without lowering exact accuracy against the current app. The winner is {selected['name']}. All photos use the same frozen settings; there is no slider.")
    paragraph(f"For inference we resize the whole photo so its longest side is {selection['input_size']}, keep its shape, and pad to a multiple of 32. This is called letterboxing. We count only the person class, remove duplicate boxes and then show the total. The multiclass decoder checks the winning object class, so a car detection cannot be counted just because its person score is nonzero.")
    if selected.get('fusion'):paragraph('The updated app also scans at 1024 pixels and merges small detections using the fixed policy described next. It uses the same weights twice; this is not new training.')

    page('3  The measured results')
    paragraph('Validation results below come from saved actual predictions on the same 2,383 images. Each model uses its own best fixed threshold from the declared grid. Lower MAE and RMSE are better; higher exact-match accuracy and mAP are better. These are PyTorch validation measurements, not browser benchmark scores.')
    rows=[]
    for c in selection['candidates']:
        rows.append([c['name'],f"{c['confidence']:.2f}",f"{100*c['exact_match_accuracy']:.2f}%",f"{c['mae']:.4f}",f"{c['rmse']:.4f}"])
    table(['Model','Fixed conf','Exact count','MAE','RMSE'],rows,[2.35,0.95,1.25,1.05,1.1])
    paragraph(f"We selected {selected['name']}. Its validation exact-match accuracy is {100*selected['exact_match_accuracy']:.2f}% and its MAE is {selected['mae']:.4f}. These numbers support this selection within our validation set. They do not promise the same accuracy on a user's new photo or on a new independent dataset.")
    heading('Historical final test',2)
    paragraph('These older final results use 2,382 test images. The models and settings were frozen before this test. We preserve them as historical results; we did not claim that 4,000 images were tested. The new YOLO11s candidate has not been evaluated on a fresh final test.')
    table(['Model','Exact count','MAE','RMSE'],[[name,f"{100*m['exact_match_accuracy']:.2f}%",f"{m['mae']:.4f}",f"{m['rmse']:.4f}"] for name,m in old_test.items()],[2.65,1.4,1.3,1.35])
    table(['Model','Precision','Recall','mAP50','mAP50 to 95'],[[name,f"{m['precision_at_count_conf_and_iou_0_5']:.4f}",f"{m['recall_at_count_conf_and_iou_0_5']:.4f}",f"{m['map50']:.4f}",f"{m['map50_95']:.4f}"] for name,m in old_test.items()],[2.45,1.05,1,1,1.2])
    paragraph('The baseline beat the pilot. Among 1,231 test photos with people, exact accuracy was 57.27% for the baseline and 39.24% for the pilot. Empty photos make overall accuracy higher. Crowded scenes remain difficult.')
    paragraph('These images were held out from our fine-tuning. COCO-pretrained models may have used related images during model development. External testing is needed. No gender accuracy is claimed.')

    detail_path=PROJECT/'results/detail_comparison_v3.json'
    crop_path=PROJECT/'results/experiments/detail_crop_pilot_v3/metrics.json'
    if detail_path.exists() and crop_path.exists():
        detail=read(detail_path);crop=read(crop_path)
        page('4  Small people and clutter')
        paragraph('We tested every one of the 2,383 validation images at both 640 and 1024 pixels. A larger input can give the network more pixels per person. It also needs more processing time and memory. Upscaling cannot restore details that were never captured in the original photo, and it cannot reveal a fully hidden person.')
        paragraph('For a consistent comparison, a small person means a labeled box whose square-root area is below 32 pixels when the whole photo is scaled to a longest side of 640. A tiny person is below 16 pixels by the same rule. This is our fixed analysis definition, not a claim that these are the official COCO size groups. We match predictions to labels at IoU 0.50.')
        table(['Pipeline','Small recall','Tiny recall','Crowded MAE'],[[m['name'],f"{100*m['small_person_recall_iou50']:.2f}%",f"{100*m['tiny_person_recall_iou50']:.2f}%",f"{m['crowded_mae']:.4f}"] for m in detail['models']],[2.6,1.35,1.35,1.4])
        paragraph('Recall means the fraction of labeled people found. Crowded here means at least six labeled people in a photo. These measurements show what changes on difficult cases; the overall accuracy alone includes many easy zero-person images. This is still validation analysis, not a new external test.')
        if selected.get('fusion'):
            paragraph('The selected two-pass policy keeps a 640-pixel candidate if its score is at least 0.50 or a 1024-pixel detection supports it at score 0.15 and overlap above 0.50. It adds a distinct small 1024-pixel box at score 0.35 or above. Small added boxes use the fixed 32-pixel normalized area rule. We compared 24 fixed merge policies using real saved predictions from both full validation runs. The browser uses the same merge rules. No test labels were used.')
            paragraph('The new fusion precision and recall are recomputed from matched boxes. Its full mAP curve was not recomputed; single-pass mAP must not be reused as a fusion result.')
        base=crop['metrics']['full_640_count']['all'];tiled=crop['metrics']['full_plus_crops_count']['all']
        heading('Why we did not enable crops by default',2)
        paragraph(f"We also ran an exploratory crop experiment on 128 validation images, with 32 examples in each declared group: zero people, small people, crowds and other positive scenes. It used the full image plus four overlapping crops and an extra NMS merge. The full-image pipeline had MAE {base['mae']:.4f} and exact count {100*base['exact_match_accuracy']:.2f}%. The crop pipeline had MAE {tiled['mae']:.4f} and exact count {100*tiled['exact_match_accuracy']:.2f}%.")
        paragraph('Crops reduced some errors but increased false positives and lowered exact accuracy. This compares complete pipelines, including an extra merge, and does not isolate a crop effect. It is not a full-validation score. We did not deploy this crop pipeline [6].')
        heading('Checking the boxes',2)
        paragraph('The web app has a larger inspection preview with Zoom buttons. Zoom helps a person review small boxes; it does not run a new model or change the count. Real and partly hidden people can still be missed. A clear original-resolution image gives the system better evidence than a blurry screenshot or a very small thumbnail.')

    native_path=PROJECT/'results/deployment_onnx_comparison_v3.json'
    browser_path=PROJECT/'results/browser_detail_v3.json'
    if native_path.exists() and browser_path.exists():
        native=read(native_path);browser=read(browser_path)
        page('5  Checking the app pipeline')
        paragraph('The earlier table uses batched PyTorch validation. The app handles one image at a time. Its padding and resizing can differ. We therefore ran the exact deployed ONNX weights on all 2,383 validation images using single-image stride-32 padding at both resolutions. This was real CPU inference, not only a calculation from the earlier PyTorch predictions.')
        paragraph('The native check uses PIL image decoding, OpenCV bilinear resizing and ONNX Runtime on the CPU. The browser uses canvas resizing and ONNX Runtime Web with WASM. The geometry matches, but the pixels and floating-point results can differ. We keep these results separate.')
        table(['Native ONNX pipeline','Exact count','MAE','RMSE'],[[m['mode'].replace('_',' '),f"{100*m['exact_match_accuracy']:.2f}%",f"{m['mae']:.4f}",f"{m['rmse']:.4f}"] for m in native['models']],[2.65,1.4,1.3,1.35])
        table(['Native pipeline','Small recall','Tiny recall','Precision','Recall'],[[m['mode'].replace('_',' '),f"{100*m['small_recall_iou50']:.2f}%",f"{100*m['tiny_recall_iou50']:.2f}%",f"{m['precision_iou50']:.4f}",f"{m['recall_iou50']:.4f}"] for m in native['models']],[2.1,1.2,1.2,1.1,1.1])
        paragraph('For the 1,230 photos with people, native exact accuracy stayed at 60.33% in both pipelines. Their MAE fell from 0.7016 to 0.6724. The gain is limited; overall accuracy includes many empty photos.')
        heading('Actual browser diagnostic',2)
        paragraph('We also ran the web app on 32 difficult validation photos: the first eight photos in each of the four pre-existing crop-pilot groups. These photos were not selected because the new model succeeded. The browser ran each photo with the old single-scale and new two-pass policy. This small difficult subset is not a representative accuracy benchmark.')
        table(['Browser pipeline','Exact count','MAE','RMSE'],[[m['mode'].replace('_',' '),f"{100*m['exact_match_accuracy']:.2f}%",f"{m['mae']:.4f}",f"{m['rmse']:.4f}"] for m in browser['models']],[2.65,1.4,1.3,1.35])
        paragraph('On these 32 photos the average absolute error fell, but exact accuracy fell and RMSE increased. The result is mixed. We do not claim the browser has the full PyTorch validation accuracy, or that every difficult photo improves. Fully hidden people and a few-pixel body can still be missed.')
        paragraph('The Python and JavaScript merge functions also returned identical counts for all 2,383 pairs of saved PyTorch predictions. This checks the merge implementation, not image decoding or raw browser inference. Photos stayed on this PC; no photo POST requests occurred in the browser diagnostic.')

    page('6  How to read the numbers')
    paragraph('Exact-match count accuracy asks whether the whole photo count is exactly correct. If the real count is 5 and the model says 4, that photo is incorrect for exact match, even though most people may have been found.')
    paragraph('MAE is the mean absolute error. Take the size of each count mistake, ignoring whether it is too high or too low, and average the sizes. An MAE of 0.4 means an average absolute count error of 0.4 people per photo over the evaluated set. It does not mean every photo is wrong by 0.4.')
    paragraph('RMSE is the root mean square error. Square each mistake, average the squares, then take the square root. Squaring makes large mistakes matter more. This helps reveal occasional very bad counts.')
    paragraph('Signed bias averages the predicted count minus the real count. A negative value means the model tends to undercount. A positive value means it tends to overcount. Opposite errors can cancel, so bias alone is not enough.')
    heading('A small example for learning',2)
    table(['Image','Real count','Predicted count','Error'],[['A','2','2','0'],['B','4','3','-1'],['C','0','1','+1']],[1.25,1.7,2,1.75])
    paragraph('This example is made only to explain the formulas, not as a project result. One of three counts is correct, so exact accuracy is 33.33%. The absolute errors are 0, 1 and 1, so MAE is 2 divided by 3, or about 0.67. RMSE is the square root of 2 divided by 3, or about 0.82. Signed bias is zero, even though two counts are wrong.')
    heading('Detection measures',2)
    paragraph('A true positive is a predicted box matched to one labeled person. A false positive is a box with no valid person match. A false negative is a labeled person with no match. We match boxes at IoU 0.50, one prediction to one labeled box. Precision is the fraction of predicted boxes that are correct. Recall is the fraction of labeled people that were found.')
    paragraph('mAP summarizes the precision-recall curve over confidence levels. mAP50 uses an overlap requirement of 0.50. mAP50 to 95 averages stricter overlap requirements from 0.50 to 0.95. A correct total count can still have wrong boxes, so count accuracy and mAP measure different things. Precision and recall in the historical table use each model\'s frozen counting threshold.')
    heading('Why errors remain',2)
    paragraph('Small people, overlapping bodies, partial occlusion, reflections and unusual backgrounds can cause errors. Lowering the threshold for a difficult photo does not solve these problems reliably. It can add many false positives. We keep one policy and measure failures instead of changing the answer settings until the number looks right.')

    page('7  Using and reproducing the app')
    paragraph('Open the app, choose a JPEG, PNG or WebP photo, then press the count button. The app shows the person boxes, total count and processing time. Download the annotated PNG, box CSV or JSON result if needed. The JSON contains the fixed threshold, model hash and box coordinates so the result can be checked later.')
    paragraph('The browser downloads the ONNX model and ONNX Runtime Web. Inference runs on the device. Photos are not sent to our server. A larger model needs more download time and memory, especially on a phone. Browser canvas resizing and floating-point calculations can give small differences from the Python pipeline.')
    paragraph('The Male and Female fields count only supplied self-reported records. Download the selected image\'s JSON template, add consented records with unique IDs and allowed labels, and import it. Other and not-provided labels stay separate. A different image hash or duplicate ID is rejected. Changing the image clears the metadata. A mismatch with the model person count is shown, not silently corrected.')
    paragraph('Software checks cover letterboxing, person-class filtering, duplicate removal, weak-box rejection, actual browser inference, repeatability after reload, downloads and mobile layout. A few successful images prove functionality, not a new accuracy benchmark. The browser model is exported from the recorded selected checkpoint; its SHA-256 hash is checked before use.')
    heading('Run locally',2)
    paragraph('From the Vercel project root run: node scripts/verify_static.cjs. Then run: node --test tests/detector.test.mjs. Start a preview with: python -m http.server 4173 --bind 127.0.0.1 --directory public. Open http://127.0.0.1:4173 in the browser. Do not open index.html by double-clicking.')
    heading('Deploy on Vercel',2)
    paragraph('Import abs-29/person-counting-research. Set Root Directory to the repository root, not the research app folder. Use Framework Other, Build Command node scripts/verify_static.cjs and Output Directory public. vercel.json stores these settings. No API key or Python server is required. If Vercel asks for identity verification, the account owner must complete it.')
    heading('Reproduce the research',2)
    paragraph('Keep the existing local Person_Counting_Research folder with its verified data and manifests. Install the recorded training requirements in a virtual environment. Run src/check_split_targets.py to check current versus requested image counts. The recorded YOLO11s command is: python src/run_detector.py --weights model/yolo11s.pt --name pretrained_s_validation_v2 --split validation --device cpu --batch 4 --imgsz 640 --conf 0.25. A completed run is protected from accidental overwrite.')
    paragraph('Run python src/select_deployment.py --include-detail-run --output configs/deployment_selection_v3.json after validation, then python src/compare_multiscale.py and python src/compare_small_people.py. These read validation predictions only. Copy the selection into the web project and apply its verified inference policy. The existing dynamic ONNX model supports both image sizes; policy changes do not claim new training. The repository includes source and the browser model. It excludes the photo dataset and private local prediction archives.')
    paragraph('The higher-resolution run uses: python src/run_detector.py --weights model/yolo11s.pt --name yolo11s_1024_validation_v3 --split validation --device cpu --batch 2 --imgsz 1024 --conf 0.25. This command also refuses to overwrite its completed results.')

    page('8  Limits and next steps')
    paragraph('The project now uses a single fixed threshold and a validation-selected detector. This removes per-photo threshold adjustment. The actual CPU pilot is preserved, but a pretrained validation winner is identified honestly. The change improves the measured validation result when the selected candidate scores better; it is not proof of a new final-test gain.')
    paragraph('The requested 21,184 training, 4,000 validation and 4,000 test split is pending 3,235 additional verified images. The next full experiment must record those new labels and freeze the expanded test before model selection. Old training photos must not be relabeled as unseen test photos. All related versions of one source photo must remain together.')
    paragraph('A longer GPU fine-tuning study is still needed. Try a small declared matrix of learning rates and image sizes, save each epoch and choose using validation only. A prepared Colab notebook is available, but no connected GPU runtime was accessed during this update. Direct LLaVA, detector-assisted hybrid and external-domain evaluation are still NOT RUN.')
    paragraph('For a fair VLM comparison, every system should answer the same person-count question on the same images. Keep prompts, parsing rules, hardware and settings recorded. Compare count errors and runtime. Do not describe an unexecuted architecture as an experiment result.')
    paragraph('Male and female counts are not visual identity predictions. The optional importer adds up consented self-reported labels supplied by the user. Missing labels stay missing instead of being guessed. Its software tests use a synthetic metadata fixture, not a gender research dataset; no gender-classification accuracy is claimed. Counting a person correctly is different from knowing that person\'s identity.')
    heading('Conclusion',2)
    paragraph('We built and tested a person-counting system with visible boxes. The first fine-tuning pilot was weaker than the pretrained baseline. We therefore evaluated a larger detector and chose the app model using validation data. The app keeps one fixed setting for all photos. More independently verified images and further controlled experiments are needed before claiming a complete VLM comparison or reliable performance in every scene.')
    heading('References',2)
    for text in [
        '[1] Acharya, Kafle and Kanan. TallyQA: Answering Complex Counting Questions. AAAI 2019. https://arxiv.org/abs/1810.12440',
        '[2] Liu, Li, Wu and Lee. Visual Instruction Tuning. NeurIPS 2023. https://arxiv.org/abs/2304.08485',
        '[3] Amini-Naieni, Han and Zisserman. CountGD: Multi-Modal Open-World Counting. NeurIPS 2024. https://arxiv.org/abs/2407.04619',
        '[4] Ultralytics. YOLO11 documentation and prediction settings. https://docs.ultralytics.com/models/yolo11/ and https://docs.ultralytics.com/modes/predict/ (accessed 23 November 2026).',
        '[5] Lin et al. Microsoft COCO: Common Objects in Context. ECCV 2014. https://arxiv.org/abs/1405.0312',
        '[6] Ultralytics. Sliced inference guide. https://docs.ultralytics.com/guides/sahi-tiled-inference/ (accessed 23 November 2026). The project uses a custom fixed crop pilot, not a new Ultralytics tile API.',
        'Project sources: the supplied 9-page literature review and 2-page comparison table; verified split manifests; saved experiment predictions and metrics. Numerical project results are reproduced from these local artifacts.'
    ]:
        p=doc.add_paragraph(text);p.paragraph_format.space_after=Pt(5)
        for r in p.runs:r.font.size=Pt(9)
        markdown.append(text+'\n')
    OUT.mkdir(exist_ok=True)
    # Remove default template title rules; preserve table borders.
    for parent in [doc.styles.element, doc.element]:
        for border in parent.xpath('.//w:pBdr'):
            border.getparent().remove(border)
    target=OUT/'research_report_simple.docx';doc.save(target)
    (OUT/'research_report_simple.md').write_text('\n'.join(markdown),encoding='utf-8')
    sources=[selection_path,PROJECT/'results/dataset/split_targets_v2.json']+[PROJECT/'results/experiments'/r/'metrics.json' for r in ['final_test_pretrained_person_validation','final_test_cpu_pilot_validation']]
    sources += [p for p in [detail_path,crop_path,PROJECT/'results/multiscale_comparison_v3.json',native_path,browser_path] if p.exists()]
    (OUT/'simple_report_sources.json').write_text(json.dumps({'hash_note':'sha256 hashes the actual local input bytes; lf_normalized_sha256 also permits comparison with GitHub text copies.', 'sources':[{'path':p.relative_to(PROJECT).as_posix(),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'lf_normalized_sha256':hashlib.sha256(p.read_text(encoding='utf-8').encode('utf-8')).hexdigest()} for p in sources],'new_training_claimed':False,'requested_4000_test_claimed':False,'full_browser_accuracy_claimed':False,'browser_32_diagnostic_reported':browser_path.exists()},indent=2),encoding='utf-8')
    print(target)


if __name__ == '__main__': main()
