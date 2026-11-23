"""Render source PDF pages and a deterministic, explicitly unlabelled image preview."""
import csv
import json
import random
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps
import pypdfium2 as pdfium

root = Path(__file__).resolve().parents[2]
out = root / 'Person_Counting_Research/results/previews'
out.mkdir(parents=True, exist_ok=True)
font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 15)
inventory = list(csv.DictReader((out.parent / 'file_inventory.csv').open(encoding='utf-8-sig')))
chosen = []
for folder in ['images_512', 'val2017', 'visual7w_images']:
    paths = [r['path'] for r in inventory if r['path'].startswith(folder+'/') and r['extension'] == '.jpg']
    chosen.extend(random.Random(42).sample(paths, 4))
sheet = Image.new('RGB', (1440, 990), '#eef2f6')
draw = ImageDraw.Draw(sheet)
for i, relative in enumerate(chosen):
    x, y = (i % 4)*360, (i // 4)*330
    with Image.open(root / relative) as source:
        im = ImageOps.exif_transpose(source).convert('RGB')
        im.thumbnail((350, 275))
        sheet.paste(im, (x+(360-im.width)//2, y+5+(275-im.height)//2))
    draw.text((x+7,y+282), relative.split('/')[0]+': '+Path(relative).name, font=font, fill='#102238')
    draw.text((x+7,y+305), 'Ground truth: NOT AVAILABLE', font=font, fill='#a21b1b')
sheet.save(out / 'dataset_samples_unlabelled.jpg', quality=92)
(out / 'preview_paths.json').write_text(json.dumps(chosen, indent=2), encoding='utf-8')
for filename in ['Literature_Review_VLM_Person_Counting.pdf','VLM_Literature_Review_Table (1).pdf']:
    document = pdfium.PdfDocument(root / filename)
    thumbnails = []
    for i in range(len(document)):
        page = document[i]
        image = page.render(scale=1.4).to_pil().convert('RGB')
        image.save(out / f'{Path(filename).stem}_page_{i+1}.png')
        image.thumbnail((580, 780))
        thumbnails.append(image)
        page.close()
    columns = 3 if len(thumbnails)>2 else 1
    rows = (len(thumbnails)+columns-1)//columns
    contact = Image.new('RGB', (columns*600, rows*800), '#dce2e8')
    for i, image in enumerate(thumbnails):
        contact.paste(image, ((i%columns)*600, (i//columns)*800))
    contact.save(out / f'{Path(filename).stem}_all_pages.jpg', quality=92)
    document.close()
print('Rendered all 11 source PDF pages and 12 unlabelled source images.')
