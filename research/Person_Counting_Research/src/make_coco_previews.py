"""Render actual recovered COCO person boxes and source-label counts."""
import csv
import json
from collections import Counter
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont

root=Path(__file__).resolve().parents[2]
out=root/'Person_Counting_Research/results'
data=json.loads((out/'public_metadata/instances_val2017.json').read_text())
records=json.loads((out/'coco_recovery_summary.json').read_text())['records']
eligible=[r for r in records if r['eligible_before_near_duplicate_review']]
picked=[]
for count in [0,1,2,4,8,12]:
    options=sorted((r for r in eligible if r['person_instance_boxes']==count),key=lambda r:r['path'])
    if options: picked.append(options[0])
picked.append(max(eligible,key=lambda r:r['person_instance_boxes']))
picked.append(next(r for r in records if r['crowd_regions']))
annotations={}
for a in data['annotations']:
    if a['category_id']==1:
        annotations.setdefault(a['image_id'],[]).append(a)
sheet=Image.new('RGB',(1600,800),'#eef2f6')
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',17)
d=ImageDraw.Draw(sheet)
for i,r in enumerate(picked):
    with Image.open(root/r['path']) as source:
        image=source.convert('RGB')
    original=image.size
    image.thumbnail((390,320))
    draw=ImageDraw.Draw(image)
    for a in annotations.get(r['coco_id'],[]):
        x,y,w,h=a['bbox']
        sx,sy=image.width/original[0],image.height/original[1]
        draw.rectangle((x*sx,y*sy,(x+w)*sx,(y+h)*sy),outline='#ffaa00' if a['iscrowd'] else '#00ff99',width=2)
    x,y=(i%4)*400,(i//4)*400
    sheet.paste(image,(x+(400-image.width)//2,y+5+(320-image.height)//2))
    d.text((x+8,y+330),Path(r['path']).name,font=font,fill='#102238')
    text='Exact count: UNKNOWN (crowd)' if r['crowd_regions'] else f"COCO person count: {r['person_instance_boxes']}"
    d.text((x+8,y+355),text,font=font,fill='#a21b1b' if r['crowd_regions'] else '#102238')
    d.text((x+8,y+378),'Official source labels; NOT predictions',font=font,fill='#40546b')
sheet.save(out/'previews/coco_recovered_person_boxes.jpg',quality=95)
(out/'previews/coco_preview_records.json').write_text(json.dumps(picked,indent=2),encoding='utf-8')
counts=Counter(r['person_instance_boxes'] for r in eligible)
with (out/'coco_person_count_distribution.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['person_count','images']);w.writerows(sorted(counts.items()))
print(json.dumps({'preview_images':len(picked),'labelled_candidates':len(eligible),'count_distribution':dict(sorted(counts.items()))},indent=2))
