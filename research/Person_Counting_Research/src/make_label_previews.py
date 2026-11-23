"""Show genuine source-role annotations; never call role-box count person count."""
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps

root=Path(__file__).resolve().parents[2]
out=root/'Person_Counting_Research/results'
labels={}
for split in ['train','dev','test']:
    labels.update(json.loads((out/'public_metadata'/f'swig_{split}.json').read_text()))
names=['assembling_291.jpg','repairing_196.jpg','talking_90.jpg']
sheet=Image.new('RGB',(1080,450),'#edf2f6')
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',15)
draw=ImageDraw.Draw(sheet)
for i,name in enumerate(names):
    data=labels[name]
    with Image.open(root/'images_512/images_512'/name) as source:
        im=ImageOps.exif_transpose(source).convert('RGB')
    if im.size!=(data['width'],data['height']):
        raise RuntimeError('Annotation transform requires manual verification: '+name)
    im.thumbnail((350,310))
    sx,sy=im.width/data['width'],im.height/data['height']
    d=ImageDraw.Draw(im)
    for j,(role,box) in enumerate(data['bb'].items()):
        if box==[-1,-1,-1,-1]: continue
        coords=[box[0]*sx,box[1]*sy,box[2]*sx,box[3]*sy]
        color=['#ff3d71','#00e6cc','#ffcc33','#55aaff','#ee88ff'][j%5]
        d.rectangle(coords,outline=color,width=3)
        d.text((coords[0]+3,coords[1]+3),role,font=font,fill=color,stroke_width=1,stroke_fill='black')
    sheet.paste(im,(i*360+(360-im.width)//2,5))
    draw.text((i*360+8,325),name,font=font,fill='#102238')
    draw.text((i*360+8,350),'Official SWiG semantic-role boxes',font=font,fill='#102238')
    draw.text((i*360+8,375),'NOT exhaustive person annotations',font=font,fill='#a21b1b')
    draw.text((i*360+8,400),'Total person count: UNKNOWN',font=font,fill='#a21b1b')
sheet.save(out/'previews/swig_partial_role_boxes.jpg',quality=95)
print('Saved 3 actual image/annotation overlays.')
