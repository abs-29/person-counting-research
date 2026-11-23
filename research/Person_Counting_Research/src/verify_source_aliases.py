"""Check local COCO/Visual7W aliases refer to the same visual content.

No internet images are downloaded. Official IDs and dimensions are primary;
perceptual/pixel comparisons of local duplicate aliases are corroborating evidence.
"""
import csv
import json
import math
import zipfile
from pathlib import Path
from PIL import Image
import numpy as np

project=Path(__file__).resolve().parents[1]
root=project.parent
meta=project/'results/public_metadata'
with zipfile.ZipFile(meta/'vg_image_data_mirror2.zip') as z:
    vg={str(r['image_id']):r for r in json.loads(z.read('image_data.json'))}
with (project/'results/dataset_audit.csv').open(encoding='utf-8-sig',newline='') as f:
    audit=list(csv.DictReader(f))
local_coco={int(Path(r['path']).stem):r for r in audit if r['source_folder']=='val2017'}
pairs=[]
for row in audit:
    if row['source_folder']!='visual7w_images':continue
    v=vg.get(Path(row['path']).stem.removeprefix('v7w_'))
    other=local_coco.get(v.get('coco_id')) if v else None
    if other is None:continue
    arrays=[]
    for item in [row,other]:
        with Image.open(root/item['path']) as image:
            arrays.append(np.asarray(image.convert('RGB').resize((96,96),Image.Resampling.LANCZOS),dtype=np.float32))
    a,b=arrays
    difference=float(np.mean(np.abs(a-b)))
    correlation=float(np.corrcoef(a.ravel(),b.ravel())[0,1])
    distance=(int(row['dhash'],16)^int(other['dhash'],16)).bit_count()
    pairs.append({'visual7w_path':row['path'],'coco_path':other['path'],'coco_id':v['coco_id'],
                  'dhash_distance':distance,'resized_mean_absolute_pixel_difference_0_255':difference,
                  'pixel_correlation':correlation,'requires_review':difference>15 or correlation<.95})
with (project/'results/dataset/local_alias_visual_checks.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(pairs[0]));w.writeheader();w.writerows(pairs)
summary={'local_same_source_alias_pairs_checked':len(pairs),'flagged_for_review':sum(r['requires_review'] for r in pairs),
         'mean_resized_pixel_difference':sum(r['resized_mean_absolute_pixel_difference_0_255'] for r in pairs)/len(pairs),
         'minimum_pixel_correlation':min(r['pixel_correlation'] for r in pairs),
         'limitation':'Corroborates only source photos with BOTH local copies. No official remote image SHA checksums were supplied.'}
(project/'results/dataset/local_alias_visual_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps(summary,indent=2),flush=True)
