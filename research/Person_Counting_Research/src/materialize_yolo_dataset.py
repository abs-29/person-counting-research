"""Copy verified local images and write person-only YOLO labels. No downloads."""
import csv
import hashlib
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import yaml

PROJECT=Path(__file__).resolve().parents[1]
ROOT=PROJECT.parent
MANIFESTS=PROJECT/'results/dataset'
DEST=PROJECT/'data_yolo'

def copy_and_label(item):
    split,row=item
    identifier=f"coco_{row['coco_id']:012d}"
    source=ROOT/row['path']
    target=DEST/'images'/split/(identifier+'.jpg')
    if not target.exists():shutil.copy2(source,target)
    with target.open('rb') as f:
        actual=hashlib.file_digest(f,'sha256').hexdigest()
    if actual!=row['sha256']:raise ValueError('Source/working-copy checksum mismatch: '+str(source))
    lines=[]
    for box in row['boxes']:
        assert not box['iscrowd']
        x,y,w,h=box['xywh']
        values=[(x+w/2)/row['width'],(y+h/2)/row['height'],w/row['width'],h/row['height']]
        assert all(0<=v<=1.0000001 for v in values)
        lines.append('0 '+' '.join(f'{v:.10f}' for v in values))
    (DEST/'labels'/split/(identifier+'.txt')).write_text('\n'.join(lines)+('\n' if lines else ''),encoding='utf-8')
    return {'split':split,'source':row['path'],'working_image':target.relative_to(PROJECT).as_posix(),
            'coco_id':row['coco_id'],'count':row['count'],'sha256':actual,'group':row['group']}

def main():
    records=[]
    summary=json.loads((MANIFESTS/'preparation_summary.json').read_text())
    assert summary['splits']['train']>=8000
    for split in ['train','validation','test']:
        (DEST/'images'/split).mkdir(parents=True,exist_ok=True)
        (DEST/'labels'/split).mkdir(parents=True,exist_ok=True)
        rows=json.loads((MANIFESTS/f'{split}.json').read_text())
        with ThreadPoolExecutor(max_workers=4) as pool:
            for i,row in enumerate(pool.map(copy_and_label,((split,r) for r in rows)),1):
                records.append(row)
                if i%2000==0:print(json.dumps({'phase':'copied_and_checksum_verified','split':split,'images':i}),flush=True)
    config={'path':DEST.as_posix(),'train':'images/train','val':'images/validation','test':'images/test','names':{0:'person'}}
    (PROJECT/'configs/person_dataset.yaml').write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
    with (MANIFESTS/'working_copy_manifest.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    verification={'status':'PASS','images_copied_and_sha256_verified':len(records),
                  'splits':summary['splits'],'source_images_modified':False,'labels_generated_from':'official COCO instance annotations, not predictions'}
    (MANIFESTS/'working_copy_verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
    print(json.dumps(verification,indent=2),flush=True)

if __name__=='__main__':main()
