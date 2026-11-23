"""Verify official 2014/2017 person instances agree before marking recovery final."""
import hashlib
import json
from pathlib import Path
from prepare_verified_dataset import coco_index

project=Path(__file__).resolve().parents[1]
meta=project/'results/public_metadata'
archive=meta/'annotations_trainval2014.zip.part'
if not archive.exists():archive=meta/'annotations_trainval2014.verified.zip'
old=coco_index(archive,2014)
new=coco_index(meta/'annotations_trainval2017.verified.zip',2017)
def signature(row):
    return sorted((b['annotation_id'],b['xywh'],b['iscrowd']) for b in row['boxes'])
issues=[]
for cid in old.keys()|new.keys():
    if cid not in old or cid not in new:issues.append({'coco_id':cid,'reason':'id_missing_in_one_version'});continue
    a,b=old[cid],new[cid]
    if (a['width'],a['height'])!=(b['width'],b['height']) or signature(a)!=signature(b):
        issues.append({'coco_id':cid,'reason':'dimensions_or_person_instances_differ'})
selected=[]
for split in ['train','validation','test']:
    selected+=json.loads((project/'results/dataset'/f'{split}.json').read_text())
bad_ids={r['coco_id'] for r in issues}
selected_issues=[r['coco_id'] for r in selected if r['coco_id'] in bad_ids]
with archive.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
report={'status':'PASS' if not selected_issues else 'FAIL','all_coco_image_ids_compared':len(old.keys()|new.keys()),
        'all_version_disagreements':len(issues),'selected_unique_images_verified':len(selected),
        'selected_version_disagreements':selected_issues,'issues':issues,
        'coco2014_archive_bytes':archive.stat().st_size,'coco2014_archive_sha256':sha,
        'official_url':'https://s3.us-east-1.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2014.zip',
        'instance_json_crc_verified_by_full_stream_read':True}
(project/'results/dataset/coco2014_2017_crosscheck.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
assert not selected_issues,'Do not train on disagreeing annotations'
target=meta/'annotations_trainval2014.verified.zip'
if archive!=target:archive.replace(target)
summary_path=project/'results/dataset/preparation_summary.json'
summary=json.loads(summary_path.read_text());summary['coco2014_crosschecked']=True
summary['coco2014_selected_images_agree']=len(selected)
summary_path.write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2),flush=True)
