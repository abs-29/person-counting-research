"""Validate the OFFICIAL COCO archive and match the local val2017 images.

This does not map Visual7W IDs by guessing, and never counts a crowd box as one.
"""
import csv
import hashlib
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image

root = Path(__file__).resolve().parents[2]
out = root/'Person_Counting_Research/results'
meta = out/'public_metadata'
verified_archive = meta/'annotations_trainval2017.verified.zip'
archive = verified_archive if verified_archive.exists() else meta/'annotations_trainval2017.curl.zip.part'
official_size = 252907541
official_md5 = 'f4bbac642086de4f52a3fdda2de5fa2c'  # Observed S3 ETag (single-part object).
if archive.stat().st_size != official_size:
    raise RuntimeError('Official archive is incomplete. Do not treat .part as labels.')
with archive.open('rb') as f:
    md5 = hashlib.file_digest(f,'md5').hexdigest()
if md5 != official_md5:
    raise RuntimeError('Archive checksum does not match observed official S3 ETag.')
if archive != verified_archive:
    archive.replace(verified_archive)
    archive = verified_archive
with zipfile.ZipFile(archive) as z:
    # Reading this member verifies its CRC; avoid extracting arbitrary paths.
    raw = z.read('annotations/instances_val2017.json')
(meta/'instances_val2017.json').write_bytes(raw)
data = json.loads(raw)
person_ids = {c['id'] for c in data['categories'] if c['name']=='person'}
assert len(person_ids)==1
images = {r['file_name']:r for r in data['images']}
by_image = defaultdict(list)
annotation_ids = set()
for annotation in data['annotations']:
    assert annotation['id'] not in annotation_ids
    annotation_ids.add(annotation['id'])
    if annotation['category_id'] in person_ids:
        by_image[annotation['image_id']].append(annotation)
with (out/'dataset_audit.csv').open(encoding='utf-8-sig',newline='') as f:
    reader=csv.DictReader(f)
    fields=reader.fieldnames
    rows=list(reader)
records=[]
for row in rows:
    if row['source_folder']!='val2017':
        continue
    info=images.get(Path(row['path']).name)
    if info is None:
        continue
    anns=by_image[info['id']]
    crowd=sum(a.get('iscrowd',0)==1 for a in anns)
    bad=[]
    for a in anns:
        x,y,w,h=a['bbox']
        if not (0<=x<info['width'] and 0<=y<info['height'] and w>0 and h>0
                and x+w<=info['width']+1e-5 and y+h<=info['height']+1e-5):
            bad.append(a['id'])
    dimensions_match=(int(row['width'])==info['width'] and int(row['height'])==info['height'])
    with Image.open(root/row['path']) as im:
        orientation=im.getexif().get(274,1)
    reasons=[]
    if row['decode_ok']!='True': reasons.append('decode_failure')
    if not dimensions_match: reasons.append('dimension_mismatch')
    if orientation not in (None,1): reasons.append('orientation_requires_review')
    if crowd: reasons.append('person_crowd_exact_count_unknown')
    if bad: reasons.append('invalid_person_box')
    if row['exact_duplicate_of'] or row['pixel_duplicate_of']: reasons.append('duplicate')
    eligible=not reasons
    row.update(annotation_path=(meta/'instances_val2017.json').relative_to(root).as_posix(),
               annotation_type='COCO_PERSON_INSTANCE_BOXES',
               person_count=len(anns) if not crowd and not bad else '',
               eligible_labeled=eligible,exclusion_reason=';'.join(reasons))
    records.append({'path':row['path'],'coco_id':info['id'],'person_instance_boxes':len(anns),
                    'crowd_regions':crowd,'bad_box_ids':bad,'eligible_before_near_duplicate_review':eligible,
                    'exclusion_reasons':reasons,'license_id':info.get('license'),
                    'flickr_url':info.get('flickr_url'),'orientation':orientation})
with (out/'dataset_audit.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=fields)
    writer.writeheader(); writer.writerows(rows)
summary={'official_url':'https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip',
         'archive_bytes':official_size,'archive_md5':md5,'member_crc_verified':True,
         'local_images_matched':len(records),
         'images_with_person_crowd_regions':sum(r['crowd_regions']>0 for r in records),
         'images_with_invalid_person_boxes':sum(bool(r['bad_box_ids']) for r in records),
         'schema_eligible_before_near_duplicate_review':sum(r['eligible_before_near_duplicate_review'] for r in records),
         'person_boxes':sum(r['person_instance_boxes'] for r in records),
         'licenses':data.get('licenses',[]),
         'records':records,
         'limitations':'Official benchmark labels; completeness and licensing need review. Pretraining overlap is possible. Visual7W IDs not mapped. No training/split executed.'}
(out/'coco_recovery_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
audit_summary=json.loads((out/'audit_summary.json').read_text())
audit_summary.update(recovered_coco_matched_images=len(records),
                     coco_schema_eligible_before_near_duplicate_review=summary['schema_eligible_before_near_duplicate_review'],
                     usable_unique_labeled_images=summary['schema_eligible_before_near_duplicate_review'],
                     final_task_reviewed_eligible_images=0,
                     training_label_deficit=max(0,8000-summary['schema_eligible_before_near_duplicate_review']),
                     eligible_pool_deficit=max(0,10000-summary['schema_eligible_before_near_duplicate_review']),
                     recovered_annotation_json_files=4,
                     label_eligibility_note='Official COCO instances accepted as benchmark labels, before perceptual/source linkage and image-level license review. No final eligible split exists.')
audit_summary['environment']['higgsfield_live_gpu_boxes_observed']=0
audit_summary['environment']['higgsfield_unfinished_gpu_jobs_observed']=0
audit_summary['source_license_status']='COCO image license IDs recovered; SWiG/Visual7W image-level terms and all training eligibility rights still need review.'
(out/'audit_summary.json').write_text(json.dumps(audit_summary,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in summary.items() if k not in ['records','licenses']},indent=2))
