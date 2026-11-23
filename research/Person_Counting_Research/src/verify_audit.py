"""Independent consistency checks over the actual generated audit artifacts."""
import csv
import json
from collections import Counter
from pathlib import Path

root=Path(__file__).resolve().parents[2]
out=root/'Person_Counting_Research/results'
summary=json.loads((out/'audit_summary.json').read_text())
with (out/'dataset_audit.csv').open(encoding='utf-8-sig',newline='') as f:
    rows=list(csv.DictReader(f))
assert len(rows)==summary['image_files']==178402
assert len({r['path'] for r in rows})==len(rows)
assert sum(r['decode_ok']=='True' for r in rows)==summary['decode_valid_images']
assert all((root/r['path']).is_file() for r in rows)
assert sum(bool(r['exact_duplicate_of']) for r in rows if r['decode_ok']=='True')==summary['exact_duplicate_excess_valid']
assert len({r['pixel_sha256'] for r in rows if r['decode_ok']=='True'})==summary['unique_valid_decoded_pixels']
assert sum(r['annotation_type']=='SWiG_SEMANTIC_ROLE_BOXES_NOT_EXHAUSTIVE_PERSONS' for r in rows)==126102
assert all(r['eligible_labeled']=='False' and r['person_count']=='' for r in rows if r['source_folder']=='images_512')
coco_labels=[r for r in rows if r['annotation_type']=='COCO_PERSON_INSTANCE_BOXES']
if coco_labels:
    assert len(coco_labels)==5000
    assert sum(r['eligible_labeled']=='True' for r in coco_labels)==4773
    assert sum('person_crowd_exact_count_unknown' in r['exclusion_reason'] for r in coco_labels)==227
with (out/'annotation_review_queue.csv').open(encoding='utf-8-sig',newline='') as f:
    queue=list(csv.DictReader(f))
assert len(queue)==12000 and len({r['sha256'] for r in queue})==12000
assert all(r['review_status']=='NOT_ANNOTATED' and not r['reviewer_id'] for r in queue)
status=json.loads((root/'Person_Counting_Research/configs/stage_status.json').read_text())
assert not status['actual_splits_created']
assert status['checkpoint_status']=='NOT_CREATED'
checks={'status':'PASS','audit_rows':len(rows),'existing_source_paths':len(rows),
        'recovered_coco_labels':len(coco_labels),'schema_valid_labelled_candidates':sum(r['eligible_labeled']=='True' for r in rows),
        'folder_counts':dict(Counter(r['source_folder'] for r in rows)),
        'annotation_queue_candidates':len(queue),'ground_truth_created_by_agent':0,
        'training_executed':False,'model_metrics_created':False,
        'checks':'row count, path uniqueness/existence, decode totals, duplicate counts, partial-label exclusion, unlabelled queue status, stage gates'}
(out/'verification.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
print(json.dumps(checks,indent=2))
