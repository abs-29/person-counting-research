"""Prepare image references for HUMAN annotation; do not create ground truth."""
import csv
import json
import random
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parents[2]
out = root/'Person_Counting_Research/results'
with (out/'dataset_audit.csv').open(encoding='utf-8-sig',newline='') as f:
    rows = list(csv.DictReader(f))
with (out/'perceptual_candidates.csv').open(encoding='utf-8-sig',newline='') as f:
    near = list(csv.DictReader(f))
near_paths = {r[k] for r in near for k in ['path_a','path_b']}
hash_counts = Counter(r['dhash'] for r in rows if r['decode_ok']=='True')
# Conservative queue only. Discard ambiguous similarities until manually reviewed.
pool = [r for r in rows if r['decode_ok']=='True' and not r['warnings']
        and not r['exact_duplicate_of'] and not r['pixel_duplicate_of']
        and r['path'] not in near_paths and hash_counts[r['dhash']]==1]
chosen = []
for folder, number in [('images_512',6000),('visual7w_images',6000)]:
    candidates = [r for r in pool if r['source_folder']==folder]
    chosen.extend(random.Random(42).sample(candidates, number))
random.Random(42).shuffle(chosen)
fields=['image_path','source_folder','sha256','width','height','annotator_id',
        'reviewer_id','review_status','policy_version','verified_empty','notes']
with (out/'annotation_review_queue.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=fields)
    writer.writeheader()
    for r in chosen:
        writer.writerow(dict(image_path=r['path'],source_folder=r['source_folder'],
                             sha256=r['sha256'],width=r['width'],height=r['height'],
                             review_status='NOT_ANNOTATED',policy_version='visible_person_v1'))
summary={'seed':42,'candidate_images':len(chosen),'source_counts':dict(Counter(r['source_folder'] for r in chosen)),
         'ground_truth_labels_created':0,'split_assigned':False,
         'status':'CANDIDATES_FOR_HUMAN_ANNOTATION_ONLY',
         'licensing':'Source and image-level usage rights still require review.',
         'limitation':'This queue does not guarantee scene/count diversity. Human triage and source linkage checks remain necessary.'}
(out/'annotation_queue_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps(summary,indent=2))
