"""Check requested split sizes against existing verified data without moving it."""
import hashlib
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


def main():
    counts, seen, fields = {}, {}, set()
    for split in ['train','validation','test']:
        path = PROJECT/'results/dataset'/f'{split}.json'
        rows = json.loads(path.read_text(encoding='utf-8'))
        counts[split] = len(rows)
        seen[split] = {key:{str(r[key]) for r in rows} for key in ['coco_id','sha256','pixel_sha256','group']}
        for row in rows:
            fields.update(row)
            for box in row['boxes']: fields.update(box)
        assert len(seen[split]['coco_id']) == len(rows)
        assert len(seen[split]['sha256']) == len(rows)
    for key in ['coco_id','sha256','pixel_sha256','group']:
        assert not (seen['train'][key]&seen['validation'][key] or seen['train'][key]&seen['test'][key] or seen['validation'][key]&seen['test'][key]), key
    desired = {'train':21184,'validation':4000,'test':4000}
    gender_fields = sorted(k for k in fields if any(term in k.lower() for term in ['gender','male','female','sex']))
    result = {'status':'ADDITIONAL_VERIFIED_LABELS_REQUIRED','current_verified_splits':counts,'requested_splits':desired,'current_unique_images':sum(counts.values()),'required_unique_images':sum(desired.values()),'additional_verified_images_needed':sum(desired.values())-sum(counts.values()),'additional_validation_needed':4000-counts['validation'],'additional_test_needed':4000-counts['test'],'duplicate_and_split_leakage_check':'PASS','splits_changed':False,'gender_annotation_fields_found':gender_fields,'gender_counts_available':False,'reason':'The current COCO person annotations provide boxes, not self-reported gender.','test_requirement':'New test images must not have been used by the existing fine-tuning or validation selection. Keep related/duplicate images together.','source':'Existing verified manifests; no image predictions used as ground truth.'}
    out = PROJECT/'results/dataset/split_targets_v2.json'
    out.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__ == '__main__': main()
