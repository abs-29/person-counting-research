"""Enrich the completed image audit with downloaded SWiG labels and recovery.

This does NOT convert partial semantic-role labels into total-person labels.
"""
import csv
import json
from collections import Counter
from pathlib import Path
from audit_dataset import inspect_image

root = Path(__file__).resolve().parents[2]
out = root / 'Person_Counting_Research/results'
audit = out / 'dataset_audit.csv'
with audit.open(encoding='utf-8-sig', newline='') as f:
    reader = csv.DictReader(f)
    fields = list(reader.fieldnames)
    rows = list(reader)
summary = json.loads((out/'audit_summary.json').read_text())
recovered = summary.get('recovered_exif_images', [])
removed_deprecations = 0
for row in rows:
    warnings = row['warnings'].split(' | ')
    removed_deprecations += sum(w.startswith('Image.Image.getdata is deprecated') for w in warnings)
    row['warnings'] = ' | '.join(w for w in warnings if w and not w.startswith('Image.Image.getdata is deprecated'))
    if str(row['decode_ok']) == 'False' or row['warnings']:
        before = row['error']
        row.update(inspect_image((root, root / row['path'])))
        if row['decode_ok'] and before and not any(x['path']==row['path'] for x in recovered):
            recovered.append({'path': row['path'], 'initial_error': before, 'recovery': row['warnings']})
exact, pixels = {}, {}
for row in rows:
    row['exact_duplicate_of'] = exact.get(row['sha256'], '')
    if row['sha256']:
        exact.setdefault(row['sha256'], row['path'])
    row['pixel_duplicate_of'] = pixels.get(row['pixel_sha256'], '')
    if row['pixel_sha256']:
        pixels.setdefault(row['pixel_sha256'], row['path'])
by_name = {Path(r['path']).name: r for r in rows if r['source_folder']=='images_512'}
annotations, invalid_boxes, dim_mismatch = {}, [], []
for split in ['train','dev','test']:
    annotation_path = out/'public_metadata'/f'swig_{split}.json'
    data = json.loads(annotation_path.read_text())
    for name, label in data.items():
        if name not in by_name:
            continue
        row = by_name[name]
        row['annotation_path'] = annotation_path.relative_to(root).as_posix()
        row['annotation_type'] = 'SWiG_SEMANTIC_ROLE_BOXES_NOT_EXHAUSTIVE_PERSONS'
        row['exclusion_reason'] = 'no_exhaustive_person_ground_truth'
        if str(row['decode_ok'])=='False':
            row['exclusion_reason'] += ';decode_failure'
        if int(row['width'] or 0)!=label['width'] or int(row['height'] or 0)!=label['height']:
            dim_mismatch.append({'path':row['path'],'local':[row['width'],row['height']], 'annotation':[label['width'],label['height']]})
        for role, box in label['bb'].items():
            if box == [-1,-1,-1,-1]:
                continue
            if not (0<=box[0]<box[2]<=label['width'] and 0<=box[1]<box[3]<=label['height']):
                invalid_boxes.append({'path':row['path'],'role':role,'box':box,'width':label['width'],'height':label['height']})
        annotations[name] = split
temp = audit.with_suffix('.updated.csv')
with temp.open('w', encoding='utf-8-sig', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
temp.replace(audit)
valid = [r for r in rows if str(r['decode_ok'])=='True']
hashes = {}
for row in valid:
    hashes.setdefault(int(row['dhash'],16), row['path'])
candidate_file = out/'perceptual_candidates.csv'
with candidate_file.open(encoding='utf-8-sig', newline='') as f:
    candidates = list(csv.DictReader(f))
seen_pairs = {(c['path_a'],c['path_b']) for c in candidates}
for row in valid:
    if not any(r['path']==row['path'] for r in recovered):
        continue
    value = int(row['dhash'],16)
    for other, path in hashes.items():
        distance = (value^other).bit_count()
        if 1<=distance<=4 and (path,row['path']) not in seen_pairs and (row['path'],path) not in seen_pairs:
            candidates.append({'path_a':path,'path_b':row['path'],'dhash_distance':distance,'status':'UNVERIFIED_SIMILARITY'})
            seen_pairs.add((path,row['path']))
with candidate_file.open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=['path_a','path_b','dhash_distance','status'])
    writer.writeheader()
    writer.writerows(candidates)
with (out/'duplicate_members.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['path','exact_duplicate_of','pixel_duplicate_of','same_dhash_representative'])
    for row in valid:
        representative=hashes[int(row['dhash'],16)]
        if row['exact_duplicate_of'] or row['pixel_duplicate_of'] or representative!=row['path']:
            writer.writerow([row['path'],row['exact_duplicate_of'],row['pixel_duplicate_of'],representative])
for folder in summary['folders']:
    summary['folders'][folder]['decode_valid'] = sum(r['source_folder']==folder for r in valid)
summary.update(
    decode_valid_images=len(valid), decode_failed_images=len(rows)-len(valid),
    images_with_decode_warnings=sum(bool(r['warnings']) for r in rows),
    warning_attribution_note='Initial threaded warning collection may cross-attribute warnings. Script API deprecations removed; source EXIF failures were rechecked individually.',
    removed_script_deprecation_warning_instances=removed_deprecations,
    unique_valid_file_sha256=len({r['sha256'] for r in valid}),
    exact_duplicate_excess_valid=sum(bool(r['exact_duplicate_of']) for r in valid),
    unique_valid_decoded_pixels=len({r['pixel_sha256'] for r in valid}),
    decoded_pixel_duplicate_excess=sum(bool(r['pixel_duplicate_of']) for r in valid),
    unique_dhash_values=len(hashes), same_dhash_excess=len(valid)-len(hashes),
    near_dhash_pairs_distance_1_to_4=len(candidates),
    annotation_files_found_originally=0, recovered_annotation_json_files=3,
    recovered_annotation_matched_images=len(annotations),
    recovered_annotation_task='SWiG semantic-role grounding; not exhaustive person counting',
    recovered_role_box_invalid_count=len(invalid_boxes),
    recovered_annotation_dimension_mismatches=len(dim_mismatch),
    recovered_exif_images=recovered,
    remaining_decode_failures=[{'path':r['path'],'error':r['error']} for r in rows if str(r['decode_ok'])=='False'],
    perceptual_screening_note='dHash screening includes all decoded images, including 3 EXIF-recovered images. Candidate similarities require human review.',
    environment={**summary['environment'], 'physical_ram_bytes_observed':16539521024,
                 'gpu_status':'Win32_VideoController returned no entries; nvidia-smi not found. No usable CUDA GPU verified.',
                 'torch':'NOT_INSTALLED', 'ultralytics':'NOT_INSTALLED', 'colab_runtime':'NOT_CONNECTED'},
)
(out/'audit_summary.json').write_text(json.dumps(summary,indent=2), encoding='utf-8')
(out/'swig_annotation_issues.json').write_text(json.dumps({'invalid_role_boxes':invalid_boxes,'dimension_mismatches':dim_mismatch},indent=2),encoding='utf-8')
print(json.dumps(summary, indent=2))
