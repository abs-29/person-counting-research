"""Recover COCO labels through checksum-verified VG IDs; group before splitting.

Uses existing source images and audit hashes. Does not generate model labels.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import shutil
import zipfile
from collections import Counter,defaultdict
from pathlib import Path
import ijson
from PIL import Image

PROJECT=Path(__file__).resolve().parents[1]
ROOT=PROJECT.parent
META=PROJECT/'results/public_metadata'
OUT=PROJECT/'results/dataset'
EXPECTED_VG_SHA='b87a94918cb2ff4d952cf1dfeca0b9cf6cd6fd204c2f8704645653be1163681a'

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def coco_index(archive,year):
    index={}
    with zipfile.ZipFile(archive) as z:
        for split in ['train','val']:
            member=f'annotations/instances_{split}{year}.json'
            with z.open(member) as f:
                for image in ijson.items(f,'images.item',use_float=True):
                    index[image['id']]={**image,'coco_split':split+str(year),'boxes':[], 'crowd':False, 'bad_box':False}
            with z.open(member) as f:
                for a in ijson.items(f,'annotations.item',use_float=True):
                    if a['category_id']!=1:
                        continue
                    r=index[a['image_id']]
                    if a.get('iscrowd',0): r['crowd']=True
                    x,y,w,h=map(float,a['bbox'])
                    valid=(all(math.isfinite(v) for v in [x,y,w,h]) and 0<=x<r['width'] and 0<=y<r['height'] and w>0 and h>0 and x+w<=r['width']+1e-5 and y+h<=r['height']+1e-5)
                    if not valid:r['bad_box']=True
                    r['boxes'].append({'annotation_id':a['id'],'xywh':[x,y,w,h],'iscrowd':a.get('iscrowd',0)})
            print(json.dumps({'phase':'parsed_official_annotations','year':year,'split':split,'images_so_far':len(index)}),flush=True)
    return index

class Groups:
    def __init__(self):self.parent={}
    def find(self,x):
        self.parent.setdefault(x,x)
        while self.parent[x]!=x:
            self.parent[x]=self.parent[self.parent[x]];x=self.parent[x]
        return x
    def join(self,a,b):self.parent[self.find(b)]=self.find(a)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--coco2014',type=Path)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    # Reject unverified metadata HTML/captcha pages or changed mirror archives.
    mapping_archive=META/'vg_image_data_mirror2.zip'
    assert digest(mapping_archive)==EXPECTED_VG_SHA,'VG metadata checksum mismatch'
    with zipfile.ZipFile(mapping_archive) as z:
        vg={str(r['image_id']):r for r in json.loads(z.read('image_data.json'))}
    coco=coco_index(META/'annotations_trainval2017.verified.zip',2017)
    coco14=coco_index(args.coco2014,2014) if args.coco2014 else None
    with (PROJECT/'results/dataset_audit.csv').open(encoding='utf-8-sig',newline='') as f:
        audit=list(csv.DictReader(f))
    candidates=[]; matching=[];excluded=Counter();counts=Counter();audit_by_path={r['path']:r for r in audit}
    for row in audit:
        if row['source_folder'] not in ['val2017','visual7w_images']:continue
        source_id=Path(row['path']).stem
        local_width,local_height=int(row['width']),int(row['height'])
        reason='';mapping=None
        if row['source_folder']=='visual7w_images':
            mapping=vg.get(source_id.removeprefix('v7w_'))
            if mapping is None:reason='no_official_vg_image_id'
            elif (int(row['width']),int(row['height']))!=(mapping['width'],mapping['height']):reason='vg_dimension_mismatch'
            elif not mapping.get('coco_id'):reason='official_metadata_has_no_coco_id'
            cid=mapping.get('coco_id') if mapping else None
        else:cid=int(source_id)
        info=coco.get(cid)
        if not reason and info is None:reason='coco_id_not_in_trainval2017'
        if info is not None:
            # VG/Visual7W distributes resized versions of COCO photographs.
            # Accept only the official mapped source ID with proportional resize
            # to within one output pixel; reject crop/aspect-ratio changes.
            resize_error=abs(local_width-local_height*info['width']/info['height'])
            if not reason and resize_error>1.01:reason='coco_aspect_ratio_mismatch_possible_crop'
            if not reason and row['decode_ok']!='True':reason='decode_failure'
            if not reason and row['warnings']:reason='decode_or_exif_warning'
            if not reason and info['crowd']:reason='person_crowd_exact_count_unknown'
            if not reason and info['bad_box']:reason='invalid_person_box'
            if not reason and coco14 is not None:
                old=coco14.get(cid)
                signature=lambda r:sorted((b['annotation_id'],b['xywh'],b['iscrowd']) for b in r['boxes'])
                if old is None:reason='coco2014_id_missing'
                elif (old['width'],old['height'])!=(info['width'],info['height']) or signature(old)!=signature(info):reason='coco2014_2017_annotation_disagreement'
        matching.append({'path':row['path'],'vg_id':source_id.removeprefix('v7w_') if mapping else '',
                         'coco_id':cid,'coco_split':info['coco_split'] if info else '',
                         'matched_official_id':info is not None,
                         'scale_x':local_width/info['width'] if info else '',
                         'scale_y':local_height/info['height'] if info else '',
                         'excluded_reason':reason})
        if reason:excluded[reason]+=1;continue
        counts[row['source_folder']]+=1
        sx,sy=local_width/info['width'],local_height/info['height']
        local_boxes=[{**b,'xywh':[b['xywh'][0]*sx,b['xywh'][1]*sy,b['xywh'][2]*sx,b['xywh'][3]*sy]} for b in info['boxes']]
        candidates.append({'path':row['path'],'coco_id':cid,'vg_id':source_id.removeprefix('v7w_') if mapping else None,
                           'width':local_width,'height':local_height,'count':len(info['boxes']),
                           'boxes':local_boxes,'coco_split':info['coco_split'],
                           'coco_original_width':info['width'],'coco_original_height':info['height'],
                           'coordinate_scale_x':sx,'coordinate_scale_y':sy,
                           'license_id':info.get('license'),'flickr_url':info.get('flickr_url'),
                           'sha256':row['sha256'],'pixel_sha256':row['pixel_sha256'],'dhash':row['dhash']})
    # Canonical source IDs + byte/pixel duplicates collapse to one image. Prefer
    # original COCO local file over its Visual7W alias when both are present.
    candidates.sort(key=lambda r:(0 if r['path'].startswith('val2017/') else 1,r['path']))
    unique=[];seen_ids=set();seen_bytes=set();seen_pixels=set();duplicates=[]
    for row in candidates:
        if row['coco_id'] in seen_ids or row['sha256'] in seen_bytes or row['pixel_sha256'] in seen_pixels:
            duplicates.append(row['path']);continue
        seen_ids.add(row['coco_id']);seen_bytes.add(row['sha256']);seen_pixels.add(row['pixel_sha256']);unique.append(row)
    # Connect EVERY audited alias before selecting labelled members, including
    # intermediate unlabeled paths in near-duplicate components.
    groups=Groups()
    for key in ['sha256','pixel_sha256','dhash']:
        first={}
        for row in audit:
            if not row[key]:continue
            if row[key] in first:groups.join(first[row[key]],row['path'])
            else:first[row[key]]=row['path']
    with (PROJECT/'results/perceptual_candidates.csv').open(encoding='utf-8-sig',newline='') as f:
        for pair in csv.DictReader(f):groups.join(pair['path_a'],pair['path_b'])
    # Also join every local alias for a shared canonical COCO source ID.
    first={}
    for r in candidates:
        if r['coco_id'] in first:groups.join(first[r['coco_id']],r['path'])
        else:first[r['coco_id']]=r['path']
    components=defaultdict(list)
    for row in unique:
        row['group']=groups.find(row['path']);components[row['group']].append(row)
    train_groups=[];held_groups=[];mixed_groups=[]
    for group,rows in components.items():
        source_splits={r['coco_split'] for r in rows}
        if source_splits=={'train2017'}:train_groups.append((group,rows))
        elif source_splits=={'val2017'}:held_groups.append((group,rows))
        else:mixed_groups.append((group,rows))
    # Groups touching official train2017 are held in training, never in test.
    train_groups+=mixed_groups
    rng=random.Random(42);rng.shuffle(held_groups)
    # Large groups first; count bins improve balancing without touching test predictions.
    held_groups.sort(key=lambda pair:len(pair[1]),reverse=True)
    buckets={'train':[r for _,rs in train_groups for r in rs],'validation':[],'test':[]}
    bin_counts={'validation':Counter(),'test':Counter()}
    for group,rows in held_groups:
        count_bin=min(max(r['count'] for r in rows),6)
        target=min(['validation','test'],key=lambda s:(bin_counts[s][count_bin],len(buckets[s])))
        buckets[target].extend(rows);bin_counts[target][count_bin]+=len(rows)
    for split,rows in buckets.items():
        for row in rows:row['split']=split
        (OUT/f'{split}.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    assert len(buckets['train'])>=8000,'Insufficient verified training images; training must not start'
    for key in ['coco_id','sha256','pixel_sha256','group','dhash']:
        values={s:{r[key] for r in rs} for s,rs in buckets.items()}
        assert not(values['train']&values['test'] or values['train']&values['validation'] or values['test']&values['validation']),key+' split leakage'
    assert all(r['coco_split']=='val2017' for r in buckets['test'])
    assert all(r['coco_split']=='val2017' for r in buckets['validation'])
    with (OUT/'image_label_matching.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(matching[0]));writer.writeheader();writer.writerows(matching)
    summary={'status':'LABELS_RECOVERED_SPLITS_CREATED','metadata_sha256':EXPECTED_VG_SHA,
             'metadata_checksum_source':'ranjaykrishna/visual_genome legacy dataset_infos.json; exact original archive checksum',
             'visual7w_files_considered':47300,'visual7w_official_metadata_id_and_dimension_matches':sum(bool(r['vg_id']) for r in matching),
             'source_eligible_before_deduplication':dict(counts),'exclusions':dict(excluded),
             'duplicate_aliases_removed':len(duplicates),'unique_labeled_images':len(unique),
             'splits':{s:len(rs) for s,rs in buckets.items()},
             'person_positive_images':{s:sum(r['count']>0 for r in rs) for s,rs in buckets.items()},
             'split_hashes':{s:digest(OUT/f'{s}.json') for s in buckets},
             'coco2014_crosschecked':coco14 is not None,'mixed_source_duplicate_groups_assigned_to_training':len(mixed_groups),
             'split_policy':'All original COCO train2017 members stay in training. Only original val2017 goes to validation/test, split by duplicate groups and count bins. Ratio follows source split to avoid COCO-pretraining training-image contamination in test.',
             'remaining_limitations':'Official benchmark labels, no exhaustive independent human reannotation. VG/VLM pretraining may include all images; do not claim universally unseen pretraining data. Pixel hashes verify local stability, not remote-original identity (no official image checksums supplied).',
             'local_images_only':True,'pseudo_labels_used':False}
    (OUT/'preparation_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
