"""Real crop experiment on a fixed 128-image validation cohort, never test data.

Compare full-image 640 inference with full-image plus four overlapping crops.
This is an exploratory pilot, not a full-validation or final-test score.
"""
import json
import math
import random
import hashlib
import time
from pathlib import Path
from PIL import Image
from runtime_support import configure_runtime

PROJECT = configure_runtime()


def overlap(a, b):
    inter = max(0, min(a[2],b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))
    area_a=(a[2]-a[0])*(a[3]-a[1]);area_b=(b[2]-b[0])*(b[3]-b[1])
    return inter / max(area_a+area_b-inter,1e-9)


def merge(boxes):
    kept=[]
    for box in sorted(boxes,key=lambda b:b[4],reverse=True):
        if all(overlap(box,k)<=0.5 for k in kept):kept.append(box)
    return kept[:300]


def main():
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(2)
    output=PROJECT/'results/experiments/detail_crop_pilot_v3'
    output.mkdir(parents=True,exist_ok=True)
    if (output/'metrics.json').exists():raise RuntimeError('Completed pilot already exists.')
    manifest=PROJECT/'results/dataset/validation.json'
    all_rows=json.loads(manifest.read_text(encoding='utf-8'))
    rng=random.Random(42);seen=set();cohort=[]
    predicates=[('zero',lambda r:r['count']==0),('small',lambda r:r['count']>0 and min(math.sqrt(b['xywh'][2]*b['xywh'][3])*640/max(r['width'],r['height']) for b in r['boxes'])<32),('crowded',lambda r:r['count']>=6),('other_positive',lambda r:0<r['count']<6)]
    for group,predicate in predicates:
        pool=[r for r in all_rows if r['coco_id'] not in seen and predicate(r)]
        rng.shuffle(pool)
        assert len(pool)>=32
        for row in pool[:32]:cohort.append((group,row));seen.add(row['coco_id'])
    model=YOLO(str(PROJECT/'model/yolo11s.pt'))
    checkpoint_sha=hashlib.sha256((PROJECT/'model/yolo11s.pt').read_bytes()).hexdigest()
    settings={'status':'RUNNING','scope':'128-image stratified validation pilot','images':128,'fixed_confidence':0.25,'model_sha256':checkpoint_sha,'source_manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),'crop_fraction':0.60,'cross_crop_nms_iou':0.50,'test_used':False,'training_performed':False}
    (output/'execution.json').write_text(json.dumps(settings,indent=2),encoding='utf-8')
    records=[];start=time.perf_counter()
    for i,(group,row) in enumerate(cohort):
        path=PROJECT/'data_yolo/images/validation'/f"coco_{row['coco_id']:012d}.jpg"
        image=Image.open(path).convert('RGB');w,h=image.size
        full=model.predict(image,imgsz=640,conf=0.25,iou=0.7,classes=[0],verbose=False,device='cpu')[0]
        full_boxes=[coords+[score] for coords,score in zip(full.boxes.xyxy.tolist(),full.boxes.conf.tolist())]
        cw,ch=math.ceil(w*0.60),math.ceil(h*0.60)
        rectangles=[(x,y,x+cw,y+ch) for y in [0,h-ch] for x in [0,w-cw]]
        crops=[image.crop(rect) for rect in rectangles]
        results=model.predict(crops,imgsz=640,conf=0.25,iou=0.7,classes=[0],verbose=False,device='cpu')
        combined=list(full_boxes)
        for rect,result in zip(rectangles,results):
            ox,oy=rect[:2]
            for coords,score in zip(result.boxes.xyxy.tolist(),result.boxes.conf.tolist()):
                x1,y1,x2,y2=coords
                # Reject boxes cut by an INTERNAL crop edge. Original image
                # boundary detections are still allowed.
                if (ox>0 and x1<2) or (oy>0 and y1<2) or (rect[2]<w and x2>cw-2) or (rect[3]<h and y2>ch-2):continue
                combined.append([x1+ox,y1+oy,x2+ox,y2+oy,score])
        records.append({'coco_id':row['coco_id'],'cohort':group,'ground_truth':row['count'],'full_640_count':len(full_boxes),'full_plus_crops_count':len(merge(combined))})
        if (i+1)%16==0:print(json.dumps({'completed':i+1,'total':128,'seconds':round(time.perf_counter()-start,1)}),flush=True)
    metrics={}
    for method in ['full_640_count','full_plus_crops_count']:
        metrics[method]={}
        for group in ['all','zero','small','crowded','other_positive']:
            errors=[r[method]-r['ground_truth'] for r in records if group=='all' or r['cohort']==group]
            metrics[method][group]={'images':len(errors),'mae':sum(abs(e) for e in errors)/len(errors),'exact_match_accuracy':sum(e==0 for e in errors)/len(errors),'rmse':math.sqrt(sum(e*e for e in errors)/len(errors))}
    result={**settings,'status':'COMPLETED','wall_seconds':time.perf_counter()-start,'metrics':metrics,'full_validation_evaluated':False,'deployment_approved_from_this_pilot':False}
    (output/'predictions.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    (output/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    (output/'execution.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
