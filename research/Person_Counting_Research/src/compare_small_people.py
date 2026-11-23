"""Measure count errors and small-person recall using actual validation boxes."""
import json
import math
from pathlib import Path

PROJECT=Path(__file__).resolve().parents[1]


def iou(a,b):
    x,y,w,h=a;tx,ty,tw,th=b
    inter=max(0,min(x+w,tx+tw)-max(x,tx))*max(0,min(y+h,ty+th)-max(y,ty))
    return inter/max(w*h+tw*th-inter,1e-9)


def main():
    selection=json.loads((PROJECT/'configs/deployment_selection_v3.json').read_text())
    rows=json.loads((PROJECT/'results/dataset/validation.json').read_text())
    result={'scope':'Validation only; same fixed small-person definition for both resolutions','small_definition':'sqrt(box area) below 32 pixels after scaling the whole image long side to 640','test_used':False,'models':[]}
    for candidate in selection['candidates']:
        if candidate['validation_run'] not in ['pretrained_s_validation_v2','yolo11s_1024_validation_v3','multiscale_cached_validation_v3']:continue
        predictions=json.loads((PROJECT/'results/experiments'/candidate['validation_run']/'predictions.json').read_text())
        per_image={}
        for p in predictions:
            if p['category_id']==1 and p['score']>=candidate['confidence']:
                cid=int(str(p['image_id']).removeprefix('coco_'));per_image.setdefault(cid,[]).append(p)
        small_total=small_found=tiny_total=tiny_found=0;errors=[];crowded=[]
        tp=fp=fn=0;cases=[]
        for row in rows:
            pred=sorted(per_image.get(row['coco_id'],[]),key=lambda p:p['score'],reverse=True)
            matched=set()
            for p in pred:
                available=[(iou(p['bbox'],b['xywh']),j) for j,b in enumerate(row['boxes']) if j not in matched]
                if available:
                    overlap,j=max(available)
                    if overlap>=0.5:matched.add(j)
            for j,box in enumerate(row['boxes']):
                side=math.sqrt(box['xywh'][2]*box['xywh'][3])*640/max(row['width'],row['height'])
                if side<32:small_total+=1;small_found+=j in matched
                if side<16:tiny_total+=1;tiny_found+=j in matched
            tp+=len(matched);fp+=len(pred)-len(matched);fn+=len(row['boxes'])-len(matched)
            error=len(pred)-row['count']
            if row['count']>0:errors.append(error)
            if row['count']>=6:crowded.append(error)
            if row['coco_id'] in [160772,243034]:cases.append({'coco_id':row['coco_id'],'ground_truth':row['count'],'predicted_count':len(pred),'image_width':row['width'],'image_height':row['height']})
        result['models'].append({'name':candidate['name'],'input_size':candidate['input_size'],'fixed_confidence':candidate['confidence'],'small_person_instances':small_total,'small_person_detected':small_found,'small_person_recall_iou50':small_found/small_total,'tiny_person_instances':tiny_total,'tiny_person_detected':tiny_found,'tiny_person_recall_iou50':tiny_found/tiny_total,'person_positive_images':len(errors),'person_positive_exact_accuracy':sum(e==0 for e in errors)/len(errors),'person_positive_mae':sum(abs(e) for e in errors)/len(errors),'crowded_images':len(crowded),'crowded_exact_accuracy':sum(e==0 for e in crowded)/len(crowded),'crowded_mae':sum(abs(e) for e in crowded)/len(crowded),'precision_at_frozen_conf_iou50':tp/max(tp+fp,1),'recall_at_frozen_conf_iou50':tp/max(tp+fn,1),'illustrative_failure_cases':cases})
    out=PROJECT/'results/detail_comparison_v3.json';out.write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
