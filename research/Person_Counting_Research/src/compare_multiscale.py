"""Compare fixed two-pass policies using two actually executed validation runs.

Predictions come from real 640/1024 inference, never from test data. All merged
counts are recomputed against the same validation labels. No training occurs.
"""
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

PROJECT=Path(__file__).resolve().parents[1]


def iou(a,b):
    ax,ay,aw,ah=a['bbox'];bx,by,bw,bh=b['bbox']
    inter=max(0,min(ax+aw,bx+bw)-max(ax,bx))*max(0,min(ay+ah,by+bh)-max(ay,by))
    return inter/max(aw*ah+bw*bh-inter,1e-9)


def merge(base, detail, width, height, policy):
    base=[b for b in base if b['score']>=0.25]
    if policy['consensus_floor'] is not None:
        base=[b for b in base if b['score']>=policy['consensus_floor'] or any(d['score']>=0.15 and iou(b,d)>policy['match_iou'] for d in detail)]
    kept=list(base)
    for box in sorted(detail,key=lambda b:b['score'],reverse=True):
        if box['score']<policy['detail_confidence']:continue
        side=math.sqrt(box['bbox'][2]*box['bbox'][3])*640/max(width,height)
        if side>policy['max_normalized_side']:continue
        if all(iou(box,k)<=policy['match_iou'] for k in kept):kept.append(box)
        if len(kept)>=300:break
    return kept


def main():
    selection_path=PROJECT/'configs/deployment_selection_v3.json'
    selection=json.loads(selection_path.read_text())
    selection['candidates']=[r for r in selection['candidates'] if r['validation_run']!='multiscale_cached_validation_v3']
    rows=json.loads((PROJECT/'results/dataset/validation.json').read_text())
    sources=[]
    for run in ['pretrained_s_validation_v2','yolo11s_1024_validation_v3']:
        folder=PROJECT/'results/experiments'/run
        execution=json.loads((folder/'execution.json').read_text())
        assert execution['status']=='COMPLETED' and execution['split']=='validation'
        assert execution['manifest_sha256']==selection['validation_manifest_sha256']
        indexed=defaultdict(list)
        for p in json.loads((folder/'predictions.json').read_text()):
            if p['category_id']==1 and p['score']>=0.15:indexed[int(str(p['image_id']).removeprefix('coco_'))].append(p)
        sources.append(indexed)
    results=[]
    for detail_conf in [0.35,0.50,0.65]:
        for side in [32,64]:
            for match_iou in [0.30,0.50]:
                for consensus in [None,0.50]:
                    policy={'detail_input_size':1024,'detail_confidence':detail_conf,'max_normalized_side':side,'match_iou':match_iou,'consensus_floor':consensus,'support_confidence':0.15}
                    errors=[];crowded=[]
                    for row in rows:
                        boxes=merge(sources[0][row['coco_id']],sources[1][row['coco_id']],row['width'],row['height'],policy)
                        error=len(boxes)-row['count'];errors.append(error)
                        if row['count']>=6:crowded.append(error)
                    results.append({'policy':policy,'mae':sum(abs(e) for e in errors)/len(errors),'exact_match_accuracy':sum(e==0 for e in errors)/len(errors),'rmse':math.sqrt(sum(e*e for e in errors)/len(errors)),'signed_bias':sum(errors)/len(errors),'crowded_mae':sum(abs(e) for e in crowded)/len(crowded)})
    best=min(results,key=lambda r:(r['mae'],-r['exact_match_accuracy']))
    output=PROJECT/'results/multiscale_comparison_v3.json'
    output.write_text(json.dumps({'scope':'Full 2,383-image validation only; cached real predictions, no new training','test_used':False,'candidates':results,'best':best,'source_runs':['pretrained_s_validation_v2','yolo11s_1024_validation_v3']},indent=2),encoding='utf-8')
    baseline=next(c for c in selection['candidates'] if c['validation_run']=='pretrained_s_validation_v2')
    # Publish only when both count measures improve over the current app.
    use=best['mae']<baseline['mae'] and best['exact_match_accuracy']>=baseline['exact_match_accuracy']
    if use:
        selected={'validation_run':'multiscale_cached_validation_v3','weights':'model/yolo11s.pt','weights_sha256':baseline['weights_sha256'],'name':'YOLO11s multi-scale','kind':'pretrained','input_size':640,'confidence':0.25,'images':len(rows),**{k:best[k] for k in ['mae','exact_match_accuracy','rmse','signed_bias']},'inference_mode':'multiscale_detail','fusion':best['policy'],'map50':None,'map50_95':None,'detection_ap_status':'Not recomputed for fusion; do not reuse single-model AP'}
        selection['candidates'].append(selected);selection['selected']=selected;selection['input_size']=640
        selection['selection_rule']='Minimum validation count MAE, then maximum exact accuracy; merged policy must improve MAE without lowering exact accuracy against current 640 app'
        selection_path.write_text(json.dumps(selection,indent=2),encoding='utf-8')
        predictions=[]
        for row in rows:
            for box in merge(sources[0][row['coco_id']],sources[1][row['coco_id']],row['width'],row['height'],best['policy']):predictions.append({**box,'image_id':f"coco_{row['coco_id']:012d}"})
        folder=PROJECT/'results/experiments/multiscale_cached_validation_v3';folder.mkdir(exist_ok=True)
        execution={'status':'COMPLETED','operation':'fusion_evaluation_from_saved_actual_validation_predictions','split':'validation','images':len(rows),'manifest_sha256':selection['validation_manifest_sha256'],'weights_sha256':baseline['weights_sha256'],'training_performed':False,'test_used':False,'source_runs':['pretrained_s_validation_v2','yolo11s_1024_validation_v3'],'source_prediction_sha256':{run:hashlib.sha256((PROJECT/'results/experiments'/run/'predictions.json').read_bytes()).hexdigest() for run in ['pretrained_s_validation_v2','yolo11s_1024_validation_v3']}}
        (folder/'execution.json').write_text(json.dumps(execution,indent=2),encoding='utf-8')
        (folder/'predictions.json').write_text(json.dumps(predictions),encoding='utf-8')
        (folder/'metrics.json').write_text(json.dumps({'status':'COMPLETED','split':'validation','images':len(rows),**selected},indent=2),encoding='utf-8')
    print(json.dumps({'best':best,'improves_both_current_metrics':use,'selected':selection['selected']['name']},indent=2))


if __name__=='__main__':main()
