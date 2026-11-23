"""Select one model and fixed threshold from validation predictions only.

This never reads test predictions and never changes the old research split.
Run after the real YOLO11s validation has finished:
python src/select_deployment.py
"""
import hashlib
import json
import math
import argparse
from pathlib import Path
from collections import defaultdict

PROJECT = Path(__file__).resolve().parents[1]
RUNS = [
    ('pretrained_person_validation', 'model/yolo11n.pt', 'YOLO11n', 'pretrained'),
    ('cpu_pilot_validation', 'model/cpu_pilot_best.pt', 'YOLO11n CPU pilot', 'fine_tuned_one_epoch'),
    ('pretrained_s_validation_v2', 'model/yolo11s.pt', 'YOLO11s', 'pretrained'),
]


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--include-detail-run',action='store_true')
    parser.add_argument('--output',type=Path,default=PROJECT/'configs/deployment_selection_v2.json')
    args=parser.parse_args()
    manifest_path = PROJECT / 'results/dataset/validation.json'
    rows = read(manifest_path)
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    candidates = []
    runs=list(RUNS)
    if args.include_detail_run:
        runs.append(('yolo11s_1024_validation_v3','model/yolo11s.pt','YOLO11s 1024','pretrained'))
    for run, weights, name, kind in runs:
        folder = PROJECT / 'results/experiments' / run
        execution, metrics = read(folder/'execution.json'), read(folder/'metrics.json')
        assert execution['status'] == metrics['status'] == 'COMPLETED'
        assert execution['split'] == 'validation' and execution['manifest_sha256'] == manifest_sha
        checkpoint_sha = hashlib.sha256((PROJECT/weights).read_bytes()).hexdigest()
        assert checkpoint_sha == execution['weights_sha256']
        predictions = read(folder/'predictions.json')
        per_image = defaultdict(list)
        for prediction in predictions:
            if prediction['category_id'] == 1:
                cid = int(str(prediction['image_id']).removeprefix('coco_'))
                per_image[cid].append(prediction['score'])
        grid = []
        for threshold in [0.15, 0.25, 0.35, 0.50]:
            errors = [sum(score >= threshold for score in per_image[r['coco_id']])-r['count'] for r in rows]
            groups = {}
            for label in ['0', '1', '2-5', '6+']:
                selected_errors = [e for e,r in zip(errors,rows) if ('0' if r['count']==0 else '1' if r['count']==1 else '2-5' if r['count']<=5 else '6+') == label]
                groups[label] = {'images':len(selected_errors), 'exact_match_accuracy':sum(e==0 for e in selected_errors)/len(selected_errors), 'mae':sum(abs(e) for e in selected_errors)/len(selected_errors)}
            grid.append({'confidence':threshold, 'images':len(rows), 'mae':sum(abs(e) for e in errors)/len(rows), 'exact_match_accuracy':sum(e==0 for e in errors)/len(rows), 'rmse':math.sqrt(sum(e*e for e in errors)/len(rows)), 'signed_bias':sum(errors)/len(rows), 'by_count_bin':groups})
        best = min(grid,key=lambda r:(r['mae'],-r['exact_match_accuracy']))
        candidates.append({'validation_run':run,'weights':weights,'weights_sha256':checkpoint_sha,'name':name,'kind':kind,'input_size':execution['imgsz'],**best,'confidence_search':grid,'map50':metrics['map50'],'map50_95':metrics['map50_95']})
    selected = min(candidates,key=lambda r:(r['mae'],-r['exact_match_accuracy']))
    result = {'frozen':True,'selection_used_test_predictions':False,'selection_rule':'minimum validation count MAE, then maximum exact count accuracy','validation_images':len(rows),'validation_manifest_sha256':manifest_sha,'input_size':selected['input_size'],'nms_iou':0.7,'confidence_policy':'fixed_validation_selected','candidates':candidates,'selected':selected,'new_training_performed':False,'new_test_performed':False,'limitations':['Validation is used for model selection, so it is not an independent final test.','COCO model-development overlap is possible.','Threshold scores use saved rounded Ultralytics validation predictions. Browser preprocessing can differ slightly.']}
    out = args.output
    out.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({'selected':{k:v for k,v in selected.items() if k not in ['confidence_search','by_count_bin']},'saved':str(out)},indent=2))


if __name__ == '__main__':
    main()
