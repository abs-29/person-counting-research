"""Summarize actual native ONNX validation; never run or tune on test data.

Run after validate_deployment_onnx.py has completed. This reads its real boxes,
matches each predicted box to at most one official person box, and reports
small-person recall separately from whole-image count accuracy.
"""
import hashlib
import json
import math
from pathlib import Path
from compare_multiscale import merge, iou

PROJECT = Path(__file__).resolve().parents[1]


def main():
    folder = PROJECT / 'results/experiments/deployment_onnx_v3'
    execution = json.loads((folder / 'execution.json').read_text())
    assert execution['status'] == 'COMPLETED' and execution['test_used'] is False
    manifest = PROJECT / 'results/dataset/validation.json'
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == execution['manifest_sha256']
    labels = {r['coco_id']: r for r in json.loads(manifest.read_text())}
    predictions = json.loads((folder / 'predictions.json').read_text())
    assert len(predictions) == len(labels) == execution['images']
    assert len({r['coco_id'] for r in predictions}) == len(labels)
    models = []
    for name in ['single_scale', 'multiscale_detail']:
        errors = []; positive = []; crowded = []
        tp = fp = fn = small = small_found = tiny = tiny_found = 0
        for r in predictions:
            row = labels[r['coco_id']]
            base = [b for b in r['base'] if b['score'] > 0.25]
            boxes = base if name == 'single_scale' else merge(base, r['detail'], r['width'], r['height'], execution['fusion'])
            matched = set()
            for box in sorted(boxes, key=lambda b: b['score'], reverse=True):
                choices = [(iou(box, {'bbox': b['xywh']}), j) for j, b in enumerate(row['boxes']) if j not in matched]
                if choices:
                    overlap, j = max(choices)
                    if overlap >= 0.5:
                        matched.add(j)
            for j, b in enumerate(row['boxes']):
                side = math.sqrt(b['xywh'][2] * b['xywh'][3]) * 640 / max(row['width'], row['height'])
                if side < 32:
                    small += 1; small_found += j in matched
                if side < 16:
                    tiny += 1; tiny_found += j in matched
            tp += len(matched); fp += len(boxes) - len(matched); fn += row['count'] - len(matched)
            error = len(boxes) - row['count']; errors.append(error)
            if row['count'] > 0: positive.append(error)
            if row['count'] >= 6: crowded.append(error)
        models.append({'mode': name, 'images': len(errors), 'exact_match_accuracy': sum(e == 0 for e in errors) / len(errors),
                       'mae': sum(abs(e) for e in errors) / len(errors), 'rmse': math.sqrt(sum(e*e for e in errors)/len(errors)),
                       'positive_images': len(positive), 'positive_exact_accuracy': sum(e == 0 for e in positive) / len(positive),
                       'positive_mae': sum(abs(e) for e in positive)/len(positive), 'crowded_images': len(crowded),
                       'crowded_mae': sum(abs(e) for e in crowded)/len(crowded), 'small_instances': small,
                       'small_found': small_found, 'small_recall_iou50': small_found/small, 'tiny_instances': tiny,
                       'tiny_found': tiny_found, 'tiny_recall_iou50': tiny_found/tiny,
                       'precision_iou50': tp/max(tp+fp, 1), 'recall_iou50': tp/max(tp+fn, 1)})
    result = {'status': 'COMPLETED', 'scope': execution['scope'], 'engine': 'onnxruntime native CPU',
              'preprocessing': execution['interpolation'], 'test_used': False, 'training_performed': False,
              'manifest_sha256': execution['manifest_sha256'], 'onnx_sha256': execution['onnx_sha256'],
              'prediction_archive_sha256': hashlib.sha256((folder/'predictions.json').read_bytes()).hexdigest(),
              'fusion': execution['fusion'], 'wall_seconds': execution['wall_seconds'], 'models': models,
              'map_status': 'Not recomputed; do not reuse a single-scale AP curve',
              'small_definition': 'sqrt(box area) <32 after longest-side normalization to 640; tiny <16'}
    browser_path = PROJECT/'results/browser_detail_v3.json'
    if browser_path.exists():
        browser = json.loads(browser_path.read_text(encoding='utf-8'))
        indexed = {r['coco_id']: r for r in predictions}
        comparison = []
        for m in browser['models']:
            field = 'base_count' if m['mode'] == 'single_scale' else 'fused_count'
            comparison.append({'mode': m['mode'], 'images': m['images'],
                               'identical_counts': sum(indexed[r['coco_id']][field] == r['predicted_count'] for r in m['results'])})
        result['browser_32_diagnostic_count_agreement'] = comparison
    path = PROJECT/'results/deployment_onnx_comparison_v3.json'
    path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
