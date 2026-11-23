"""Export the validation winner, verifying its checkpoint and fixed policy."""
import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DLL_HANDLES = []
if os.name == 'nt' and hasattr(os, 'add_dll_directory'):
    directory = Path(sys.base_prefix).parent / 'native/poppler/Library/bin'
    if (directory / 'msvcp140.dll').is_file():
        DLL_HANDLES.append(os.add_dll_directory(str(directory)))
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / 'tools/yolo_settings'))
os.environ.setdefault('YOLO_AUTOINSTALL', 'False')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--selection', type=Path, default=ROOT/'verification/deployment_selection.json')
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text(encoding='utf-8'))
    assert selection['frozen'] and selection['selection_used_test_predictions'] is False
    selected = selection['selected']
    checkpoint = args.checkpoint.resolve()
    actual = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert actual == selected['weights_sha256'], 'Checkpoint does not match validation selection.'
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(4)
    temporary = ROOT / 'tools/selected.pt'
    temporary.parent.mkdir(exist_ok=True)
    if checkpoint != temporary:
        shutil.copy2(checkpoint, temporary)
    model = YOLO(str(temporary))
    classes = len(model.names)
    assert model.names[0] == 'person' and classes in [1,80]
    size=selection['input_size']
    exported = Path(model.export(format='onnx', imgsz=size, opset=17, simplify=False, dynamic=True, nms=False, batch=1, device='cpu'))
    target = ROOT / 'public/models/person.onnx'
    target.parent.mkdir(exist_ok=True, parents=True)
    shutil.copy2(exported, target)
    is_pretrained = selected['kind'] == 'pretrained'
    metadata = {
        'name':selected['name'], 'model_kind':selected['kind'],
        'scope':'Pretrained weights selected by real validation; not newly fine-tuned' if is_pretrained else 'Actual one-epoch fine-tuned CPU pilot',
        'scope_bn':'Pretrained model; আমাদের dataset-এ নতুন করে trained নয়।' if is_pretrained else 'এক epoch-এর CPU fine-tuned pilot।',
        'training_images':0 if is_pretrained else 21184,'epochs':0 if is_pretrained else 1,
        'upstream_training':'COCO pretraining' if is_pretrained else 'COCO pretraining plus our CPU fine-tuning',
        'research_fine_tuning_images':21184,'checkpoint_sha256':actual,
        'onnx_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
        'onnx_bytes':target.stat().st_size,'input_size':size,'stride':32,
        'dynamic_input':True,'confidence':selected['confidence'],'iou':0.7,
        'confidence_policy':'fixed_validation_selected',
        'class_names':['person'],'original_class_count':classes,'output_channels':classes+4,
        'person_class_index':0,'onnx_file':'models/person.onnx',
        'preprocessing':f'RGB / 255, maximum side {size}, stride-32 rectangular letterbox, padding 114',
        'validation_images':selection['validation_images'],
        'validation_exact_match_accuracy':selected['exact_match_accuracy'],
        'validation_mae':selected['mae'],
        'validation_engine':'PyTorch validation and cached prediction merging; not a browser accuracy benchmark',
        'selection_rule':selection['selection_rule'],'selection_used_test_predictions':False,
        # Normalize line endings so Windows and Vercel/Linux agree.
        'selection_sha256':hashlib.sha256(args.selection.read_text(encoding='utf-8').replace('\r\n','\n').encode('utf-8')).hexdigest(),
        'research_test_note':'Validation scores select the model. They are not an independent new test or browser accuracy benchmark.',
        'gender_counts_available':False,'self_report_counts_supported':True,'gender_inferred_from_image':False,
        'inference_mode':selected.get('inference_mode','single_scale'),'fusion':selected.get('fusion')
    }
    if metadata['fusion']:metadata['preprocessing']='Two full-image RGB letterboxes at 640 and 1024; fixed validation-selected consensus and small-box merge'
    (ROOT / 'public/model.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(metadata,indent=2))


if __name__ == '__main__':
    main()
