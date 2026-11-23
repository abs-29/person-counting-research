"""Apply a real validation winner to an existing verified dynamic ONNX model.

The weights do not change. This must never be described as new training.
python scripts/apply_inference_policy.py --selection /path/to/selection.json
"""
import argparse
import hashlib
import json
import shutil
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DLL_HANDLES=[]
if os.name=='nt' and hasattr(os,'add_dll_directory'):
    directory=Path(sys.base_prefix).parent/'native/poppler/Library/bin'
    if (directory/'msvcp140.dll').is_file():DLL_HANDLES.append(os.add_dll_directory(str(directory)))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--selection',type=Path,required=True)
    args=parser.parse_args()
    selection=json.loads(args.selection.read_text(encoding='utf-8'))
    selected=selection['selected']
    assert selection['frozen'] and selection['selection_used_test_predictions'] is False
    assert selection['input_size'] in [640,1024]
    path=ROOT/'public/model.json';metadata=json.loads(path.read_text(encoding='utf-8'))
    assert selected['weights_sha256']==metadata['checkpoint_sha256'],'This policy requires a different checkpoint; export it explicitly.'
    model_path=ROOT/'public/models/person.onnx'
    assert hashlib.sha256(model_path.read_bytes()).hexdigest()==metadata['onnx_sha256']
    import onnx
    graph=onnx.load(str(model_path))
    dims=graph.graph.input[0].type.tensor_type.shape.dim
    assert len(dims)==4 and dims[2].dim_param and dims[3].dim_param,'Model input is not spatially dynamic.'
    target=ROOT/'verification/deployment_selection.json'
    if args.selection.resolve()!=target.resolve():shutil.copy2(args.selection,target)
    size=selection['input_size']
    metadata.update({'name':selected['name'],'input_size':size,'confidence':selected['confidence'],'confidence_policy':'fixed_validation_selected','validation_images':selection['validation_images'],'validation_exact_match_accuracy':selected['exact_match_accuracy'],'validation_mae':selected['mae'],'selection_rule':selection['selection_rule'],'selection_used_test_predictions':False,'selection_sha256':hashlib.sha256(target.read_text(encoding='utf-8').encode('utf-8')).hexdigest(),'preprocessing':f'RGB / 255, maximum side {size}, stride-32 rectangular letterbox, padding 114','onnx_exported_base_size':metadata.get('onnx_exported_base_size',640),'detail_policy':'full_image_high_resolution' if size>640 else 'full_image_640','new_training_performed':False,'gender_inferred_from_image':False,'self_report_counts_supported':True})
    metadata['inference_mode']=selected.get('inference_mode','single_scale')
    metadata['fusion']=selected.get('fusion')
    metadata['validation_engine']='PyTorch validation and cached prediction merging; not a browser accuracy benchmark'
    if metadata['fusion']:
        metadata['preprocessing']='Two full-image RGB letterboxes at 640 and 1024; fixed validation-selected consensus and small-box merge'
        metadata['detail_policy']='multiscale_small_people'
    path.write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps({k:metadata[k] for k in ['name','input_size','confidence','validation_mae','validation_exact_match_accuracy','onnx_sha256','new_training_performed']},indent=2))


if __name__=='__main__':main()
