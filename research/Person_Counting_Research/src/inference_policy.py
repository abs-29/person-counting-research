"""Find one recorded validation policy for a checkpoint, including resolution."""
import hashlib
import json
from pathlib import Path

PROJECT=Path(__file__).resolve().parents[1]


def policy_for(checkpoint):
    checkpoint=Path(checkpoint)
    with checkpoint.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
    for filename in ['deployment_selection_v3.json','deployment_selection_v2.json','frozen_selection.json']:
        path=PROJECT/'configs'/filename
        if not path.exists():continue
        data=json.loads(path.read_text(encoding='utf-8'))
        selected=data.get('selected',{})
        if selected.get('weights_sha256')==digest:record=selected
        else:
            matches=[r for r in data.get('candidates',data.get('models',[])) if r['weights_sha256']==digest]
            if not matches:continue
            record=min(matches,key=lambda r:r.get('mae',r.get('validation_mae',float('inf'))))
        size=record.get('input_size',record.get('imgsz',data.get('input_size',640)))
        return {'confidence':record['confidence'],'input_size':size,'checkpoint_sha256':digest,'source':filename,'inference_mode':record.get('inference_mode','single_scale'),'fusion':record.get('fusion')}
    raise RuntimeError('No verified fixed policy exists for this checkpoint.')
