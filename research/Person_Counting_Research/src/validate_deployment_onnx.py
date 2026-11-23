"""Actually evaluate the deployed ONNX weights with single-image geometry.

Unlike batched Ultralytics validation, each image uses the browser's minimal
stride-32 rectangular padding. PIL decode/OpenCV bilinear interpolation and
native ORT can differ numerically from browser canvas/WASM; report separately.
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from PIL import Image, ImageOps
from runtime_support import configure_runtime

PROJECT=configure_runtime()


def decode(output, width, height, ratio, px, py, minimum=0.15):
    import numpy as np
    p=output[0]
    keep=(np.argmax(p[4:],axis=0)==0)&(p[4]>minimum)
    p=p[:,keep].astype(np.float64)
    boxes=np.column_stack((p[0]-p[2]/2,p[1]-p[3]/2,p[0]+p[2]/2,p[1]+p[3]/2))
    scores=p[4];order=np.argsort(-scores,kind='stable');selected=[]
    while len(order) and len(selected)<300:
        i=order[0];selected.append(i);other=order[1:]
        if not len(other):break
        a=boxes[i];b=boxes[other]
        inter=np.maximum(0,np.minimum(a[2],b[:,2])-np.maximum(a[0],b[:,0]))*np.maximum(0,np.minimum(a[3],b[:,3])-np.maximum(a[1],b[:,1]))
        union=(a[2]-a[0])*(a[3]-a[1])+(b[:,2]-b[:,0])*(b[:,3]-b[:,1])-inter
        order=other[inter/np.maximum(union,1e-9)<=0.7]
    result=[]
    for i in selected:
        x1=max(0,min(width,(boxes[i,0]-px)/ratio));y1=max(0,min(height,(boxes[i,1]-py)/ratio))
        x2=max(0,min(width,(boxes[i,2]-px)/ratio));y2=max(0,min(height,(boxes[i,3]-py)/ratio))
        if x2>x1 and y2>y1:result.append({'bbox':[x1,y1,x2-x1,y2-y1],'score':float(scores[i]),'category_id':1})
    return result


def main():
    import numpy as np
    import cv2
    import onnxruntime as ort
    from compare_multiscale import merge
    parser=argparse.ArgumentParser()
    parser.add_argument('--web-root',type=Path,help='Web repository containing public/model.json; detected for the local or GitHub layout.')
    args=parser.parse_args()
    candidates=[args.web_root] if args.web_root else [PROJECT.parent/'Person_Counting_Vercel',PROJECT.parents[1]]
    web_root=next((p for p in candidates if p and (p/'public/model.json').is_file()),None)
    if web_root is None:raise RuntimeError('Web app not found. Supply --web-root with its repository directory.')
    folder=PROJECT/'results/experiments/deployment_onnx_v3';folder.mkdir(exist_ok=True)
    if (folder/'metrics.json').exists():raise RuntimeError('Completed run already exists.')
    manifest=PROJECT/'results/dataset/validation.json';rows=json.loads(manifest.read_text())
    metadata=json.loads((web_root/'public/model.json').read_text(encoding='utf-8'))
    model_path=web_root/'public/models/person.onnx'
    assert hashlib.sha256(model_path.read_bytes()).hexdigest()==metadata['onnx_sha256']
    options=ort.SessionOptions();options.intra_op_num_threads=4;options.inter_op_num_threads=1
    session=ort.InferenceSession(str(model_path),sess_options=options,providers=['CPUExecutionProvider'])
    settings={'status':'RUNNING','operation':'actual_single_image_onnx_validation','images':len(rows),'manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),'onnx_sha256':metadata['onnx_sha256'],'sizes':[640,1024],'test_used':False,'training_performed':False,'interpolation':'PIL decoded RGB, OpenCV INTER_LINEAR; browser canvas/WASM can differ','fusion':metadata['fusion']}
    (folder/'execution.json').write_text(json.dumps(settings,indent=2),encoding='utf-8')
    records=[];start=time.perf_counter()
    for i,row in enumerate(rows):
        path=PROJECT/'data_yolo/images/validation'/f"coco_{row['coco_id']:012d}.jpg"
        rgb=np.asarray(ImageOps.exif_transpose(Image.open(path)).convert('RGB'));h,w=rgb.shape[:2]
        predictions={}
        for size in [640,1024]:
            ratio=min(size/w,size/h);rw=max(1,math.floor(w*ratio+0.5));rh=max(1,math.floor(h*ratio+0.5))
            tw=math.ceil(rw/32)*32;th=math.ceil(rh/32)*32;px=(tw-rw)//2;py=(th-rh)//2
            image=np.full((th,tw,3),114,dtype=np.uint8);image[py:py+rh,px:px+rw]=cv2.resize(rgb,(rw,rh),interpolation=cv2.INTER_LINEAR)
            tensor=np.ascontiguousarray(image.transpose(2,0,1)[None],dtype=np.float32)/255.0
            output=session.run(None,{session.get_inputs()[0].name:tensor})[0]
            predictions[str(size)]=decode(output,w,h,ratio,px,py)
        base=[b for b in predictions['640'] if b['score']>0.25]
        fused=merge(base,predictions['1024'],w,h,metadata['fusion'])
        records.append({'coco_id':row['coco_id'],'ground_truth':row['count'],'width':w,'height':h,'base_count':len(base),'fused_count':len(fused),'base':predictions['640'],'detail':predictions['1024']})
        if (i+1)%100==0:
            progress={'completed':i+1,'total':len(rows),'seconds':round(time.perf_counter()-start,1)}
            (folder/'progress.json').write_text(json.dumps(progress));print(json.dumps(progress),flush=True)
    metrics={}
    for method in ['base_count','fused_count']:
        errors=[r[method]-r['ground_truth'] for r in records]
        metrics[method]={'images':len(rows),'exact_match_accuracy':sum(e==0 for e in errors)/len(rows),'mae':sum(abs(e) for e in errors)/len(rows),'rmse':math.sqrt(sum(e*e for e in errors)/len(rows))}
    result={**settings,'status':'COMPLETED','wall_seconds':time.perf_counter()-start,'metrics':metrics,'scope':'Native ONNX deployment-geometry validation, not a full browser accuracy benchmark'}
    (folder/'predictions.json').write_text(json.dumps(records),encoding='utf-8')
    (folder/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    (folder/'execution.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
