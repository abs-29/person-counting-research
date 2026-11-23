"""Discover metadata mirrors only; never fetch dataset images or run remote code."""
import concurrent.futures
import json
import urllib.request
from pathlib import Path

OUT=Path(__file__).resolve().parents[1]/'results/public_metadata'
OUT.mkdir(parents=True,exist_ok=True)
def get(url):
    request=urllib.request.Request(url,headers={'User-Agent':'PersonCountingResearch/1.0'})
    with urllib.request.urlopen(request,timeout=25) as response:
        return json.load(response)

repos=set()
for query in ['visual_genome','VisualGenome','visual7w']:
    try:
        repos.update(r['id'] for r in get('https://huggingface.co/api/datasets?search='+query+'&limit=35'))
    except Exception as exc:
        print(query,type(exc).__name__,str(exc),flush=True)
def inspect(repo):
    try:
        info=get('https://huggingface.co/api/datasets/'+repo)
        files=[r['rfilename'] for r in info.get('siblings',[])]
        found=[f for f in files if any(t in f.lower() for t in ['image_data','metadata','imageid','image_id','coco_id','dataset_v7w','mapping']) and f.endswith(('.json','.json.zip','.csv','.zip','.jsonl'))]
        return {'repo':repo,'revision':info.get('sha'),'metadata_files':found}
    except Exception as exc:
        return {'repo':repo,'error':str(exc)}
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
    results=list(pool.map(inspect,sorted(repos)))
(OUT/'metadata_mirror_discovery.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
for row in results:
    if row.get('metadata_files'): print(json.dumps(row),flush=True)
print(json.dumps({'repos_checked':len(results),'repos_with_metadata':sum(bool(r.get('metadata_files')) for r in results)}),flush=True)
